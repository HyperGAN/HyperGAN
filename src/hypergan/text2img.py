"""Text-to-Image ParticleGAN (unified_v20) components:
- TextImagePairData: CSV-backed paired image/text loader with SHA-256-verified
  SigLIP2 text embedding & left-padded Jev prompt caches.
- FixedPromptConditioner / RepeatRowLatent: zero-overhead Observatory preview helpers
  for fixed-prompt steering strips & prompt slerp interpolation grids.
- JevPixelHybridCritic: singleton frozen IntelligenceLab/Jev-Vision-0.8B (exact fwAD R1
  in FP32+TF32 with SDPBackend.MATH, never duplicated on EMA deepcopy or checkpoints) +
  trainable pure zero-norm GELU head + mandatory pure zero-norm 2D-RoPE HNDL D_pixel.
- TextImageEvalSuite: single-pass quantitative eval (SigLIP2 cosine, paired-vs-shuffled
  margin, Top-1 Retrieval R@1, plus Jev zero-shot P(Yes) matched vs mismatched).
"""
from __future__ import annotations

import copy
import hashlib
import math
import threading
from pathlib import Path
from typing import Any

import torch
import torch.autograd.forward_ad as fwAD
import torch.nn as nn
import torch.nn.functional as F

from .data import EvaluationDataExhausted, shard_slice

JEV_MODEL_ID = "IntelligenceLab/Jev-Vision-0.8B"
SIGLIP2_MODEL_ID = "google/siglip2-base-patch16-224"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def diff_patchify_qwen35(
    images_neg1_pos1: torch.Tensor,
    patch_size: int = 16,
    merge_size: int = 2,
    temporal_patch_size: int = 2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable Qwen2VL / Qwen3.5 patchify for NCHW RGB tensors in [-1, 1].

    Matches AutoProcessor (image_mean=0.5, image_std=0.5, patch=16, merge=2, temporal=2)
    to ~5.9e-8 max abs error while keeping the autograd & fwAD dual graph intact.
    """
    bsz, channels, height, width = images_neg1_pos1.shape
    stride = patch_size * merge_size
    if height % stride != 0 or width % stride != 0:
        raise ValueError(f"Jev image dimensions must be multiples of {stride}, got {(height, width)}")
    grid_h, grid_w = height // patch_size, width // patch_size
    patches = images_neg1_pos1.reshape(
        bsz,
        channels,
        grid_h // merge_size,
        merge_size,
        patch_size,
        grid_w // merge_size,
        merge_size,
        patch_size,
    )
    patches = patches.permute(0, 2, 5, 3, 6, 1, 4, 7)
    flatten_patches = (
        patches.unsqueeze(6)
        .expand(-1, -1, -1, -1, -1, -1, temporal_patch_size, -1, -1)
        .reshape(bsz * grid_h * grid_w, channels * temporal_patch_size * patch_size * patch_size)
    )
    image_grid_thw = torch.tensor(
        [[1, grid_h, grid_w]] * bsz, dtype=torch.long, device=images_neg1_pos1.device
    )
    return flatten_patches, image_grid_thw


def _compute_train_text_mean(root: Path, image_size: int = 128) -> torch.Tensor:
    """Compute mean SigLIP2 pooled embedding over split=='train' rows only (zero val leakage)."""
    cache_dir = root / "cache"
    img_cache = torch.load(cache_dir / f"images_{image_size}.pt", map_location="cpu", weights_only=False)
    sig_cache = torch.load(cache_dir / "siglip2_base_p16_224.pt", map_location="cpu", weights_only=False)
    train_mask = torch.tensor([sp == "train" for sp in img_cache["row_splits"]], dtype=torch.bool)
    if not bool(train_mask.any()):
        raise ValueError("Cannot compute train text mean: no split=='train' rows found")
    return sig_cache["pooled_fp16"][train_mask].to(torch.float32).mean(dim=0, keepdim=True)


class TextImagePairData:
    """CSV + precomputed tensor cache loader returning strictly batched tensors.

    Training draws one caption per sampled image. With matching negatives enabled,
    images are drawn without replacement within each global batch. A single
    color-aware permutation pairs each caption with a different image across ranks.

    Evaluation (`sampling="sequential"`) traverses each unique image in the split
    exactly once with its canonical first caption and refuses to wrap.
    """

    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        sampling: str = "random",
        image_size: int = 128,
        jev_size: int = 128,
        horizontal_flip: bool = True,
        include_jev: bool = True,
        include_wrong_real: bool = True,
        jev_prompt_style: str = "match",
        center_text: bool = False,
    ):
        if split not in {"train", "val"}:
            raise ValueError(f"split must be 'train' or 'val', got {split!r}")
        if sampling not in {"random", "sequential"}:
            raise ValueError(f"sampling must be 'random' or 'sequential', got {sampling!r}")
        if type(horizontal_flip) is not bool:
            raise ValueError("horizontal_flip must be boolean")
        if jev_prompt_style not in {"match", "3way"}:
            raise ValueError(f"jev_prompt_style must be 'match' or '3way', got {jev_prompt_style!r}")

        self.root = Path(root).expanduser().resolve()
        self.split = split
        self.sampling = sampling
        self.image_size = int(image_size)
        self.jev_size = int(jev_size)
        self.horizontal_flip = horizontal_flip
        self.include_jev = bool(include_jev)
        self.include_wrong_real = bool(include_wrong_real)
        self.jev_prompt_style = str(jev_prompt_style)
        self.center_text = bool(center_text)

        pairs_path = self.root / "pairs.csv"
        if not pairs_path.is_file():
            raise FileNotFoundError(f"Missing dataset CSV: {pairs_path}")
        self.pairs_sha256 = _sha256_file(pairs_path)

        cache_dir = self.root / "cache"
        img_cache = torch.load(cache_dir / f"images_{self.image_size}.pt", map_location="cpu", weights_only=False)
        sig_cache = torch.load(cache_dir / "siglip2_base_p16_224.pt", map_location="cpu", weights_only=False)
        if img_cache["pairs_sha256"] != self.pairs_sha256:
            raise ValueError("Image cache pairs_sha256 mismatch; rerun scripts/prepare_text2img_xs.py --rebuild-cache-only")
        if sig_cache["pairs_sha256"] != self.pairs_sha256:
            raise ValueError("SigLIP2 cache pairs_sha256 mismatch; rerun scripts/prepare_text2img_xs.py --rebuild-cache-only")

        self.images_u8: torch.Tensor = img_cache["images_u8"].contiguous()
        self.unique_class_ids: torch.Tensor = img_cache["unique_class_ids"].to(torch.int64)
        self.unique_color_ids: torch.Tensor = img_cache["unique_color_ids"].to(torch.int64)
        self.flat_rows_by_image: torch.Tensor = img_cache["flat_rows_by_image"].to(torch.int64)
        self.image_row_starts: torch.Tensor = img_cache["image_row_starts"].to(torch.int64)
        self.image_row_counts: torch.Tensor = img_cache["image_row_counts"].to(torch.int64)

        raw_pooled = sig_cache["pooled_fp16"].contiguous()
        if self.center_text:
            train_mask = torch.tensor([sp == "train" for sp in img_cache["row_splits"]], dtype=torch.bool)
            train_mean = raw_pooled[train_mask].to(torch.float32).mean(dim=0, keepdim=True)
            centered = F.normalize(raw_pooled.to(torch.float32) - train_mean, dim=-1)
            self.pooled_fp16: torch.Tensor = centered.to(torch.float16).contiguous()
        else:
            self.pooled_fp16 = raw_pooled

        unique_splits = img_cache["unique_splits"]
        self.split_image_ids = torch.tensor(
            [i for i, sp in enumerate(unique_splits) if sp == split], dtype=torch.int64
        )
        if len(self.split_image_ids) == 0:
            raise ValueError(f"No images found for split={split!r} in {pairs_path}")

        self.jev_ids_i32: torch.Tensor | None = None
        self.jev_mask_u8: torch.Tensor | None = None
        self.jev_t_max: int = 0
        self.jev_img_token_id: int = 0
        if self.include_jev:
            suffix = "" if self.jev_prompt_style == "match" else f"_{self.jev_prompt_style}"
            jev_cache = torch.load(cache_dir / f"jev_0.8b_{self.jev_size}{suffix}.pt", map_location="cpu", weights_only=False)
            if jev_cache["pairs_sha256"] != self.pairs_sha256:
                raise ValueError("Jev token cache pairs_sha256 mismatch; rerun prepare_text2img_xs.py --jev-cache-only")
            self.jev_ids_i32 = jev_cache["input_ids_i32"].contiguous()
            self.jev_mask_u8 = jev_cache["attention_mask_u8"].contiguous()
            self.jev_t_max = int(jev_cache["t_max"])
            self.jev_img_token_id = int(jev_cache["img_token_id"])

        self.cursor = 0

    def __len__(self) -> int:
        return int(len(self.split_image_ids))

    @staticmethod
    def _color_derangement(color_ids: torch.Tensor, class_ids: torch.Tensor) -> torch.Tensor:
        """Bijective permutation maximizing color & class mismatch within the batch."""
        bsz = int(color_ids.shape[0])
        if bsz <= 1:
            raise ValueError("Matching negatives require at least two images")
        keys = color_ids * 10000 + class_ids
        order = torch.argsort(keys, stable=True)
        shifted = torch.roll(order, shifts=bsz // 2, dims=0)
        perm = torch.empty(bsz, dtype=torch.int64)
        perm[order] = shifted
        return perm

    def _images(self, ids, flips):
        images = self.images_u8[ids].to(torch.float32).div_(127.5).sub_(1.0)
        return torch.where(flips, images.flip(-1), images) if flips is not None else images

    def __call__(self, batch_size: int, *, generator: torch.Generator, rank: int = 0, world_size: int = 1):
        if type(batch_size) is not int or batch_size <= 0:
            raise ValueError("TextImagePairData batch_size must be a positive integer")
        local = shard_slice(batch_size, rank, world_size)
        rng_device = generator.device
        n_imgs = len(self.split_image_ids)

        if self.include_wrong_real and not 2 <= batch_size <= n_imgs:
            raise ValueError(
                f"include_wrong_real requires at least two distinct images and a global batch size "
                f"between 2 and the split size ({n_imgs}). Disable it for singleton evaluation."
            )
        if self.sampling == "random":
            if self.include_wrong_real:
                pos = torch.randperm(n_imgs, device=rng_device, generator=generator)[:batch_size].cpu()
            else:
                pos = torch.randint(n_imgs, (batch_size,), device=rng_device, generator=generator).cpu()
            cap_rand = torch.rand((batch_size,), device=rng_device, generator=generator).cpu()
        else:
            if self.cursor + batch_size > n_imgs:
                raise EvaluationDataExhausted(
                    f"TextImagePairData({self.split}) sequential evaluation exhausted: "
                    f"{self.cursor} of {n_imgs} images used, {batch_size} requested"
                )
            pos = torch.arange(self.cursor, self.cursor + batch_size, dtype=torch.int64)
            cap_rand = None

        self.cursor += batch_size

        if self.horizontal_flip:
            flip_all = (torch.rand((batch_size, 1, 1, 1), device=rng_device, generator=generator) < 0.5).cpu()
        else:
            flip_all = None

        # All ranks see the same assignments and flips. Materialize pixels only
        # for the rows needed on this rank, including negatives from other ranks.
        global_ids = self.split_image_ids[pos]
        if self.include_wrong_real:
            perm = self._color_derangement(self.unique_color_ids[global_ids], self.unique_class_ids[global_ids])
        rows = local if local is not None else slice(None)
        img_ids = global_ids[rows]
        if cap_rand is not None:
            cap_rand = cap_rand[rows]
        starts = self.image_row_starts[img_ids]
        counts = self.image_row_counts[img_ids]
        if cap_rand is not None:
            offsets = torch.floor(cap_rand * counts.to(torch.float32)).to(torch.int64).clamp(min=0)
            offsets = torch.minimum(offsets, counts - 1)
        else:
            offsets = torch.zeros_like(starts)
        row_ids = self.flat_rows_by_image[starts + offsets]

        real = self._images(img_ids, flip_all[rows] if flip_all is not None else None)
        text_pooled = self.pooled_fp16[row_ids].to(torch.float32)

        batch: dict[str, torch.Tensor] = {
            "real": real,
            "text_pooled": text_pooled,
            "row_id": row_ids,
        }
        if self.include_wrong_real:
            if local is None:
                batch["wrong_real"] = real[perm].contiguous()
            else:
                wrong = perm[rows]
                batch["wrong_real"] = self._images(global_ids[wrong], flip_all[wrong] if flip_all is not None else None)
        if self.include_jev and self.jev_ids_i32 is not None and self.jev_mask_u8 is not None:
            batch["jev_input_ids"] = self.jev_ids_i32[row_ids].to(torch.int64)
            batch["jev_attention_mask"] = self.jev_mask_u8[row_ids].to(torch.int64)
        return batch

    def state_dict(self) -> dict[str, int]:
        return {"cursor": self.cursor}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if (
            not isinstance(state, dict)
            or set(state) != {"cursor"}
            or type(state["cursor"]) is not int
            or state["cursor"] < 0
            or (self.sampling == "sequential" and state["cursor"] > len(self))
        ):
            raise ValueError("Invalid TextImagePairData cursor state")
        self.cursor = state["cursor"]

    def resume_identity(self) -> dict[str, Any]:
        ident: dict[str, Any] = {
            "dataset": "TextImagePairData",
            "pairs_sha256": self.pairs_sha256,
            "split": self.split,
            "sampling": self.sampling,
            "sample_count": len(self),
            "image_size": self.image_size,
            "jev_size": self.jev_size,
            "horizontal_flip": self.horizontal_flip,
            "include_jev": self.include_jev,
            "include_wrong_real": self.include_wrong_real,
            "siglip2_model": SIGLIP2_MODEL_ID,
            "jev_model": JEV_MODEL_ID if self.include_jev else None,
        }
        if self.include_wrong_real:
            ident["negative_sampling"] = "global-distinct-v1"
        if self.jev_prompt_style != "match":
            ident["jev_prompt_style"] = self.jev_prompt_style
        if self.center_text:
            ident["center_text"] = True
        return ident


def _slerp(v0: torch.Tensor, v1: torch.Tensor, t: float) -> torch.Tensor:
    v0 = F.normalize(v0.float(), dim=-1)
    v1 = F.normalize(v1.float(), dim=-1)
    dot = torch.clamp((v0 * v1).sum(dim=-1, keepdim=True), -0.9999, 0.9999)
    omega = torch.acos(dot)
    sin_omega = torch.sin(omega)
    if float(sin_omega.abs().max().item()) < 1e-5:
        return F.normalize((1.0 - t) * v0 + t * v1, dim=-1)
    s0 = torch.sin((1.0 - t) * omega) / sin_omega
    s1 = torch.sin(t * omega) / sin_omega
    return F.normalize(s0 * v0 + s1 * v1, dim=-1)


class FixedPromptConditioner(nn.Module):
    """Zero-parameter Observatory preview helper emitting a fixed or slerp SigLIP2 prompt embedding."""

    def __init__(
        self,
        root: str | Path,
        prompt_name: str = "red",
        end_prompt_name: str | None = None,
        cols: int = 4,
        center_text: bool = False,
        image_size: int = 128,
    ):
        super().__init__()
        root_path = Path(root).expanduser().resolve()
        cache_path = root_path / "cache" / "siglip2_base_p16_224.pt"
        sig_cache = torch.load(cache_path, map_location="cpu", weights_only=False)
        preview_map = sig_cache["preview_prompts"]
        if prompt_name not in preview_map:
            raise ValueError(f"Unknown preview prompt {prompt_name!r}; available: {sorted(preview_map)}")
        train_mean = _compute_train_text_mean(root_path, image_size=int(image_size)) if center_text else None

        def _prep(raw_vec: torch.Tensor) -> torch.Tensor:
            v = F.normalize(raw_vec.float().reshape(1, -1), dim=-1)
            if train_mean is not None:
                v = F.normalize(v - train_mean, dim=-1)
            return v

        emb0 = _prep(preview_map[prompt_name]["pooled"])
        self.register_buffer("emb0", emb0)
        self.cols = int(cols)
        if end_prompt_name is not None:
            if end_prompt_name not in preview_map:
                raise ValueError(f"Unknown end preview prompt {end_prompt_name!r}; available: {sorted(preview_map)}")
            emb1 = _prep(preview_map[end_prompt_name]["pooled"])
            self.register_buffer("emb1", emb1)
            self.mode = "slerp"
        else:
            self.register_buffer("emb1", emb0.clone())
            self.mode = "fixed"

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        bsz = latent.shape[0]
        if self.mode == "fixed" or self.cols <= 1:
            return self.emb0.to(device=latent.device, dtype=latent.dtype).expand(bsz, -1).contiguous()
        e0 = self.emb0.to(device=latent.device, dtype=torch.float32)
        e1 = self.emb1.to(device=latent.device, dtype=torch.float32)
        rows = []
        for idx in range(bsz):
            t = (idx % self.cols) / float(self.cols - 1)
            rows.append(_slerp(e0, e1, t))
        return torch.cat(rows, dim=0).to(dtype=latent.dtype)


class RepeatRowLatent(nn.Module):
    """Repeat each row's latent across `cols` columns so slerp grids hold z fixed across each row."""

    def __init__(self, cols: int = 4):
        super().__init__()
        self.cols = int(cols)

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        bsz = latent.shape[0]
        if self.cols <= 1:
            return latent
        indices = torch.arange(bsz, device=latent.device) // self.cols
        return latent[indices]


# ---------------------------------------------------------------------------
# Process-level frozen Jev singleton (never duplicated on EMA deepcopy or ckpt)
# ---------------------------------------------------------------------------

class _SharedFrozenJev:
    def __init__(self, model_id: str, dtype_name: str):
        self.model_id = model_id
        self.dtype_name = dtype_name
        self._lock = threading.Lock()
        self._models_by_device: dict[str, Any] = {}
        self.img_token_id: int | None = None

    def get(self, device: torch.device):
        key = str(device)
        cached = self._models_by_device.get(key)
        if cached is not None:
            return cached, self.img_token_id
        with self._lock:
            cached = self._models_by_device.get(key)
            if cached is not None:
                return cached, self.img_token_id
            from transformers import Qwen3_5ForConditionalGeneration

            dtype = torch.float32 if self.dtype_name == "float32" else torch.bfloat16
            model = Qwen3_5ForConditionalGeneration.from_pretrained(
                self.model_id, dtype=dtype, attn_implementation="sdpa"
            )
            # We only call model.model(...) during training and never need the 248k-vocab lm_head!
            # Keep only the inner multimodal model on GPU to save ~1.0 GB FP32 VRAM.
            inner = model.model.to(device=device, dtype=dtype).eval().requires_grad_(False)
            self.img_token_id = int(model.config.image_token_id)
            del model
            self._models_by_device[key] = inner
            return inner, self.img_token_id


_JEV_SINGLETONS: dict[tuple[str, str], _SharedFrozenJev] = {}
_JEV_SINGLETON_LOCK = threading.Lock()


def _get_shared_jev(model_id: str, dtype_name: str) -> _SharedFrozenJev:
    key = (model_id, dtype_name)
    with _JEV_SINGLETON_LOCK:
        handle = _JEV_SINGLETONS.get(key)
        if handle is None:
            handle = _SharedFrozenJev(model_id, dtype_name)
            _JEV_SINGLETONS[key] = handle
        return handle


_D_PIXEL_128_HNDL = """
def nonorm_block(h, heads, ffn_dim, h_dim, w_dim):
    b = attention(h, heads, dropout=0.0, qkv_bias=True, out_bias=True, rope=True, spatial_shape=(h_dim, w_dim), name="attn")
    h = add(h, b)
    b = feed_forward(h, ffn_dim, activation="gelu", dropout=0.0, name="ffn")
    h = add(h, b)
    return h

# Stage 1: 128x128 -> 32x32 (1024 tokens, dim=64) with true 2D Chebyshev windowed attention (9x9)
p = patch_embed(x, 64, 4, name="pix_patch32")
p = pos_embed(p, 1024, name="pix_pos32")
b = attention(p, 2, dropout=0.0, qkv_bias=True, out_bias=True, rope=True, spatial_shape=(32, 32), window_size=5, window_mode="2d", name="pix_s32_attn")
p = add(p, b)
b = feed_forward(p, 192, activation="gelu", dropout=0.0, name="pix_s32_ffn")
p = add(p, b)

# Stage 2: 32x32 -> 16x16 (256 tokens, dim=128)
p = permute(p, 2, 1)
p = reshape(p, 64, 32, 32)
p = patch_embed(p, 128, 2, name="pix_patch16")
p = pos_embed(p, 256, name="pix_pos16")
p = nonorm_block(p, 4, 384, 16, 16, name="pix_s16")

# Stage 3: 16x16 -> 8x8 (64 tokens, dim=192)
p = permute(p, 2, 1)
p = reshape(p, 128, 16, 16)
p = patch_embed(p, 192, 2, name="pix_patch8")
p = pos_embed(p, 64, name="pix_pos8")
for _ in range(2):
    p = nonorm_block(p, 6, 576, 8, 8, name="pix_s8")

p = pool_tokens(p, mode="mean", name="pix_pool")
out = linear(p, 1, init={"weight": normal(std=1e-3), "bias": 0}, name="pix_score")
"""

_D_PIXEL_64_HNDL = """
def nonorm_block(h, heads, ffn_dim, h_dim, w_dim):
    b = attention(h, heads, dropout=0.0, qkv_bias=True, out_bias=True, rope=True, spatial_shape=(h_dim, w_dim), name="attn")
    h = add(h, b)
    b = feed_forward(h, ffn_dim, activation="gelu", dropout=0.0, name="ffn")
    h = add(h, b)
    return h

# Stage 1: 64x64 -> 16x16 (256 tokens, dim=96)
p = patch_embed(x, 96, 4, name="pix_patch16")
p = pos_embed(p, 256, name="pix_pos16")
p = nonorm_block(p, 3, 288, 16, 16, name="pix_s16")

# Stage 2: 16x16 -> 8x8 (64 tokens, dim=192)
p = permute(p, 2, 1)
p = reshape(p, 96, 16, 16)
p = patch_embed(p, 192, 2, name="pix_patch8")
p = pos_embed(p, 64, name="pix_pos8")
for _ in range(2):
    p = nonorm_block(p, 6, 576, 8, 8, name="pix_s8")

p = pool_tokens(p, mode="mean", name="pix_pool")
out = linear(p, 1, init={"weight": normal(std=1e-3), "bias": 0}, name="pix_score")
"""


class JevPixelHybridCritic(nn.Module):
    """Frozen IntelligenceLab/Jev-Vision-0.8B + pure zero-norm GELU head + HNDL 2D-RoPE D_pixel.

    The frozen Jev model is kept in a process-level singleton outside `_modules`, so
    EMA `copy.deepcopy`, checkpoint serialization, and `initialize_fresh_parameters`
    never clone, save, or overwrite the 800M frozen backbone.
    """

    def __init__(
        self,
        model_id: str = JEV_MODEL_ID,
        image_size: int = 128,
        jev_size: int = 128,
        jev_hidden_size: int = 1024,
        head_hidden: int = 512,
        jev_dtype: str = "float32",
    ):
        super().__init__()
        self.model_id = str(model_id)
        self.image_size = int(image_size)
        self.jev_size = int(jev_size)
        self.jev_dtype = str(jev_dtype)

        # Process-level singleton handle stored off `_modules` so deepcopy/state_dict stay lightweight.
        object.__setattr__(self, "_jev_handle", _get_shared_jev(self.model_id, self.jev_dtype))

        # Pure zero-norm GELU critic head over Jev's Answer: hidden state (1024-d)
        self.jev_fc1 = nn.Linear(int(jev_hidden_size), int(head_hidden))
        self.jev_fc2 = nn.Linear(int(head_hidden), 1)

        # Mandatory anti-attractor pure zero-norm 2D-RoPE HNDL D_pixel ViT directly on RGB pixels
        from .hndl_networks import HNDLNetwork

        if self.image_size == 128:
            pix_src = _D_PIXEL_128_HNDL
        elif self.image_size == 64:
            pix_src = _D_PIXEL_64_HNDL
        else:
            raise ValueError(f"Unsupported image_size={self.image_size} for JevPixelHybridCritic (expected 64 or 128)")
        self.d_pixel = HNDLNetwork(
            source=pix_src,
            input_shape=("B", 3, self.image_size, self.image_size),
            output_shape=("B", 1),
        )

    def __deepcopy__(self, memo):
        cls = self.__class__
        result = cls.__new__(cls)
        memo[id(self)] = result
        nn.Module.__init__(result)
        for k, v in self.__dict__.items():
            if k == "_jev_handle":
                object.__setattr__(result, k, v)
            elif k in ("_parameters", "_buffers", "_modules"):
                continue
            else:
                object.__setattr__(result, k, copy.deepcopy(v, memo))
        for k, v in self._parameters.items():
            result._parameters[k] = copy.deepcopy(v, memo)
        for k, v in self._buffers.items():
            result._buffers[k] = copy.deepcopy(v, memo)
        for k, v in self._modules.items():
            result._modules[k] = copy.deepcopy(v, memo)
        return result

    def forward(
        self,
        candidate: torch.Tensor,
        jev_input_ids: torch.Tensor,
        jev_attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        if candidate.ndim != 4 or candidate.shape[1] != 3:
            raise ValueError(f"JevPixelHybridCritic expects NCHW RGB candidate, got {tuple(candidate.shape)}")

        jev_inner, img_token_id = self._jev_handle.get(candidate.device)
        jev_img = candidate
        if jev_img.shape[-2:] != (self.jev_size, self.jev_size):
            jev_img = F.interpolate(jev_img, size=(self.jev_size, self.jev_size), mode="bilinear", align_corners=False)

        target_dtype = torch.float32 if self.jev_dtype == "float32" else torch.bfloat16
        pv, thw = diff_patchify_qwen35(jev_img.to(dtype=target_dtype))

        # Trim shared leading left-padding columns for this batch to skip wasted DeltaNet chunks.
        active_cols = jev_attention_mask.any(dim=0)
        if bool(active_cols.any()):
            first_active = int(active_cols.nonzero(as_tuple=False)[0].item())
            if first_active > 0:
                jev_input_ids = jev_input_ids[:, first_active:]
                jev_attention_mask = jev_attention_mask[:, first_active:]
        mm_token_type_ids = (jev_input_ids == img_token_id).to(torch.long)

        has_dual = fwAD.unpack_dual(candidate).tangent is not None
        if has_dual:
            with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                out = jev_inner(
                    input_ids=jev_input_ids,
                    attention_mask=jev_attention_mask,
                    mm_token_type_ids=mm_token_type_ids,
                    pixel_values=pv,
                    image_grid_thw=thw,
                    use_cache=False,
                )
        else:
            out = jev_inner(
                input_ids=jev_input_ids,
                attention_mask=jev_attention_mask,
                mm_token_type_ids=mm_token_type_ids,
                pixel_values=pv,
                image_grid_thw=thw,
                use_cache=False,
            )

        h_ans = out.last_hidden_state[:, -1, :].float()
        score_jev = self.jev_fc2(F.gelu(self.jev_fc1(h_ans)))
        score_pixel = self.d_pixel(candidate.float())
        return score_jev + score_pixel


# ---------------------------------------------------------------------------
# Automated Quantitative Evaluation Suite (SigLIP2 + Jev zero-shot alignment)
# ---------------------------------------------------------------------------

class TextImageEvalSuite:
    """Single-pass text-to-image alignment evaluator for HyperGAN interval evaluations.

    Computes on the held-out validation split:
      - siglip2_cos_gen / siglip2_cos_real: L2-normalized SigLIP2 cosine similarity
      - siglip2_margin: paired minus shuffled cosine margin (gen vs wrong caption)
      - siglip2_r1: Top-1 image->text retrieval accuracy over 64-sample prompt banks
      - jev_p_yes_gen / jev_p_yes_wrong / jev_margin_gen / jev_p_yes_real:
        zero-shot Jev-Vision-0.8B decision probability P(Yes) (runs in BF16 for ~1.7 GB VRAM)
    """

    def __init__(
        self,
        root: str | Path = "/nvme/data/text-to-image/xs",
        split: str = "val",
        siglip2_model_id: str = SIGLIP2_MODEL_ID,
        jev_model_id: str = JEV_MODEL_ID,
        image_size: int = 128,
        jev_size: int = 128,
        retrieval_bank: int = 64,
        include_jev: bool = True,
        include_jev3: bool = False,
    ):
        self.root = str(Path(root).expanduser().resolve())
        self.split = str(split)
        self.siglip2_model_id = str(siglip2_model_id)
        self.jev_model_id = str(jev_model_id)
        self.image_size = int(image_size)
        self.jev_size = int(jev_size)
        self.retrieval_bank = int(retrieval_bank)
        self.include_jev = bool(include_jev)
        self.include_jev3 = bool(include_jev3)

    def describe(self) -> dict[str, Any]:
        outputs: dict[str, dict[str, str]] = {
            "siglip2_cos_gen": {
                "label": "SigLIP2 Cos (Gen)",
                "unit": "cos",
                "direction": "maximize",
                "description": "Mean SigLIP2-base-patch16-224 cosine similarity between generated images and paired val captions.",
            },
            "siglip2_cos_real": {
                "label": "SigLIP2 Cos (Real)",
                "unit": "cos",
                "direction": "maximize",
                "description": "Reference upper bound: SigLIP2 cosine similarity on real val images and paired captions.",
            },
            "siglip2_margin": {
                "label": "SigLIP2 Margin",
                "unit": "cos",
                "direction": "maximize",
                "description": "Paired minus mismatched SigLIP2 cosine margin: sim(gen(t), t) - sim(gen(t), t_wrong).",
            },
            "siglip2_r1": {
                "label": "SigLIP2 R@1",
                "unit": "ratio",
                "direction": "maximize",
                "description": f"Top-1 retrieval accuracy matching generated images to captions inside {self.retrieval_bank}-prompt banks.",
            },
        }
        if self.include_jev:
            outputs.update({
                "jev_p_yes_gen": {
                    "label": "Jev P(Yes) Gen",
                    "unit": "prob",
                    "direction": "maximize",
                    "description": "Zero-shot Jev-Vision-0.8B P(Yes) on generated (image, paired caption) val pairs.",
                },
                "jev_p_yes_wrong": {
                    "label": "Jev P(Yes) Wrong",
                    "unit": "prob",
                    "direction": "minimize",
                    "description": "Zero-shot Jev-Vision-0.8B P(Yes) on generated (image, mismatched caption) val pairs.",
                },
                "jev_margin_gen": {
                    "label": "Jev P(Yes) Margin",
                    "unit": "prob",
                    "direction": "maximize",
                    "description": "Zero-shot Jev-Vision-0.8B alignment margin: P(Yes|match) - P(Yes|mismatch) on generated images.",
                },
                "jev_p_yes_real": {
                    "label": "Jev P(Yes) Real",
                    "unit": "prob",
                    "direction": "maximize",
                    "description": "Reference upper bound: zero-shot Jev-Vision-0.8B P(Yes) on real val images.",
                },
            })
        if self.include_jev3:
            outputs.update({
                "jev3_p_real_match": {
                    "label": "Jev3 P(Real+Match) Gen",
                    "unit": "prob",
                    "direction": "maximize",
                    "description": "3-way Jev P(A: sharp realistic photograph matching description) on generated val images.",
                },
                "jev3_p_synth": {
                    "label": "Jev3 P(Synth/Blurry) Gen",
                    "unit": "prob",
                    "direction": "minimize",
                    "description": "3-way Jev P(B: blurry, distorted, or synthetic generated image) on generated val images.",
                },
                "jev3_p_real_match_real": {
                    "label": "Jev3 P(Real+Match) Real",
                    "unit": "prob",
                    "direction": "maximize",
                    "description": "Reference upper bound: 3-way Jev P(A) on real val images.",
                },
            })
        return {"kind": "scalars", "outputs": outputs}

    def evaluate(self, *, batches, context) -> dict[str, float]:
        from transformers import AutoModel, AutoProcessor, Qwen3_5ForConditionalGeneration

        # Load deterministic sequential split metadata matching TextImagePairData(split, sampling="sequential")
        root_path = Path(self.root)
        cache_dir = root_path / "cache"
        img_cache = torch.load(cache_dir / f"images_{self.image_size}.pt", map_location="cpu", weights_only=False)
        sig_cache = torch.load(cache_dir / "siglip2_base_p16_224.pt", map_location="cpu", weights_only=False)
        split_img_ids = torch.tensor(
            [i for i, sp in enumerate(img_cache["unique_splits"]) if sp == self.split], dtype=torch.int64
        )
        canonical_rows = img_cache["flat_rows_by_image"][img_cache["image_row_starts"][split_img_ids]].to(torch.int64)
        all_txt_pooled = F.normalize(sig_cache["pooled_fp16"][canonical_rows].to(torch.float32), dim=-1)

        all_jev_ids = None
        all_jev_mask = None
        if self.include_jev:
            jev_cache = torch.load(cache_dir / f"jev_0.8b_{self.jev_size}.pt", map_location="cpu", weights_only=False)
            all_jev_ids = jev_cache["input_ids_i32"][canonical_rows].to(torch.int64)
            all_jev_mask = jev_cache["attention_mask_u8"][canonical_rows].to(torch.int64)

        all_jev3_ids = None
        all_jev3_mask = None
        if self.include_jev3:
            jev3_cache = torch.load(cache_dir / f"jev_0.8b_{self.jev_size}_3way.pt", map_location="cpu", weights_only=False)
            all_jev3_ids = jev3_cache["input_ids_i32"][canonical_rows].to(torch.int64)
            all_jev3_mask = jev3_cache["attention_mask_u8"][canonical_rows].to(torch.int64)

        siglip = None
        jev = None
        w_ab = None
        w_abc = None
        img_token_id = None
        current_device = None

        gen_img_embs = []
        real_img_embs = []
        txt_embs = []

        jev_p_gen_list: list[float] = []
        jev_p_wrong_list: list[float] = []
        jev_p_real_list: list[float] = []
        jev3_pa_gen_list: list[float] = []
        jev3_pb_gen_list: list[float] = []
        jev3_pa_real_list: list[float] = []
        cursor = 0

        with torch.inference_mode():
            for batch in batches:
                gen = batch["generated"]
                ref = batch["reference"]
                bsz = int(gen.shape[0])
                txt = all_txt_pooled[cursor:cursor + bsz]

                if current_device is None:
                    current_device = gen.device
                    siglip_full = AutoModel.from_pretrained(self.siglip2_model_id, dtype=torch.float32)
                    siglip = siglip_full.vision_model.to(current_device).eval().requires_grad_(False)
                    del siglip_full
                    if self.include_jev or self.include_jev3:
                        proc = AutoProcessor.from_pretrained(self.jev_model_id)
                        id_a = proc.tokenizer.encode("A", add_special_tokens=False)[-1]
                        id_b = proc.tokenizer.encode("B", add_special_tokens=False)[-1]
                        id_c = proc.tokenizer.encode("C", add_special_tokens=False)[-1]
                        jev_full = Qwen3_5ForConditionalGeneration.from_pretrained(
                            self.jev_model_id, dtype=torch.bfloat16, attn_implementation="sdpa"
                        )
                        w_ab = jev_full.lm_head.weight[[id_a, id_b]].detach().to(current_device, torch.float32)
                        w_abc = jev_full.lm_head.weight[[id_a, id_b, id_c]].detach().to(current_device, torch.float32)
                        img_token_id = int(jev_full.config.image_token_id)
                        jev = jev_full.model.to(current_device, torch.bfloat16).eval().requires_grad_(False)
                        del jev_full

                # SigLIP2 image processor uses mean=0.5, std=0.5 -> [-1, 1] resized to 224x224
                gen_224 = F.interpolate(gen.float().clamp(-1.0, 1.0), size=(224, 224), mode="bilinear", align_corners=False)
                ref_224 = F.interpolate(ref.float().clamp(-1.0, 1.0), size=(224, 224), mode="bilinear", align_corners=False)
                v_gen = F.normalize(siglip(pixel_values=gen_224).pooler_output.float(), dim=-1)
                v_ref = F.normalize(siglip(pixel_values=ref_224).pooler_output.float(), dim=-1)

                gen_img_embs.append(v_gen.cpu())
                real_img_embs.append(v_ref.cpu())
                txt_embs.append(txt)

                if (self.include_jev or self.include_jev3) and jev is not None:
                    gen_j = gen.float().clamp(-1.0, 1.0)
                    ref_j = ref.float().clamp(-1.0, 1.0)
                    if gen_j.shape[-2:] != (self.jev_size, self.jev_size):
                        gen_j = F.interpolate(gen_j, size=(self.jev_size, self.jev_size), mode="bilinear", align_corners=False)
                        ref_j = F.interpolate(ref_j, size=(self.jev_size, self.jev_size), mode="bilinear", align_corners=False)
                    pv_g, thw_g = diff_patchify_qwen35(gen_j.to(torch.bfloat16))
                    pv_r, thw_r = diff_patchify_qwen35(ref_j.to(torch.bfloat16))

                    if self.include_jev and w_ab is not None and all_jev_ids is not None and all_jev_mask is not None:
                        ids = all_jev_ids[cursor:cursor + bsz].to(current_device)
                        mask = all_jev_mask[cursor:cursor + bsz].to(current_device)
                        active_cols = mask.any(dim=0)
                        if bool(active_cols.any()):
                            first_active = int(active_cols.nonzero(as_tuple=False)[0].item())
                            if first_active > 0:
                                ids = ids[:, first_active:]
                                mask = mask[:, first_active:]
                        shift = max(1, bsz // 2)
                        ids_wrong = torch.roll(ids, shifts=shift, dims=0)
                        mask_wrong = torch.roll(mask, shifts=shift, dims=0)
                        mm_ok = (ids == img_token_id).to(torch.long)
                        mm_wr = (ids_wrong == img_token_id).to(torch.long)

                        h_g = jev(input_ids=ids, attention_mask=mask, mm_token_type_ids=mm_ok, pixel_values=pv_g, image_grid_thw=thw_g, use_cache=False).last_hidden_state[:, -1, :].float()
                        h_gw = jev(input_ids=ids_wrong, attention_mask=mask_wrong, mm_token_type_ids=mm_wr, pixel_values=pv_g, image_grid_thw=thw_g, use_cache=False).last_hidden_state[:, -1, :].float()
                        h_r = jev(input_ids=ids, attention_mask=mask, mm_token_type_ids=mm_ok, pixel_values=pv_r, image_grid_thw=thw_r, use_cache=False).last_hidden_state[:, -1, :].float()

                        p_g = torch.softmax(h_g @ w_ab.T, dim=-1)[:, 0]
                        p_gw = torch.softmax(h_gw @ w_ab.T, dim=-1)[:, 0]
                        p_r = torch.softmax(h_r @ w_ab.T, dim=-1)[:, 0]
                        jev_p_gen_list.extend(p_g.cpu().tolist())
                        jev_p_wrong_list.extend(p_gw.cpu().tolist())
                        jev_p_real_list.extend(p_r.cpu().tolist())

                    if self.include_jev3 and w_abc is not None and all_jev3_ids is not None and all_jev3_mask is not None:
                        ids3 = all_jev3_ids[cursor:cursor + bsz].to(current_device)
                        mask3 = all_jev3_mask[cursor:cursor + bsz].to(current_device)
                        active_cols3 = mask3.any(dim=0)
                        if bool(active_cols3.any()):
                            first_active3 = int(active_cols3.nonzero(as_tuple=False)[0].item())
                            if first_active3 > 0:
                                ids3 = ids3[:, first_active3:]
                                mask3 = mask3[:, first_active3:]
                        mm3 = (ids3 == img_token_id).to(torch.long)
                        h3_g = jev(input_ids=ids3, attention_mask=mask3, mm_token_type_ids=mm3, pixel_values=pv_g, image_grid_thw=thw_g, use_cache=False).last_hidden_state[:, -1, :].float()
                        h3_r = jev(input_ids=ids3, attention_mask=mask3, mm_token_type_ids=mm3, pixel_values=pv_r, image_grid_thw=thw_r, use_cache=False).last_hidden_state[:, -1, :].float()
                        p3_g = torch.softmax(h3_g @ w_abc.T, dim=-1)
                        p3_r = torch.softmax(h3_r @ w_abc.T, dim=-1)
                        jev3_pa_gen_list.extend(p3_g[:, 0].cpu().tolist())
                        jev3_pb_gen_list.extend(p3_g[:, 1].cpu().tolist())
                        jev3_pa_real_list.extend(p3_r[:, 0].cpu().tolist())
                cursor += bsz

        if not gen_img_embs:
            raise ValueError("TextImageEvalSuite received zero batches")

        V_gen = torch.cat(gen_img_embs, dim=0)
        V_ref = torch.cat(real_img_embs, dim=0)
        T_all = torch.cat(txt_embs, dim=0)
        n_total = int(V_gen.shape[0])

        cos_gen = (V_gen * T_all).sum(dim=-1)
        cos_real = (V_ref * T_all).sum(dim=-1)
        T_wrong = torch.roll(T_all, shifts=max(1, n_total // 2), dims=0)
        cos_wrong = (V_gen * T_wrong).sum(dim=-1)
        margin = (cos_gen - cos_wrong).mean().item()

        # Top-1 retrieval accuracy across deterministic banks of size `retrieval_bank`
        bank = min(self.retrieval_bank, n_total)
        hits, counted = 0, 0
        for start in range(0, n_total - bank + 1, bank):
            sim = V_gen[start:start + bank] @ T_all[start:start + bank].T
            preds = sim.argmax(dim=-1)
            hits += int((preds == torch.arange(bank)).sum().item())
            counted += bank
        r1 = hits / max(1, counted)

        metrics: dict[str, float] = {
            "siglip2_cos_gen": float(cos_gen.mean().item()),
            "siglip2_cos_real": float(cos_real.mean().item()),
            "siglip2_margin": float(margin),
            "siglip2_r1": float(r1),
        }
        if self.include_jev and jev_p_gen_list:
            pg = sum(jev_p_gen_list) / len(jev_p_gen_list)
            pw = sum(jev_p_wrong_list) / len(jev_p_wrong_list)
            pr = sum(jev_p_real_list) / len(jev_p_real_list)
            metrics.update({
                "jev_p_yes_gen": float(pg),
                "jev_p_yes_wrong": float(pw),
                "jev_margin_gen": float(pg - pw),
                "jev_p_yes_real": float(pr),
            })
        if self.include_jev3 and jev3_pa_gen_list:
            metrics.update({
                "jev3_p_real_match": float(sum(jev3_pa_gen_list) / len(jev3_pa_gen_list)),
                "jev3_p_synth": float(sum(jev3_pb_gen_list) / len(jev3_pb_gen_list)),
                "jev3_p_real_match_real": float(sum(jev3_pa_real_list) / len(jev3_pa_real_list)),
            })
        for k, v in metrics.items():
            if not math.isfinite(v):
                raise ValueError(f"Nonfinite evaluation metric {k}={v}")
        return metrics
