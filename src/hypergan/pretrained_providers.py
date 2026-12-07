"""Trusted external checkpoint architectures exposed through native HNDL.

Providers construct published library models without downloading weights.
HNDL verifies and loads the configured local artifact and selects its output.
"""
from collections.abc import Mapping
from contextlib import contextmanager
from functools import lru_cache
import importlib
import math
import os
from pathlib import Path
import sys
import threading


def _torchvision_resnet18():
    # Keep torchvision optional for every network that does not request it.
    try:
        from torchvision.models import resnet18
        from torch import nn
    except ImportError as exc:
        raise ImportError('The torchvision_resnet18 provider requires hypergan[cifar]') from exc
    model = resnet18(weights=None)
    # Intermediate features participate in gradient penalties. Avoid mutation
    # of tensors retained by autograd or selected by the pretrained operator.
    for module in model.modules():
        if isinstance(module, nn.ReLU):
            module.inplace = False
    return model


def _resnet18_shape_fn(input_shape, output="features", layer="", readout="", layers=()):
    """Symbolic shape calculation for ResNet-18 without weight tracing or module instantiation."""
    b = input_shape[0]
    h = input_shape[2] if len(input_shape) > 2 else 32
    w = input_shape[3] if len(input_shape) > 3 else 32

    def _ceil_div(value, divisor):
        return (value + divisor - 1) // divisor

    layer_map = {
        "layer1": (b, 64, _ceil_div(h, 4), _ceil_div(w, 4)),
        "layer2": (b, 128, _ceil_div(h, 8), _ceil_div(w, 8)),
        "layer3": (b, 256, _ceil_div(h, 16), _ceil_div(w, 16)),
        "layer4": (b, 512, _ceil_div(h, 32), _ceil_div(w, 32)),
    }
    if layers:
        return tuple(layer_map.get(l, (b, 512, _ceil_div(h, 32), _ceil_div(w, 32))) for l in layers)
    if layer:
        return layer_map.get(layer, (b, 512, _ceil_div(h, 32), _ceil_div(w, 32)))
    if output == "features":
        return (b, 512)
    if output in ("logits", "classifier"):
        return (b, 1000)
    return (b, 512)


def _mae_vitb16_shape_fn(input_shape, output="features", layer="", readout="", layers=()):
    """Symbolic shape calculation for MAE ViT-B/16 without meta-device weight tracing."""
    if len(input_shape) != 4:
        raise ValueError('MAE ViT-B/16 expects 4D NCHW RGB input shape')
    b, c, h, w = input_shape
    if c is not None and c != 3:
        raise ValueError(f'MAE ViT-B/16 expects 3 RGB channels, got {c}')
    if (
        type(h) is not int
        or type(w) is not int
        or h < 16
        or w < 16
        or h % 16 != 0
        or w % 16 != 0
    ):
        raise ValueError('MAE ViT-B/16 expects RGB images with positive dimensions divisible by 16')
    grid_h = h // 16
    grid_w = w // 16
    num_patches = grid_h * grid_w
    if readout == "patch_tokens":
        return (b, num_patches, 768)
    if readout == "multidepth":
        return (b, 3072, grid_h, grid_w)

    def _layer_shape(name):
        if name == "patch_embed":
            return (b, num_patches, 768)
        if name == "patch_embed.proj":
            return (b, 768, grid_h, grid_w)
        if name == "fc_norm":
            return (b, 768)
        if name.startswith("blocks."):
            parts = name.split(".")
            if len(parts) >= 2 and parts[1].isdigit() and 0 <= int(parts[1]) < 12:
                tail = ".".join(parts[2:])
                if tail == "attn.qkv":
                    return (b, 1 + num_patches, 2304)
                if tail == "mlp.fc1":
                    return (b, 1 + num_patches, 3072)
                return (b, 1 + num_patches, 768)
        return (b, 768)

    if layers:
        return tuple(_layer_shape(name) for name in layers)
    if layer:
        return _layer_shape(layer)
    return (b, 768)


def _mae_vitb16_grid(x):
    if x.ndim != 4 or x.shape[1] != 3 or any(size < 16 or size % 16 for size in x.shape[-2:]):
        raise ValueError('MAE ViT-B/16 expects RGB images with positive dimensions divisible by 16')
    return x.shape[-2] // 16, x.shape[-1] // 16


@lru_cache(maxsize=1)
def _mae_vitb16_class():
    """Build the self-contained PyTorch MAE ViT-B/16 class lazily to keep imports torch-free."""
    import torch
    from torch import nn
    import torch.nn.functional as F

    def _unit_layer_norm(tokens, dim, eps=1e-6):
        if tokens.dtype in (torch.float16, torch.bfloat16):
            return F.layer_norm(tokens.float(), (dim,), eps=eps).to(tokens.dtype)
        return F.layer_norm(tokens, (dim,), eps=eps)

    class _MAELayerNorm(nn.LayerNorm):
        """FP32-accurate LayerNorm preserving dual-tensor tangent dtype in half/bf16."""

        def forward(self, x):
            if x.dtype in (torch.float16, torch.bfloat16):
                weight = self.weight.float() if self.weight is not None else None
                bias = self.bias.float() if self.bias is not None else None
                return F.layer_norm(x.float(), self.normalized_shape, weight, bias, self.eps).to(x.dtype)
            return super().forward(x)

    class _MAEAttention(nn.Module):
        def __init__(self, dim, num_heads):
            super().__init__()
            self.num_heads = num_heads
            self.head_dim = dim // num_heads
            self.scale = self.head_dim ** -0.5
            self.qkv = nn.Linear(dim, dim * 3, bias=True)
            self.proj = nn.Linear(dim, dim, bias=True)

        def forward(self, x):
            bsz, n_tokens, channels = x.shape
            qkv = (
                self.qkv(x)
                .reshape(bsz, n_tokens, 3, self.num_heads, self.head_dim)
                .permute(2, 0, 3, 1, 4)
            )
            q, k, v = qkv.unbind(0)
            has_dual_grad = (
                torch.is_grad_enabled()
                and (q.requires_grad or k.requires_grad or v.requires_grad)
                and torch.autograd.forward_ad.unpack_dual(q).tangent is not None
            )
            with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                if has_dual_grad:
                    # Avoid PyTorch's in-place Exp version-counter failure in _safe_softmax
                    # when differentiating a forward-AD tangent back through q/k/v.
                    scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale
                    s32 = scores.float()
                    ex = torch.exp(s32 - s32.amax(dim=-1, keepdim=True))
                    probs = (ex / ex.sum(dim=-1, keepdim=True)).to(q.dtype)
                    out = torch.matmul(probs, v)
                else:
                    out = F.scaled_dot_product_attention(q, k, v, scale=self.scale)
            return self.proj(out.transpose(1, 2).reshape(bsz, n_tokens, channels))

    class _MAEMlp(nn.Module):
        def __init__(self, dim, hidden_dim):
            super().__init__()
            self.fc1 = nn.Linear(dim, hidden_dim, bias=True)
            self.fc2 = nn.Linear(hidden_dim, dim, bias=True)

        def forward(self, x):
            return self.fc2(F.gelu(self.fc1(x)))

    class _MAEBlock(nn.Module):
        def __init__(self, dim, num_heads, mlp_ratio=4.0):
            super().__init__()
            self.norm1 = _MAELayerNorm(dim, eps=1e-6)
            self.attn = _MAEAttention(dim, num_heads)
            self.norm2 = _MAELayerNorm(dim, eps=1e-6)
            self.mlp = _MAEMlp(dim, int(dim * mlp_ratio))

        def forward(self, x):
            x = x + self.attn(self.norm1(x))
            x = x + self.mlp(self.norm2(x))
            return x

    class _MAEPatchEmbed(nn.Module):
        def __init__(self, patch_size, in_chans, embed_dim):
            super().__init__()
            self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

        def forward(self, x):
            return self.proj(x).flatten(2).transpose(1, 2)

    class _MAEViTB16(nn.Module):
        """Self-contained PyTorch Meta MAE ViT-Base/16 matching official checkpoint keys."""

        def __init__(
            self,
            img_size=224,
            patch_size=16,
            in_chans=3,
            embed_dim=768,
            depth=12,
            num_heads=12,
            mlp_ratio=4.0,
        ):
            super().__init__()
            self.patch_size = patch_size
            self.embed_dim = embed_dim
            num_patches = (img_size // patch_size) ** 2
            self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
            self.pos_embed = nn.Parameter(torch.zeros(1, 1 + num_patches, embed_dim))
            self.patch_embed = _MAEPatchEmbed(patch_size, in_chans, embed_dim)
            self.blocks = nn.ModuleList(
                [_MAEBlock(embed_dim, num_heads, mlp_ratio) for _ in range(depth)]
            )
            self.fc_norm = _MAELayerNorm(embed_dim, eps=1e-6)

        def load_state_dict(self, state_dict, strict=True, assign=False):
            if isinstance(state_dict, Mapping):
                if (
                    'model' in state_dict
                    and isinstance(state_dict['model'], Mapping)
                    and 'patch_embed.proj.weight' not in state_dict
                ):
                    state_dict = state_dict['model']
                cleaned = dict(state_dict)
                # Drop only the unused 1000-class ImageNet classification head so every
                # backbone weight remains strictly validated under strict=True.
                cleaned.pop('head.weight', None)
                cleaned.pop('head.bias', None)
                # Pretrain-only MAE checkpoints store final LayerNorm under norm.*.
                if (
                    'fc_norm.weight' not in cleaned
                    and 'fc_norm.bias' not in cleaned
                    and 'norm.weight' in cleaned
                    and 'norm.bias' in cleaned
                ):
                    cleaned['fc_norm.weight'] = cleaned.pop('norm.weight')
                    cleaned['fc_norm.bias'] = cleaned.pop('norm.bias')
                state_dict = cleaned
            return super().load_state_dict(state_dict, strict=strict, assign=assign)

        def interpolate_pos_encoding(self, grid_h, grid_w, dtype):
            n_pos = self.pos_embed.shape[1] - 1
            base_grid = math.isqrt(n_pos)
            if n_pos != base_grid * base_grid:
                raise ValueError('MAE pos_embed patch grid must be square')
            if grid_h == base_grid and grid_w == base_grid:
                return self.pos_embed.to(dtype)
            pos_embed = self.pos_embed.float()
            cls_pos = pos_embed[:, :1]
            patch_pos = pos_embed[:, 1:].reshape(1, base_grid, base_grid, self.embed_dim).permute(0, 3, 1, 2)
            patch_pos = F.interpolate(
                patch_pos,
                size=(grid_h, grid_w),
                mode='bicubic',
                align_corners=False,
            )
            patch_pos = patch_pos.permute(0, 2, 3, 1).reshape(1, grid_h * grid_w, self.embed_dim)
            return torch.cat((cls_pos, patch_pos), dim=1).to(dtype)

        def _prepare_tokens(self, x):
            grid_h, grid_w = _mae_vitb16_grid(x)
            tokens = self.patch_embed(x)
            cls_token = self.cls_token.expand(x.shape[0], -1, -1).to(tokens.dtype)
            tokens = torch.cat((cls_token, tokens), dim=1)
            tokens = tokens + self.interpolate_pos_encoding(grid_h, grid_w, tokens.dtype)
            return tokens, grid_h, grid_w

        def get_intermediate_layers(self, x, n=(2, 5, 8, 11), reshape=False, norm=True):
            tokens, grid_h, grid_w = self._prepare_tokens(x)
            indices = tuple(n)
            target_set = set(indices)
            captured = {}
            with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                for index, block in enumerate(self.blocks):
                    tokens = block(tokens)
                    if index in target_set:
                        patch_tokens = tokens[:, 1:, :]
                        if norm:
                            patch_tokens = _unit_layer_norm(patch_tokens, self.embed_dim, eps=1e-6)
                        if reshape:
                            patch_tokens = (
                                patch_tokens.reshape(x.shape[0], grid_h, grid_w, self.embed_dim)
                                .permute(0, 3, 1, 2)
                                .contiguous()
                            )
                        captured[index] = patch_tokens
            return tuple(captured[index] for index in indices)

        def forward_patch_tokens(self, x):
            return self.get_intermediate_layers(x, n=(len(self.blocks) - 1,), reshape=False, norm=True)[0]

        def forward(self, x):
            tokens, _, _ = self._prepare_tokens(x)
            with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                for block in self.blocks:
                    tokens = block(tokens)
            return self.fc_norm(tokens[:, 1:, :].mean(dim=1))

    return _MAEViTB16


def _mae_vitb16():
    return _mae_vitb16_class()()


def _mae_vitb16_patch_tokens(model, x):
    """Native MAE ViT-B/16 final normalized patch token readout."""
    import torch
    height, width = _mae_vitb16_grid(x)
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        tokens = model.forward_patch_tokens(x)
    if tokens.shape != (len(x), height * width, 768):
        raise ValueError(f'MAE ViT-B/16 must return {height * width} patch tokens of width 768')
    return tokens


def _mae_vitb16_multidepth(model, x):
    """Expose four unit-normalized MAE ViT-B/16 depths as one native readout tensor."""
    import torch
    height, width = _mae_vitb16_grid(x)
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        maps = model.get_intermediate_layers(x, n=(2, 5, 8, 11), reshape=True, norm=True)
    if len(maps) != 4 or any(feature.shape != (len(x), 768, height, width) for feature in maps):
        raise ValueError('MAE ViT-B/16 must return four [batch,768,height/16,width/16] intermediate maps')
    return torch.cat(maps, dim=1)


def _dinov3_shape_fn(input_shape, output="features", layer="", readout="", layers=()):
    """Symbolic shape calculation for DINOv3 ViT-S/16 without meta-device weight tracing."""
    b = input_shape[0]
    h = input_shape[2] if len(input_shape) > 2 else 128
    w = input_shape[3] if len(input_shape) > 3 else 128
    grid_h = h // 16
    grid_w = w // 16
    if readout == "patch_tokens":
        return (b, grid_h * grid_w, 384)
    if readout == "multidepth":
        return (b, 1536, grid_h, grid_w)
    return (b, 384)


def register_providers(registry, providers=None):
    """Register host-approved builders on this registry, without global state."""
    from .network_config import validate_pretrained_providers
    options = {} if providers is None else providers
    validate_pretrained_providers(options)
    if 'torchvision_resnet18' not in registry.pretrained_providers:
        registry.pretrained_provider('torchvision_resnet18', _torchvision_resnet18,
                                     shape_fn=_resnet18_shape_fn)
    if 'mae_vitb16' not in registry.pretrained_providers:
        registry.pretrained_provider('mae_vitb16', _mae_vitb16,
                                     readouts={'patch_tokens': _mae_vitb16_patch_tokens,
                                               'multidepth': _mae_vitb16_multidepth},
                                     shape_fn=_mae_vitb16_shape_fn)
    for name, config in options.items():
        registry.pretrained_provider(name, _dinov3_builder(config['source_path'], config['source_commit']),
                                     readouts={'patch_tokens': _dinov3_patch_tokens,
                                               'multidepth': _dinov3_multidepth},
                                     shape_fn=_dinov3_shape_fn)
    return registry


# Verified checkouts, as (source, commit) -> checkout stamp at verification.
_VERIFIED = {}
# Each checkout's own ``dinov3`` modules, kept off ``sys.modules`` between uses.
_PACKAGES = {}
_PACKAGE_LOCK = threading.RLock()


def _git_dir(source):
    git = source / '.git'
    if git.is_file():
        # Linked worktrees and submodules name their Git directory in this file.
        text = git.read_text().strip()
        if text.startswith('gitdir:'):
            git = (source / text[len('gitdir:'):].strip()).resolve()
    return git


def _checkout_stamp(source):
    """Identity of the files that change when HEAD, its branch or the index move.

    Checkouts, commits, resets and staging each rewrite at least one of them
    (Git replaces them by renaming a lock file), so an unchanged stamp means
    the last ``git`` verification still holds.
    """
    git = _git_dir(source)
    paths = [git / 'HEAD', git / 'index', git / 'packed-refs']
    try:
        head = (git / 'HEAD').read_text().strip()
    except OSError:
        head = ''
    if head.startswith('ref:'):
        ref = head[len('ref:'):].strip()
        paths.append(git / ref)
        try:
            paths.append((git / (git / 'commondir').read_text().strip()).resolve() / ref)
        except OSError:
            pass
    stamp = []
    for path in paths:
        try:
            status = path.stat()
            stamp.append((status.st_ino, status.st_mtime_ns, status.st_size))
        except OSError:
            stamp.append(None)
    # Include working-tree file stats so unstaged edits or untracked files invalidate the stamp.
    for dirpath, dirnames, filenames in os.walk(source):
        dirnames[:] = sorted(d for d in dirnames if d not in ('.git', '__pycache__'))
        for name in sorted(filenames):
            if name.endswith(('.pyc', '.pyo')):
                continue
            fpath = Path(dirpath) / name
            rel = fpath.relative_to(source).as_posix()
            try:
                status = fpath.lstat()
                stamp.append((rel, status.st_ino, status.st_mtime_ns, status.st_size))
            except OSError:
                stamp.append((rel, None))
    return tuple(stamp)


def _verify_checkout(source, source_commit):
    """Require a clean checkout at ``source_commit``, reusing a still-valid answer."""
    import subprocess
    key = (source, source_commit)
    if key in _VERIFIED and _VERIFIED[key] == _checkout_stamp(source):
        return
    _VERIFIED.pop(key, None)
    try:
        actual = subprocess.check_output(['git', '-C', str(source), 'rev-parse', 'HEAD'], text=True).strip()
        dirty = subprocess.check_output(['git', '-C', str(source), 'status', '--porcelain', '--untracked-files=all'], text=True).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ValueError(f'Cannot verify local DINOv3 Git checkout: {source}') from exc
    if actual != source_commit or dirty:
        raise ValueError(f'DINOv3 source must be clean at {source_commit}; got {actual}, dirty={bool(dirty)}')
    # Modules imported from an earlier state of this checkout are stale.
    _PACKAGES.pop(source, None)
    _VERIFIED[key] = _checkout_stamp(source)


def _is_dinov3(name):
    return name == 'dinov3' or name.startswith('dinov3.')


@contextmanager
def _dinov3_package(source):
    """Resolve ``dinov3`` imports to one checkout, then restore ``sys.modules``.

    Upstream modules import siblings lazily, so construction runs in this scope
    too. Another checkout or an installed ``dinov3`` is set aside and put back
    afterwards; this checkout's modules are kept for its next use.
    """
    with _PACKAGE_LOCK:
        outer = {name: sys.modules.pop(name) for name in [name for name in sys.modules if _is_dinov3(name)]}
        sys.modules.update(_PACKAGES.get(source, {}))
        sys.path.insert(0, str(source))
        try:
            yield
        finally:
            sys.path.remove(str(source))
            _PACKAGES[source] = {name: sys.modules.pop(name) for name in [name for name in sys.modules if _is_dinov3(name)]}
            sys.modules.update(outer)


def _dinov3_builder(source_path, source_commit):
    """Verify the trusted local source before exposing its upstream constructor."""
    source = Path(source_path).expanduser().resolve()
    if len(source_commit) != 40 or any(c not in '0123456789abcdef' for c in source_commit):
        raise ValueError('DINOv3 source_commit must be a full lowercase Git SHA')
    if not (source / 'dinov3' / 'hub' / 'backbones.py').is_file():
        raise FileNotFoundError(f'DINOv3 source checkout missing: {source}')
    _verify_checkout(source, source_commit)
    with _dinov3_package(source):
        package = importlib.import_module('dinov3')
        if Path(package.__file__).resolve().parent != source / 'dinov3':
            raise ValueError('A different DINOv3 package is imported; use the configured pinned checkout')
        backbones = importlib.import_module('dinov3.hub.backbones')

    def build(*args, **kwargs):
        with _dinov3_package(source):
            return backbones.dinov3_vits16(*args, pretrained=False, **kwargs)
    return build


def _dinov3_patch_tokens(model, x):
    """Native provider readout; all preprocessing and reshaping lives in HNDL."""
    import torch
    height, width = _dinov3_grid(x)
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        tokens = model.forward_features(x)['x_norm_patchtokens']
    if tokens.shape != (len(x), height * width, 384):
        raise ValueError(f'DINOv3 ViT-S/16 must return {height * width} patch tokens of width 384')
    return tokens


def _dinov3_multidepth(model, x):
    """Expose four depths from one backbone call as one native readout tensor."""
    import torch
    height, width = _dinov3_grid(x)
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        maps = model.get_intermediate_layers(x, n=(2, 5, 8, 11), reshape=True, norm=True)
    if len(maps) != 4 or any(feature.shape != (len(x), 384, height, width) for feature in maps):
        raise ValueError('DINOv3 ViT-S/16 must return four [batch,384,height/16,width/16] intermediate maps')
    return torch.cat(maps, dim=1)


def _dinov3_grid(x):
    if x.ndim != 4 or x.shape[1] != 3 or any(size < 16 or size % 16 for size in x.shape[-2:]):
        raise ValueError('DINOv3 expects RGB images with positive dimensions divisible by 16')
    return x.shape[-2] // 16, x.shape[-1] // 16


def dinov3_registry(source_path, source_commit):
    """Bind a verified external implementation to HNDL's native local provider."""
    from hndl import Registry
    registry = register_providers(Registry.builtins())
    registry.pretrained_provider('dinov3_vits16', _dinov3_builder(source_path, source_commit),
                                 readouts={'patch_tokens': _dinov3_patch_tokens,
                                           'multidepth': _dinov3_multidepth},
                                 shape_fn=_dinov3_shape_fn)
    return registry
