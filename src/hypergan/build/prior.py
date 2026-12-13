"""ParticleGAN prior baking: FP16 sidecar binaries and deterministic inline Gather+Mul+Add wrappers."""
from __future__ import annotations

from dataclasses import dataclass, field
import keyword
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from ..artifacts import LoadedGenerator, _resolve_z_dim
from .package import atomic_write_bytes, sha256_file
from .spec import PRIOR_MODES


@dataclass
class PriorArtifact:
    """Resolved prior metadata and any emitted sidecar files."""

    kind: str  # "particles" | "mog" | "gaussian"
    code_law: str
    mode: str  # "sidecar" | "inline" | "both" | "none"
    z_dim: int
    num_particles: int
    sigma: float
    init_std: float
    standardize: bool
    skipped_reason: str | None = None
    centers_fp16: torch.Tensor | None = field(default=None, repr=False)
    centers_fp32: torch.Tensor | None = field(default=None, repr=False)
    files: dict[str, Path] = field(default_factory=dict)

    def to_metadata(self, root_dir: Path | None = None) -> dict[str, Any]:
        rel_files: dict[str, str] = {}
        for key, path in self.files.items():
            if root_dir is not None and path.is_relative_to(root_dir):
                rel_files[key] = path.relative_to(root_dir).as_posix()
            else:
                rel_files[key] = path.name
        meta: dict[str, Any] = {
            "kind": self.kind,
            "code_law": self.code_law,
            "mode": self.mode,
            "z_dim": int(self.z_dim),
            "num_particles": int(self.num_particles),
            "sigma": float(self.sigma),
            "init_std": float(self.init_std),
            "standardize": bool(self.standardize),
        }
        if self.skipped_reason:
            meta["skipped_reason"] = self.skipped_reason
        if rel_files:
            meta["files"] = rel_files
            meta["dtype"] = "float16"
            meta["endian"] = "little"
            meta["shape"] = [int(self.num_particles), int(self.z_dim)]
        return meta


def inspect_prior(lg: LoadedGenerator, bundle: dict[str, Any], *, requested_mode: str = "sidecar") -> PriorArtifact:
    """Inspect a loaded generator's prior table and resolve the effective baking mode."""
    if requested_mode not in PRIOR_MODES:
        raise ValueError(f"bake_prior must be one of {', '.join(PRIOR_MODES)}, got {requested_mode!r}")

    cfg = lg.config if isinstance(lg.config, dict) else {}
    prior_cfg = cfg.get("prior") if isinstance(cfg.get("prior"), dict) else {}
    prior_kind = str(prior_cfg.get("kind") or ("particles" if lg.particle_z is not None else "gaussian"))
    code_law = str(getattr(lg, "_code_law", "table") or "table")
    z_dim = _resolve_z_dim(lg, cfg)
    init_std = float(getattr(lg, "_init_std", 1.0))
    standardize = bool(getattr(lg, "_standardize", False))
    sigma_tensor = getattr(lg, "particle_sigma", None)
    sigma = float(sigma_tensor.detach().cpu().item()) if isinstance(sigma_tensor, torch.Tensor) else 0.0

    # Auto-skip baking when no particle table is sampled at inference time.
    if code_law == "fresh_gaussian" or prior_kind == "gaussian" or lg.particle_z is None:
        reason = (
            "code_law='fresh_gaussian' draws fresh Gaussian latents directly"
            if code_law == "fresh_gaussian"
            else "Gaussian prior has no particle table"
        )
        return PriorArtifact(
            kind="gaussian" if prior_kind == "gaussian" else prior_kind,
            code_law=code_law,
            mode="none",
            z_dim=z_dim,
            num_particles=0,
            sigma=0.0,
            init_std=init_std,
            standardize=False,
            skipped_reason=reason,
        )

    centers_raw = lg.means()
    centers_fp32 = centers_raw.detach().to(device="cpu", dtype=torch.float32).contiguous()
    centers_fp16 = centers_fp32.to(torch.float16).contiguous()
    num_particles = int(centers_fp32.shape[0])
    z_dim = int(centers_fp32.shape[1])

    return PriorArtifact(
        kind=prior_kind,
        code_law=code_law,
        mode=requested_mode,
        z_dim=z_dim,
        num_particles=num_particles,
        sigma=sigma,
        init_std=init_std,
        standardize=standardize,
        centers_fp16=centers_fp16,
        centers_fp32=centers_fp32,
    )


def emit_prior_sidecars(prior: PriorArtifact, prior_dir: Path) -> PriorArtifact:
    """Write ``prior/prior.bin`` (raw little-endian FP16) and ``prior/prior.safetensors``."""
    if prior.mode not in ("sidecar", "both") or prior.centers_fp16 is None:
        return prior

    prior_dir.mkdir(parents=True, exist_ok=True)
    bin_path = prior_dir / "prior.bin"
    raw_fp16 = prior.centers_fp16.numpy().astype("<f2", copy=False).tobytes()
    atomic_write_bytes(bin_path, raw_fp16)

    st_path = prior_dir / "prior.safetensors"
    try:
        import safetensors.torch
    except ImportError as exc:
        raise ImportError("Emitting prior.safetensors requires safetensors: pip install 'hypergan[build]'") from exc

    tensors = {
        "centers": prior.centers_fp16.detach().contiguous().cpu().clone(),
        "sigma": torch.tensor(prior.sigma, dtype=torch.float32),
    }
    meta = {
        "kind": prior.kind,
        "code_law": prior.code_law,
        "num_particles": str(prior.num_particles),
        "z_dim": str(prior.z_dim),
        "sigma": f"{prior.sigma:.9g}",
        "init_std": f"{prior.init_std:.9g}",
        "standardize": "true" if prior.standardize else "false",
        "dtype": "float16",
        "endian": "little",
        "prior_bin_sha256": sha256_file(bin_path),
    }
    tmp_st = st_path.with_name(st_path.name + ".tmp")
    try:
        safetensors.torch.save_file(tensors, str(tmp_st), metadata=meta)
        tmp_st.replace(st_path)
    finally:
        tmp_st.unlink(missing_ok=True)

    prior.files["bin"] = bin_path
    prior.files["safetensors"] = st_path
    return prior


def _safe_param_names(names: tuple[str, ...], reserved: set[str]) -> tuple[str, ...]:
    used = set(reserved)
    out: list[str] = []
    for idx, name in enumerate(names):
        if name.isidentifier() and not keyword.iskeyword(name) and name not in used:
            cand = name
        else:
            cand = f"cond_{idx}"
            while cand in used:
                cand += "_"
        used.add(cand)
        out.append(cand)
    return tuple(out)


class _InlinePriorWrapperBase(nn.Module):
    """Deterministic inline prior lookup: ``z = Gather(centers, particle_idx) + sigma * eps``.

    Uses pure ``Gather`` + ``Mul`` + ``Add`` (zero ``Random*`` ops) so ORT Web
    ``enableGraphCapture`` and cross-platform seeded RNG stay 100% deterministic.
    """

    def __init__(
        self,
        generator_module: nn.Module,
        centers: torch.Tensor,
        sigma: float,
        *,
        cond_names: tuple[str, ...] = (),
        latent_dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.generator_module = generator_module
        self.cond_names = tuple(cond_names)
        self._latent_dtype = latent_dtype
        # Store table in FP16 for compact edge artifacts and cast on Gather output to match generator input dtype.
        self.register_buffer("particle_centers", centers.detach().to(torch.float16).contiguous())
        self.register_buffer("particle_sigma", torch.tensor(float(sigma), dtype=latent_dtype))

    def _compute_latent(self, particle_idx: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
        idx = particle_idx.to(torch.int64)
        gathered = torch.embedding(self.particle_centers, idx).to(self._latent_dtype)
        return gathered + eps.to(self._latent_dtype) * self.particle_sigma


def build_inline_prior_wrapper(
    generator_module: nn.Module,
    prior: PriorArtifact,
    *,
    cond_names: tuple[str, ...] = (),
    latent_dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
) -> nn.Module:
    """Create a deterministic ``_InlinePriorWrapper(particle_idx, eps, *cond)`` with explicit arg names."""
    if prior.centers_fp16 is None:
        raise ValueError("Cannot build inline prior wrapper without a baked particle table")
    safe_cond = _safe_param_names(cond_names, {"self", "particle_idx", "eps"})
    sig_args = ", ".join(("self", "particle_idx", "eps", *safe_cond))
    call_cond = ", ".join(safe_cond)
    call_expr = f"self.generator_module(z, {call_cond})" if call_cond else "self.generator_module(z)"
    src = (
        f"def forward({sig_args}):\n"
        f"    z = self._compute_latent(particle_idx, eps)\n"
        f"    return {call_expr}\n"
    )
    ns: dict[str, Any] = {}
    exec(compile(src, "<hypergan_inline_prior>", "exec"), ns)
    cls = type("_InlinePriorWrapper", (_InlinePriorWrapperBase,), {"forward": ns["forward"]})
    wrapper = cls(
        generator_module,
        prior.centers_fp16.to(device=device),
        prior.sigma,
        cond_names=cond_names,
        latent_dtype=latent_dtype,
    ).to(device=device)
    wrapper.eval()
    return wrapper


def sample_inline_prior_inputs(
    prior: PriorArtifact,
    batch_size: int,
    *,
    seed: int = 42,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return deterministic ``(particle_idx[int32], eps[float32], z_expected[float32])`` for parity tests."""
    if prior.centers_fp16 is None:
        raise ValueError("Prior has no baked centers")
    rng = np.random.default_rng(seed)
    idx_np = rng.integers(0, prior.num_particles, size=(batch_size,), dtype=np.int32)
    eps_np = rng.standard_normal(size=(batch_size, prior.z_dim)).astype(np.float32)
    idx_t = torch.from_numpy(idx_np).to(device=device)
    eps_t = torch.from_numpy(eps_np).to(device=device)
    centers_f32 = prior.centers_fp16.to(device=device, dtype=torch.float32)
    z_t = centers_f32[idx_t.to(torch.int64)] + float(prior.sigma) * eps_t
    return idx_t, eps_t, z_t


__all__ = [
    "PriorArtifact",
    "_InlinePriorWrapperBase",
    "build_inline_prior_wrapper",
    "emit_prior_sidecars",
    "inspect_prior",
    "sample_inline_prior_inputs",
]
