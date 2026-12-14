"""Build-time ORT smoke, PSNR/SSIM parity, domain-invariant, and budget verification gates."""
from __future__ import annotations

from collections.abc import Callable, Mapping
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from ..colorspace import luma
from .package import atomic_write_bytes, atomic_write_json
from .precision import ActivationProbeReport
from .spec import (
    DEFAULT_FP16_MIN_PSNR,
    DEFAULT_FP16_MIN_SSIM,
    DEFAULT_FP32_MAX_ABS_ERR,
    DEFAULT_MAX_LUMA_ERR,
    VERIFY_MODES,
    VerificationReport,
)


def _compute_psnr(ref: np.ndarray, got: np.ndarray, data_range: float) -> float:
    diff = ref.astype(np.float64) - got.astype(np.float64)
    mse = float(np.mean(diff * diff))
    if mse <= 0.0:
        return 120.0
    psnr = 10.0 * math.log10((data_range * data_range) / mse)
    return float(min(psnr, 120.0))


def _gaussian_kernel_2d(window_size: int = 11, sigma: float = 1.5) -> torch.Tensor:
    coords = torch.arange(window_size, dtype=torch.float32) - (window_size - 1) / 2.0
    g = torch.exp(-(coords * coords) / (2.0 * sigma * sigma))
    g = g / g.sum()
    return torch.outer(g, g)


def _compute_ssim(ref: np.ndarray, got: np.ndarray, data_range: float, *, layout: str = "nchw") -> float:
    """Compute 11x11 Gaussian-window SSIM for 4D images (or global structural similarity for non-image tensors)."""
    ref_t = torch.from_numpy(ref.astype(np.float32, copy=False))
    got_t = torch.from_numpy(got.astype(np.float32, copy=False))
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2

    if ref_t.ndim == 4:
        if layout == "nhwc":
            ref_t = ref_t.permute(0, 3, 1, 2).contiguous()
            got_t = got_t.permute(0, 3, 1, 2).contiguous()
        _, channels, height, width = ref_t.shape
        win = min(11, height, width)
        if win % 2 == 0:
            win = max(1, win - 1)
        if win >= 3:
            kernel2d = _gaussian_kernel_2d(win, sigma=1.5).expand(channels, 1, win, win).contiguous()
            pad = win // 2
            mu_x = F.conv2d(ref_t, kernel2d, padding=pad, groups=channels)
            mu_y = F.conv2d(got_t, kernel2d, padding=pad, groups=channels)
            mu_x2 = mu_x * mu_x
            mu_y2 = mu_y * mu_y
            mu_xy = mu_x * mu_y
            sigma_x2 = F.conv2d(ref_t * ref_t, kernel2d, padding=pad, groups=channels) - mu_x2
            sigma_y2 = F.conv2d(got_t * got_t, kernel2d, padding=pad, groups=channels) - mu_y2
            sigma_xy = F.conv2d(ref_t * got_t, kernel2d, padding=pad, groups=channels) - mu_xy
            sigma_x2 = sigma_x2.clamp_min(0.0)
            sigma_y2 = sigma_y2.clamp_min(0.0)
            num = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
            den = (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2)
            return float(torch.clamp(num / den.clamp_min(1e-12), -1.0, 1.0).mean().item())

    # Fallback global SSIM for 2D/1D or tiny tensors.
    x = ref_t.reshape(-1)
    y = got_t.reshape(-1)
    mu_x = x.mean()
    mu_y = y.mean()
    var_x = ((x - mu_x) ** 2).mean()
    var_y = ((y - mu_y) ** 2).mean()
    cov_xy = ((x - mu_x) * (y - mu_y)).mean()
    num = (2.0 * mu_x * mu_y + c1) * (2.0 * cov_xy + c2)
    den = (mu_x * mu_x + mu_y * mu_y + c1) * (var_x + var_y + c2)
    return float(torch.clamp(num / den.clamp_min(1e-12), -1.0, 1.0).item())


def _save_smoke_grid(
    output_np: np.ndarray,
    grid_path: Path,
    *,
    output_adapter: str,
    layout: str,
    metadata: Mapping[str, Any],
) -> Path | None:
    """Render a deterministic PNG smoke grid when the model outputs 4D images."""
    if output_np.ndim != 4:
        return None
    arr = output_np
    if layout == "nhwc":
        arr = np.transpose(arr, (0, 3, 1, 2))
    _, channels, height, width = arr.shape
    if channels not in (1, 3, 4) or height < 4 or width < 4:
        return None

    # Convert to [-1, 1] RGB/L for image_grids.tensor_grid.
    if output_adapter == "rgba_u8":
        rgb = (arr[:, :3].astype(np.float32) / 127.5) - 1.0
    elif output_adapter in ("rgb01", "rgba01"):
        rgb = (arr[:, :3].astype(np.float32) * 2.0) - 1.0
    else:
        rgb = arr[:, :3].astype(np.float32) if channels == 4 else arr.astype(np.float32)

    try:
        from ..image_grids import tensor_grid
        encoded, _ = tensor_grid(torch.from_numpy(rgb.copy()), dict(metadata))
        atomic_write_bytes(grid_path, encoded)
        return grid_path
    except Exception:
        return None


def _select_ort_providers(device: str) -> list[str]:
    import onnxruntime as ort
    avail = ort.get_available_providers()
    if str(device).startswith("cuda") and "CUDAExecutionProvider" in avail:
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


def _make_batch_inputs(
    sample_inputs_b1: tuple[torch.Tensor, ...],
    batch_size: int,
    *,
    seed: int,
    inline_prior: Any | None = None,
    prior_sampler: Callable[[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None = None,
) -> tuple[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]]:
    """Return ``(onnx_inputs, reference_inputs)`` deterministically for ``batch_size``."""
    rng = np.random.default_rng(seed)
    cond_list: list[torch.Tensor] = []
    for t in sample_inputs_b1[1:]:
        shape = (batch_size, *t.shape[1:])
        if t.is_floating_point():
            # Keep conditioning in realistic [-1, 1] range (e.g. gray luma, normalized embeddings).
            if t.ndim == 2 and t.shape[1] == 768:
                vals = rng.standard_normal(size=shape).astype(np.float32)
                norms = np.linalg.norm(vals, axis=-1, keepdims=True)
                vals = vals / np.maximum(norms, 1e-8)
            else:
                vals = rng.uniform(-0.9, 0.9, size=shape).astype(np.float32)
            cond_list.append(torch.from_numpy(vals).to(dtype=t.dtype))
        else:
            cond_list.append(torch.zeros(shape, dtype=t.dtype))

    if inline_prior is not None and prior_sampler is not None:
        idx_t, eps_t, z_ref = prior_sampler(batch_size, seed)
        onnx_inputs = (idx_t, eps_t, *cond_list)
        ref_inputs = (z_ref, *cond_list)
        return onnx_inputs, ref_inputs

    z_shape = (batch_size, *sample_inputs_b1[0].shape[1:])
    z_np = rng.standard_normal(size=z_shape).astype(np.float32)
    z_t = torch.from_numpy(z_np).to(dtype=sample_inputs_b1[0].dtype)
    all_inputs = (z_t, *cond_list)
    return all_inputs, all_inputs


def verify_onnx_build(
    *,
    onnx_path: Path,
    input_names: tuple[str, ...],
    output_name: str,
    reference_fn: Callable[[tuple[torch.Tensor, ...]], torch.Tensor],
    sample_inputs_b1: tuple[torch.Tensor, ...],
    mode: str = "full",
    precision: str = "fp32",
    batch_mode: str = "dynamic",
    output_adapter: str = "none",
    layout: str = "nchw",
    is_tanh_bounded: bool = False,
    colorization_gray_index: int | None = None,
    colorization_rgb_preproc_index: int | None = None,
    activation_probe: ActivationProbeReport | None = None,
    budgets: Mapping[str, float | None] | None = None,
    total_size_bytes: int = 0,
    verification_dir: Path | None = None,
    device: str = "cpu",
    inline_prior: Any | None = None,
    prior_sampler: Callable[[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None = None,
    extra_warnings: list[str] | None = None,
) -> VerificationReport:
    """Verify an exported ONNX artifact via ONNX Runtime against the FP32 PyTorch eager reference."""
    if mode not in VERIFY_MODES:
        raise ValueError(f"verify must be one of {', '.join(VERIFY_MODES)}, got {mode!r}")

    warnings = list(extra_warnings or [])
    if mode == "none":
        report = VerificationReport(
            mode="none",
            passed=True,
            smoke_ok=True,
            max_activation_abs=activation_probe.global_max_abs if activation_probe else None,
            fp16_overflow_detected=False,
            total_size_bytes=total_size_bytes,
            budgets_passed=True,
            warnings=warnings,
        )
        if verification_dir is not None:
            verification_dir.mkdir(parents=True, exist_ok=True)
            atomic_write_json(verification_dir / "report.json", report.to_dict())
        return report

    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise ImportError(
            "Build verification requires onnxruntime: pip install 'hypergan[build]' (or pass --verify none)"
        ) from exc

    providers = _select_ort_providers(device)
    sess = ort.InferenceSession(str(onnx_path), providers=providers)
    sess_in_names = [inp.name for inp in sess.get_inputs()]
    if list(input_names) != sess_in_names:
        raise RuntimeError(f"ONNX input names {sess_in_names} do not match expected {list(input_names)}")

    batch_sizes = (1, 4) if (mode == "full" and batch_mode == "dynamic") else (1,)
    data_range = 255.0 if output_adapter == "rgba_u8" else (1.0 if output_adapter in ("rgb01", "rgba01") else 2.0)

    smoke_ok = True
    fp16_overflow_detected = False
    max_abs_err = 0.0
    mean_abs_errs: list[float] = []
    psnr_vals: list[float] = []
    ssim_vals: list[float] = []
    domain_invariants: dict[str, Any] = {}
    max_luma_err_observed: float | None = None
    range_min = float("inf")
    range_max = float("-inf")
    smoke_grid_path: Path | None = None
    failures: list[str] = []

    if activation_probe is not None and activation_probe.fp16_overflow_risk:
        warnings.append(
            f"FP32 eager calibration detected peak activation |x|={activation_probe.global_max_abs:.1f} (> 16384)"
        )

    b1_feed: dict[str, np.ndarray] | None = None

    for b_idx, bs in enumerate(batch_sizes):
        onnx_in, ref_in = _make_batch_inputs(
            sample_inputs_b1,
            bs,
            seed=42 + b_idx * 1000,
            inline_prior=inline_prior,
            prior_sampler=prior_sampler,
        )
        feed = {name: t.detach().cpu().numpy() for name, t in zip(input_names, onnx_in)}
        if bs == 1:
            b1_feed = feed

        ort_outs = sess.run([output_name], feed)
        if len(ort_outs) != 1:
            smoke_ok = False
            failures.append(f"ORT returned {len(ort_outs)} outputs, expected 1")
            continue
        got_np = np.asarray(ort_outs[0])

        ref_t = reference_fn(ref_in).detach().cpu()
        ref_np = ref_t.numpy()

        if got_np.shape != ref_np.shape:
            smoke_ok = False
            failures.append(f"Batch B={bs} shape mismatch: ORT {list(got_np.shape)} vs eager {list(ref_np.shape)}")
            continue
        if got_np.dtype != ref_np.dtype:
            smoke_ok = False
            failures.append(f"Batch B={bs} dtype mismatch: ORT {got_np.dtype} vs eager {ref_np.dtype}")
            continue
        if np.issubdtype(got_np.dtype, np.floating) and not np.isfinite(got_np).all():
            smoke_ok = False
            if precision == "fp16":
                fp16_overflow_detected = True
            failures.append(f"Batch B={bs} produced non-finite (NaN/Inf) output values in ORT")
            continue

        if bs == 1 and verification_dir is not None and smoke_grid_path is None:
            # Render 4-tile grid when dynamic or 1-tile when static:1.
            grid_arr = got_np
            if batch_mode == "dynamic" and bs == 1:
                grid_onnx_in, _ = _make_batch_inputs(
                    sample_inputs_b1,
                    4,
                    seed=777,
                    inline_prior=inline_prior,
                    prior_sampler=prior_sampler,
                )
                grid_feed = {name: t.detach().cpu().numpy() for name, t in zip(input_names, grid_onnx_in)}
                grid_out = np.asarray(sess.run([output_name], grid_feed)[0])
                if not np.issubdtype(grid_out.dtype, np.floating) or np.isfinite(grid_out).all():
                    grid_arr = grid_out
            verification_dir.mkdir(parents=True, exist_ok=True)
            saved_grid = _save_smoke_grid(
                grid_arr,
                verification_dir / "smoke_grid.png",
                output_adapter=output_adapter,
                layout=layout,
                metadata={"schema_version": 1, "kind": "build-smoke-grid", "precision": precision},
            )
            smoke_grid_path = (
                Path(f"{verification_dir.name}/{saved_grid.name}")
                if saved_grid is not None
                else None
            )

        if mode == "full":
            diff = np.abs(ref_np.astype(np.float64) - got_np.astype(np.float64))
            b_max = float(diff.max()) if diff.size else 0.0
            b_mean = float(diff.mean()) if diff.size else 0.0
            max_abs_err = max(max_abs_err, b_max)
            mean_abs_errs.append(b_mean)
            psnr_vals.append(_compute_psnr(ref_np, got_np, data_range))
            ssim_vals.append(_compute_ssim(ref_np, got_np, data_range, layout=layout))

            if output_adapter == "none":
                range_min = min(range_min, float(got_np.min()))
                range_max = max(range_max, float(got_np.max()))

            # Colorization BT.601 luminance preservation check (on raw [-1, 1] RGB output).
            if output_adapter == "none" and (colorization_gray_index is not None or colorization_rgb_preproc_index is not None):
                rgb_t = torch.from_numpy(got_np.astype(np.float32, copy=False))
                if layout == "nhwc" and rgb_t.ndim == 4:
                    rgb_t = rgb_t.permute(0, 3, 1, 2).contiguous()
                if rgb_t.ndim == 4 and rgb_t.shape[1] == 3:
                    if colorization_gray_index is not None:
                        gray_t = ref_in[colorization_gray_index].detach().cpu().to(torch.float32)
                    else:
                        rgb_in = ref_in[colorization_rgb_preproc_index].detach().cpu().to(torch.float32)
                        gray_t = luma(rgb_in)
                    luma_err = float((luma(rgb_t) - gray_t).abs().max().item())
                    max_luma_err_observed = luma_err if max_luma_err_observed is None else max(max_luma_err_observed, luma_err)

    latency_p50: float | None = None
    latency_p95: float | None = None
    if mode == "full" and smoke_ok and b1_feed is not None:
        # Bounded latency probe: 2 warmups + 7 timed runs (fast on CPU CI).
        for _ in range(2):
            sess.run([output_name], b1_feed)
        timings_ms: list[float] = []
        for _ in range(7):
            t0 = time.perf_counter()
            sess.run([output_name], b1_feed)
            timings_ms.append((time.perf_counter() - t0) * 1000.0)
        latency_p50 = float(np.percentile(timings_ms, 50))
        latency_p95 = float(np.percentile(timings_ms, 95))

    psnr_db = min(psnr_vals) if psnr_vals else None
    ssim = min(ssim_vals) if ssim_vals else None
    mean_abs_err = (sum(mean_abs_errs) / len(mean_abs_errs)) if mean_abs_errs else None

    bmap = dict(budgets or {})
    if mode == "full" and smoke_ok:
        if precision == "fp32":
            if output_adapter == "rgba_u8":
                max_allowed = bmap.get("max_abs_err")
                limit = float(max_allowed) if max_allowed is not None else 1.0
                if max_abs_err > limit:
                    failures.append(f"FP32 uint8 parity failed: max_abs_err={max_abs_err:.3e} > {limit:.3e}")
                min_psnr = float(bmap["min_psnr"]) if bmap.get("min_psnr") is not None else 55.0
                min_ssim = float(bmap["min_ssim"]) if bmap.get("min_ssim") is not None else 0.995
                if psnr_db is not None and psnr_db < min_psnr:
                    failures.append(f"FP32 uint8 parity failed: PSNR={psnr_db:.2f} dB < {min_psnr:.2f} dB")
                if ssim is not None and ssim < min_ssim:
                    failures.append(f"FP32 uint8 parity failed: SSIM={ssim:.5f} < {min_ssim:.5f}")
            else:
                max_allowed = bmap.get("max_abs_err")
                limit = float(max_allowed) if max_allowed is not None else DEFAULT_FP32_MAX_ABS_ERR
                if max_abs_err > limit:
                    failures.append(f"FP32 parity failed: max_abs_err={max_abs_err:.3e} > {limit:.3e}")
        else:
            min_psnr = float(bmap["min_psnr"]) if bmap.get("min_psnr") is not None else DEFAULT_FP16_MIN_PSNR
            min_ssim = float(bmap["min_ssim"]) if bmap.get("min_ssim") is not None else DEFAULT_FP16_MIN_SSIM
            if psnr_db is not None and psnr_db < min_psnr:
                failures.append(f"FP16 parity failed: PSNR={psnr_db:.2f} dB < {min_psnr:.2f} dB")
            if ssim is not None and ssim < min_ssim:
                failures.append(f"FP16 parity failed: SSIM={ssim:.5f} < {min_ssim:.5f}")
            if bmap.get("max_abs_err") is not None and max_abs_err > float(bmap["max_abs_err"]):
                failures.append(f"FP16 parity failed: max_abs_err={max_abs_err:.3e} > {float(bmap['max_abs_err']):.3e}")

        if max_luma_err_observed is not None:
            luma_limit = float(bmap["max_luma_err"]) if bmap.get("max_luma_err") is not None else DEFAULT_MAX_LUMA_ERR
            luma_ok = max_luma_err_observed <= luma_limit
            domain_invariants["bt601_luminance_lock"] = {
                "max_abs_err": max_luma_err_observed,
                "limit": luma_limit,
                "passed": luma_ok,
            }
            if not luma_ok:
                failures.append(
                    f"Colorization BT.601 luminance lock failed: max_luma_err={max_luma_err_observed:.3e} > {luma_limit:.3e}"
                )

        if is_tanh_bounded and output_adapter == "none" and range_min != float("inf"):
            in_bounds = (range_min >= -1.005) and (range_max <= 1.005)
            domain_invariants["tanh_range_neg1_pos1"] = {
                "min": range_min,
                "max": range_max,
                "passed": in_bounds,
            }
            if not in_bounds:
                failures.append(f"Output range invariant failed: [{range_min:.4f}, {range_max:.4f}] outside [-1, 1]")

    budgets_passed = True
    if bmap.get("max_size_mb") is not None and total_size_bytes > 0:
        max_bytes = float(bmap["max_size_mb"]) * 1024.0 * 1024.0
        if total_size_bytes > max_bytes:
            budgets_passed = False
            failures.append(
                f"Size budget exceeded: {total_size_bytes / (1024 * 1024):.2f} MiB > {float(bmap['max_size_mb']):.2f} MiB"
            )
    if bmap.get("max_latency_ms") is not None and latency_p50 is not None:
        if latency_p50 > float(bmap["max_latency_ms"]):
            budgets_passed = False
            failures.append(
                f"Latency budget exceeded: p50={latency_p50:.2f} ms > {float(bmap['max_latency_ms']):.2f} ms"
            )

    if failures:
        warnings.extend(failures)

    passed = bool(smoke_ok and budgets_passed and not failures)
    report = VerificationReport(
        mode=mode,
        passed=passed,
        smoke_ok=smoke_ok,
        psnr_db=psnr_db,
        ssim=ssim,
        max_abs_err=max_abs_err if mode == "full" else None,
        mean_abs_err=mean_abs_err,
        max_activation_abs=(
            None
            if activation_probe is None or not math.isfinite(activation_probe.global_max_abs)
            else activation_probe.global_max_abs
        ),
        fp16_overflow_detected=fp16_overflow_detected,
        domain_invariants=domain_invariants,
        latency_ms_p50=latency_p50,
        latency_ms_p95=latency_p95,
        total_size_bytes=total_size_bytes,
        budgets_passed=budgets_passed,
        warnings=warnings,
        smoke_grid_path=smoke_grid_path,
    )

    if verification_dir is not None:
        verification_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(verification_dir / "report.json", report.to_dict())

    return report


__all__ = [
    "verify_onnx_build",
]
