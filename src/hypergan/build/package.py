"""Atomic writers, SHA-256 sidecars, and ``hypergan-artifact/1`` directory packaging."""
from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime, timezone
import hashlib
import json
import mimetypes
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any
import uuid

from ..run_state import sync_directory
from .spec import ARTIFACT_FORMAT, ARTIFACT_SCHEMA_VERSION, VerificationReport

_CONTENT_TYPES: dict[str, str] = {
    ".json": "application/json",
    ".md": "text/markdown",
    ".txt": "text/plain",
    ".sha256": "text/plain",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".svg": "image/svg+xml",
    ".html": "text/html",
    ".css": "text/css",
    ".js": "text/javascript",
    ".mjs": "text/javascript",
    ".wasm": "application/wasm",
    ".wgsl": "text/plain",
    ".glsl": "text/plain",
    ".compute": "text/plain",
    ".cs": "text/plain",
    ".gd": "text/plain",
    ".h": "text/plain",
    ".cpp": "text/plain",
    ".cfg": "text/plain",
    ".snippet": "text/plain",
    ".woff2": "font/woff2",
    ".onnx": "application/octet-stream",
    ".onnx_data": "application/octet-stream",
    ".bin": "application/octet-stream",
    ".safetensors": "application/octet-stream",
    ".pt": "application/octet-stream",
    ".pt2": "application/octet-stream",
}


def sha256_file(path: Path | str) -> str:
    """Compute lowercase SHA-256 hex digest of a file using streaming reads."""
    p = Path(path)
    with p.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def guess_content_type(path: Path | str) -> str:
    """Return a clean MIME content type for manifest file entries."""
    p = Path(path)
    if p.name == "SHA256SUMS" or p.name == "_headers":
        return "text/plain"
    ext = p.suffix.lower()
    if ext in _CONTENT_TYPES:
        return _CONTENT_TYPES[ext]
    guessed, _ = mimetypes.guess_type(p.name)
    return guessed or "application/octet-stream"


def sidecar_sha256_path(artifact_path: Path | str) -> Path:
    """Return canonical SHA-256 sidecar path for a single-file artifact.

    Preserves the established `.pt` convention (`model.pt` -> `model.sha256`,
    `gen.pt` -> `gen.sha256`) while appending `.sha256` to all other formats
    (`gen.safetensors.sha256`, `gen.pt2.sha256`, `gen.onnx.sha256`,
    `gen.onnx_data.sha256`) so same-stem outputs never collide.
    """
    p = Path(artifact_path)
    if p.suffix.lower() == ".pt":
        return p.with_name("model.sha256") if p.name == "model.pt" else p.with_suffix(".sha256")
    return p.with_name(p.name + ".sha256")


def atomic_write_bytes(path: Path | str, data: bytes) -> Path:
    """Atomically write bytes via temporary file + fsync + replace + directory sync."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".tmp", dir=dest.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(tmp_path, 0o644)
        tmp_path.replace(dest)
        sync_directory(dest.parent)
    finally:
        tmp_path.unlink(missing_ok=True)
    return dest


def atomic_write_text(path: Path | str, text: str) -> Path:
    """Atomically write UTF-8 text via temporary file + fsync + replace."""
    return atomic_write_bytes(path, text.encode("utf-8"))


def atomic_write_json(path: Path | str, payload: Any) -> Path:
    """Atomically serialize JSON with strict NaN/Inf rejection."""
    encoded = json.dumps(payload, indent=2, sort_keys=False, allow_nan=False) + "\n"
    return atomic_write_text(path, encoded)


def write_sha256_sidecar(artifact_path: Path | str, digest: str | None = None) -> tuple[Path, str]:
    """Atomically write the canonical SHA-256 sidecar file for ``artifact_path``."""
    target = Path(artifact_path)
    hex_digest = digest.strip().lower() if digest else sha256_file(target)
    sidecar = sidecar_sha256_path(target)
    atomic_write_text(sidecar, hex_digest + "\n")
    return sidecar, hex_digest


def inventory_directory(root: Path, *, exclude: set[str] | None = None) -> dict[str, dict[str, Any]]:
    """Return sorted ``{rel_posix: {sha256, bytes, content_type}}`` inventory for ``root``."""
    excluded = exclude or set()
    entries: dict[str, dict[str, Any]] = {}
    for item in sorted(root.rglob("*")):
        if not item.is_file():
            continue
        rel = item.relative_to(root).as_posix()
        if rel in excluded:
            continue
        entries[rel] = {
            "sha256": sha256_file(item),
            "bytes": int(item.stat().st_size),
            "content_type": guess_content_type(item),
        }
    return entries


def write_sha256sums(root: Path, files: Mapping[str, Mapping[str, Any]] | None = None) -> Path:
    """Write ``SHA256SUMS`` compatible with ``sha256sum -c`` covering all files in ``root``."""
    inv = dict(files) if files is not None else inventory_directory(root, exclude={"SHA256SUMS"})
    lines = [f"{inv[rel]['sha256']}  {rel}" for rel in sorted(inv) if rel != "SHA256SUMS"]
    sums_path = root / "SHA256SUMS"
    atomic_write_text(sums_path, "\n".join(lines) + ("\n" if lines else ""))
    return sums_path


def render_model_card(
    *,
    name: str,
    step: int,
    run_id: str,
    precision: str,
    opset: int,
    batch: str,
    targets: tuple[str, ...],
    schema: Mapping[str, Any],
    prior_info: Mapping[str, Any],
    conditioner_info: Mapping[str, Any],
    verification: VerificationReport | None,
    model_summary: Mapping[str, Any],
) -> str:
    """Generate a concise, self-contained ``README.md`` model card for the built artifact."""
    inputs = schema.get("inputs", [])
    outputs = schema.get("outputs", [])
    input_rows = "\n".join(
        f"| `{inp['name']}` | `{inp['shape']}` | `{inp['dtype']}` | {inp.get('role', 'tensor')} |"
        for inp in inputs
    ) or "| *(none)* | — | — | — |"
    output_rows = "\n".join(
        f"| `{out['name']}` | `{out['shape']}` | `{out['dtype']}` | `{out.get('layout', 'nchw')}` / `{out.get('adapter', 'none')}` |"
        for out in outputs
    ) or "| *(none)* | — | — | — |"

    ver_lines: list[str] = []
    if verification is not None and verification.mode != "none":
        status = "PASS" if verification.passed else "FAIL"
        ver_lines.append(f"- **Verification (`{verification.mode}`)**: {status}")
        if verification.max_abs_err is not None:
            ver_lines.append(f"- **Max abs error vs FP32 eager**: `{verification.max_abs_err:.3e}`")
        if verification.psnr_db is not None:
            ver_lines.append(f"- **PSNR**: `{verification.psnr_db:.2f} dB`")
        if verification.ssim is not None:
            ver_lines.append(f"- **SSIM**: `{verification.ssim:.5f}`")
        if verification.latency_ms_p50 is not None:
            ver_lines.append(
                f"- **ORT CPU latency**: p50 `{verification.latency_ms_p50:.2f} ms`, "
                f"p95 `{(verification.latency_ms_p95 or verification.latency_ms_p50):.2f} ms`"
            )
        for inv_name, inv_val in (verification.domain_invariants or {}).items():
            ver_lines.append(f"- **Invariant `{inv_name}`**: `{json.dumps(inv_val)}`")
    else:
        ver_lines.append("- **Verification**: skipped (`--verify none`)")

    params = model_summary.get("params")
    flops = model_summary.get("flops")
    meta_bits = [
        f"- **Format**: `{ARTIFACT_FORMAT}`",
        f"- **Model**: `{name}`",
        f"- **Step**: `{step}`" + (f" (run `{run_id}`)" if run_id else ""),
        f"- **Targets**: `{', '.join(targets)}`",
        f"- **Precision**: `{precision}` | **ONNX Opset**: `{opset}` | **Batch**: `{batch}`",
    ]
    if params is not None:
        meta_bits.append(f"- **Generator parameters**: `{params:,}`")
    if flops is not None:
        meta_bits.append(f"- **Generator forward FLOPs (B=1)**: `{flops:,}`")

    prior_kind = prior_info.get("kind", "gaussian")
    prior_mode = prior_info.get("mode", "none")
    cond_kind = conditioner_info.get("kind", "none")

    kit_lines: list[str] = []
    for kit_name, kit_desc in (
        ("web", "Offline WebGPU/WASM static app & `hypergan-web.mjs` SDK (`targets/web/`)"),
        ("unity", "Unity Inference Engine (`>= 2.6.0`) C# & HLSL compute kit (`targets/unity/`)"),
        ("unreal", "Unreal Engine 5.5–5.8 NNE (`NNERuntimeORT` / `NNERuntimeTRT`) C++ kit (`targets/unreal/`)"),
        ("godot", "Godot 4 GDScript/RenderingDevice + C# ONNX Runtime plugin kit (`targets/godot/`)"),
    ):
        if kit_name in targets:
            kit_lines.append(f"- **`{kit_name}`**: {kit_desc}")
    kits_section = (
        "\n\n## Emitted Target Kits\n\n" + "\n".join(kit_lines)
        if kit_lines
        else ""
    )

    return (
        f"# {name}\n\n"
        f"Portable edge-compute artifact built with `hypergan build` (`{ARTIFACT_FORMAT}`).\n\n"
        "## Summary\n\n"
        + "\n".join(meta_bits)
        + "\n\n## Inputs & Outputs\n\n"
        "### Inputs\n\n"
        "| Name | Shape | Dtype | Role |\n"
        "| :--- | :--- | :--- | :--- |\n"
        f"{input_rows}\n\n"
        "### Outputs\n\n"
        "| Name | Shape | Dtype | Layout / Adapter |\n"
        "| :--- | :--- | :--- | :--- |\n"
        f"{output_rows}\n\n"
        "## Prior & Conditioner\n\n"
        f"- **Prior**: kind=`{prior_kind}`, mode=`{prior_mode}`, z_dim=`{prior_info.get('z_dim')}`\n"
        f"- **Conditioner**: kind=`{cond_kind}` (see `conditioner/spec.json`)"
        f"{kits_section}\n\n"
        "## Verification\n\n"
        + "\n".join(ver_lines)
        + "\n\n## Integrity Check\n\n"
        "```sh\nsha256sum -c SHA256SUMS\n```\n"
    )


def create_staging_dir(output_dir: Path) -> Path:
    """Create a unique sibling staging directory on the same filesystem as ``output_dir``."""
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = output_dir.parent / f".{output_dir.name}.staging-{uuid.uuid4().hex[:12]}"
    staging.mkdir(parents=True, exist_ok=False)
    return staging


def finalize_artifact_directory(
    staging_dir: Path,
    *,
    name: str,
    step: int,
    run_id: str,
    checkpoint_label: str,
    targets: tuple[str, ...],
    precision: str,
    keep_sensitive_fp32: bool,
    opset: int,
    batch: str,
    pruned_config: Mapping[str, Any],
    schema: Mapping[str, Any],
    prior_info: Mapping[str, Any],
    conditioner_info: Mapping[str, Any],
    verification: VerificationReport | None,
    model_summary: Mapping[str, Any],
    versions: Mapping[str, str | None],
) -> tuple[Path, Path, dict[str, dict[str, Any]], VerificationReport | None]:
    """Write ``schema.json``, ``README.md``, ``manifest.json``, and ``SHA256SUMS`` into ``staging_dir``."""
    atomic_write_json(staging_dir / "schema.json", dict(schema))

    readme_text = render_model_card(
        name=name,
        step=step,
        run_id=run_id,
        precision=precision,
        opset=opset,
        batch=batch,
        targets=targets,
        schema=schema,
        prior_info=prior_info,
        conditioner_info=conditioner_info,
        verification=verification,
        model_summary=model_summary,
    )
    atomic_write_text(staging_dir / "README.md", readme_text)

    # Converge verification.total_size_bytes to the finalized payload size and persist
    # verification/report.json before snapshotting payload_files so report.json, manifest.json,
    # and BuildResult.verification agree identically.
    final_verification = verification
    if final_verification is not None:
        report_file = staging_dir / "verification" / "report.json"
        for _ in range(3):
            payload_files = inventory_directory(staging_dir, exclude={"manifest.json", "SHA256SUMS"})
            payload_bytes = sum(int(entry["bytes"]) for entry in payload_files.values())
            if final_verification.total_size_bytes == payload_bytes and report_file.is_file():
                break
            final_verification = VerificationReport(
                **{**dict(final_verification), "total_size_bytes": payload_bytes}
            )
            if report_file.parent.is_dir():
                atomic_write_json(report_file, final_verification.to_dict())

    # Inventory all payload files before writing manifest.json so manifest.json records exact digests.
    payload_files = inventory_directory(staging_dir, exclude={"manifest.json", "SHA256SUMS"})

    manifest = {
        "format": ARTIFACT_FORMAT,
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "name": name,
        "run_id": run_id,
        "step": int(step),
        "checkpoint": checkpoint_label,
        "targets": list(targets),
        "precision": precision,
        "keep_sensitive_fp32": bool(keep_sensitive_fp32),
        "opset": int(opset),
        "batch": batch,
        "versions": {k: v for k, v in versions.items() if v is not None},
        "model_summary": dict(model_summary),
        "prior": dict(prior_info),
        "conditioner": dict(conditioner_info),
        "verification": final_verification.to_dict() if final_verification is not None else None,
        "config": dict(pruned_config),
        "files": payload_files,
    }
    manifest_path = atomic_write_json(staging_dir / "manifest.json", manifest)

    # Full inventory including manifest.json for SHA256SUMS.
    all_files = inventory_directory(staging_dir, exclude={"SHA256SUMS"})
    sums_path = write_sha256sums(staging_dir, all_files)
    return manifest_path, sums_path, all_files, final_verification


def commit_staging_dir(staging_dir: Path, output_dir: Path, *, force: bool = False) -> Path:
    """Atomically promote ``staging_dir`` into ``output_dir`` with backup rollback on failure."""
    output_dir = Path(output_dir)
    backup: Path | None = None
    try:
        if output_dir.exists():
            if not force and any(output_dir.iterdir()):
                raise FileExistsError(
                    f"Build output directory already exists and is non-empty: {output_dir} (pass --force to overwrite)"
                )
            backup = output_dir.parent / f".{output_dir.name}.old-{uuid.uuid4().hex[:12]}"
            output_dir.replace(backup)
        staging_dir.replace(output_dir)
        sync_directory(output_dir.parent)
    except Exception:
        if backup is not None and backup.exists() and not output_dir.exists():
            try:
                backup.replace(output_dir)
            except OSError:
                pass
        raise
    finally:
        if backup is not None and backup.exists():
            shutil.rmtree(backup, ignore_errors=True)
    return output_dir


__all__ = [
    "atomic_write_bytes",
    "atomic_write_json",
    "atomic_write_text",
    "commit_staging_dir",
    "create_staging_dir",
    "finalize_artifact_directory",
    "guess_content_type",
    "inventory_directory",
    "render_model_card",
    "sha256_file",
    "sidecar_sha256_path",
    "write_sha256_sidecar",
    "write_sha256sums",
]
