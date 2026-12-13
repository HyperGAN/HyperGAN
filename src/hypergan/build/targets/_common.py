"""Shared Torch-free helpers for layered edge-compute build targets."""
from __future__ import annotations

from collections.abc import Mapping
import hashlib
import html
import json
from pathlib import Path
import re
from typing import Any

from ..package import atomic_write_bytes, atomic_write_text, sha256_file
from ..spec import BuildTargetResult
from ...build_templates import read_template_text

_TOKEN_RE = re.compile(r"\{\{([A-Z0-9_]+)\}\}")


def render_template(rel_path: str, replacements: Mapping[str, Any]) -> str:
    """Render a packaged template by substituting ``{{TOKEN}}`` placeholders."""
    raw = read_template_text(rel_path)

    def _replace(match: re.Match[str]) -> str:
        key = match.group(1)
        if key not in replacements:
            return match.group(0)
        return str(replacements[key])

    return _TOKEN_RE.sub(_replace, raw)


def escape_html(value: str) -> str:
    return html.escape(str(value), quote=True)


def escape_c_string(value: str) -> str:
    """Escape a string for safe embedding inside C / C++ / C# / GDScript double-quoted literals."""
    return (
        str(value)
        .replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\r", "\\r")
        .replace("\n", "\\n")
        .replace("\t", "\\t")
    )


def format_float_literal(value: float) -> str:
    """Format a finite float so it always contains a decimal point or exponent (valid C++/C#/GDScript)."""
    text = f"{float(value):.8g}"
    if "." not in text and "e" not in text and "E" not in text:
        text += ".0"
    return text


def sanitize_package_slug(slug: str) -> str:
    """Normalize a model slug into a valid lowercase reverse-DNS / package identifier segment."""
    cleaned = re.sub(r"[^a-z0-9-]+", "-", str(slug).lower()).strip("-")
    cleaned = re.sub(r"-{2,}", "-", cleaned)
    return cleaned or "model"


def extract_schema_summary(ctx: Mapping[str, Any]) -> dict[str, Any]:
    """Extract normalized, strongly typed metadata from ``layer_context['schema']``."""
    schema = ctx.get("schema") if isinstance(ctx.get("schema"), Mapping) else {}
    models = schema.get("models") if isinstance(schema.get("models"), Mapping) else {}
    inputs = list(schema.get("inputs") or [])
    outputs = list(schema.get("outputs") or [])
    prior = schema.get("prior") if isinstance(schema.get("prior"), Mapping) else {}
    conditioner = schema.get("conditioner") if isinstance(schema.get("conditioner"), Mapping) else {}

    primary_out = outputs[0] if outputs else {
        "name": "output",
        "shape": [1, 3, 64, 64],
        "dtype": "float32",
        "layout": "nchw",
        "adapter": "none",
        "range": [-1.0, 1.0],
    }
    out_shape = list(primary_out.get("shape") or [])
    out_layout = str(primary_out.get("layout") or "nchw")
    out_adapter = str(primary_out.get("adapter") or "none")
    out_dtype = str(primary_out.get("dtype") or "float32")
    out_name = str(primary_out.get("name") or "output")

    is_image = len(out_shape) == 4
    if is_image:
        if out_layout == "nhwc":
            out_height = int(out_shape[1]) if isinstance(out_shape[1], int) else 64
            out_width = int(out_shape[2]) if isinstance(out_shape[2], int) else 64
            out_channels = int(out_shape[3]) if isinstance(out_shape[3], int) else 3
        else:
            out_channels = int(out_shape[1]) if isinstance(out_shape[1], int) else 3
            out_height = int(out_shape[2]) if isinstance(out_shape[2], int) else 64
            out_width = int(out_shape[3]) if isinstance(out_shape[3], int) else 64
    else:
        out_channels = int(out_shape[1]) if len(out_shape) >= 2 and isinstance(out_shape[1], int) else 1
        out_height = 1
        out_width = 1

    prior_mode = str(prior.get("mode") or "none")
    prior_kind = str(prior.get("kind") or "gaussian")
    prior_code_law = str(prior.get("code_law") or "table")
    z_dim = int(prior.get("z_dim") or 0)
    if z_dim <= 0:
        for inp in inputs:
            if inp.get("role") in ("latent", "prior_noise"):
                ishape = inp.get("shape") or []
                if len(ishape) >= 2 and isinstance(ishape[1], int):
                    z_dim = int(ishape[1])
                    break
        if z_dim <= 0:
            z_dim = 16

    num_particles = int(prior.get("num_particles") or 0)
    sigma = float(prior.get("sigma") or 0.0)
    init_std = float(prior.get("init_std") or 1.0)
    prior_files = prior.get("files") if isinstance(prior.get("files"), Mapping) else {}
    prior_bin = str(prior_files.get("bin") or "")

    # Identify latent / inline prior input names and conditioning inputs.
    inline_prior = any(inp.get("role") == "prior_particle_index" for inp in inputs)
    latent_input_name = "latent"
    for inp in inputs:
        if inp.get("role") == "latent":
            latent_input_name = str(inp.get("name") or "latent")
            break
    cond_inputs = [inp for inp in inputs if inp.get("role") == "conditioning"]
    cond_kind = str(conditioner.get("kind") or "none")
    cond_input_name = str(conditioner.get("input_name") or (cond_inputs[0]["name"] if cond_inputs else ""))

    cond_shape: list[int | str] = []
    if cond_inputs:
        cond_shape = list(cond_inputs[0].get("shape") or [])
    elif isinstance(conditioner.get("shape"), list):
        cond_shape = list(conditioner["shape"])

    return {
        "name": str(ctx.get("name") or "model"),
        "slug": str(ctx.get("slug") or "model"),
        "step": int(ctx.get("step") or 0),
        "run_id": str(ctx.get("run_id") or ""),
        "precision": str(ctx.get("precision") or schema.get("precision") or "fp16"),
        "opset": int(ctx.get("opset") or schema.get("opset") or 20),
        "batch": str(ctx.get("batch") or schema.get("batch") or "static:1"),
        "primary_onnx": str(models.get("primary_onnx") or "models/generator.onnx"),
        "primary_onnx_data": str(models.get("primary_onnx_data") or ""),
        "inline_prior_onnx": str(models.get("inline_prior_onnx") or ""),
        "inputs": inputs,
        "outputs": outputs,
        "latent_input_name": latent_input_name,
        "inline_prior": inline_prior,
        "output_name": out_name,
        "output_shape": out_shape,
        "output_dtype": out_dtype,
        "output_layout": out_layout,
        "output_adapter": out_adapter,
        "output_range": primary_out.get("range"),
        "is_image": is_image,
        "out_channels": out_channels,
        "out_height": out_height,
        "out_width": out_width,
        "prior_kind": prior_kind,
        "prior_code_law": prior_code_law,
        "prior_mode": prior_mode,
        "prior_bin": prior_bin,
        "z_dim": z_dim,
        "num_particles": num_particles,
        "sigma": sigma,
        "init_std": init_std,
        "conditioner_kind": cond_kind,
        "conditioner_input_name": cond_input_name,
        "conditioner_inputs": cond_inputs,
        "conditioner_shape": cond_shape,
        "conditioner": dict(conditioner),
        "schema_json_compact": json.dumps(dict(schema), separators=(",", ":"), allow_nan=False),
    }


def write_target_file(staging_dir: Path, rel_posix: str, content: bytes | str) -> Path:
    """Atomically write a file under ``staging_dir`` at ``rel_posix``."""
    dest = staging_dir / rel_posix
    if isinstance(content, bytes):
        return atomic_write_bytes(dest, content)
    return atomic_write_text(dest, content)


def finalize_target_result(
    *,
    target: str,
    staging_dir: Path,
    dest_dir: Path,
    target_subdir: str,
) -> BuildTargetResult:
    """Inventory all emitted files under ``staging_dir / target_subdir`` into a ``BuildTargetResult``."""
    root = staging_dir / target_subdir
    rel_files: list[str] = []
    total_bytes = 0
    agg = hashlib.sha256()
    for item in sorted(root.rglob("*")):
        if not item.is_file():
            continue
        rel = item.relative_to(staging_dir).as_posix()
        rel_files.append(rel)
        size = int(item.stat().st_size)
        total_bytes += size
        digest = sha256_file(item)
        agg.update(f"{digest}  {rel}\n".encode("utf-8"))
    return BuildTargetResult(
        target=target,
        path=dest_dir / target_subdir,
        files=rel_files,
        size_bytes=total_bytes,
        sha256=agg.hexdigest(),
    )


__all__ = [
    "escape_c_string",
    "escape_html",
    "extract_schema_summary",
    "finalize_target_result",
    "format_float_literal",
    "render_template",
    "sanitize_package_slug",
    "write_target_file",
]
