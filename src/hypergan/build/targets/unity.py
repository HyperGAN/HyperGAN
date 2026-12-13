"""``--target unity`` builder: Unity Inference Engine (>= 2.6.0) C# & HLSL compute kit."""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ...build_templates import read_template_bytes
from ..spec import BuildTargetResult, TargetPlugin, register_target
from ._common import (
    escape_c_string,
    extract_schema_summary,
    finalize_target_result,
    format_float_literal,
    render_template,
    sanitize_package_slug,
    write_target_file,
)


def _build_unity_target(ctx: Mapping[str, Any]) -> BuildTargetResult:
    staging_dir = Path(ctx["staging_dir"])
    dest_dir = Path(ctx["dest_dir"])
    info = extract_schema_summary(ctx)

    prior_summary = (
        f"kind={info['prior_kind']}, mode={info['prior_mode']}, z_dim={info['z_dim']}"
        + (f", num_particles={info['num_particles']}" if info["num_particles"] else "")
    )
    if info["inline_prior"]:
        prior_setup = "Prior table is baked inline inside the ONNX graph (`particle_idx` + `eps`); no `prior.bin` asset is required."
    elif info["prior_bin"]:
        prior_setup = (
            f"Copy `{info['prior_bin']}` into `Assets/StreamingAssets/{info['prior_bin']}` "
            "(or rename to `prior.bin.bytes` and assign to `priorBinAsset`)."
        )
    else:
        prior_setup = "Model uses a Gaussian / fresh_gaussian prior; no `prior.bin` sidecar is needed."

    ext_note = f" + `{info['primary_onnx_data']}`" if info["primary_onnx_data"] else ""
    ext_copy = f" and sibling `{info['primary_onnx_data']}`" if info["primary_onnx_data"] else ""
    cond_input_note = (
        f" (input `{info['conditioner_input_name']}` shape `{info['conditioner_shape']}`)"
        if info["conditioner_input_name"]
        else ""
    )

    replacements = {
        "PACKAGE_SLUG": sanitize_package_slug(info["slug"]),
        "MODEL_NAME": info["name"],
        "MODEL_NAME_JSON": escape_c_string(info["name"]),
        "MODEL_NAME_C": escape_c_string(info["name"]),
        "PRECISION": info["precision"],
        "OPSET": str(info["opset"]),
        "BATCH": info["batch"],
        "PRIMARY_ONNX": escape_c_string(info["primary_onnx"]),
        "EXTERNAL_DATA_NOTE": ext_note,
        "EXTERNAL_DATA_COPY_NOTE": ext_copy,
        "PRIOR_BIN": escape_c_string(info["prior_bin"]),
        "PRIOR_MODE": escape_c_string(info["prior_mode"]),
        "PRIOR_KIND": escape_c_string(info["prior_kind"]),
        "PRIOR_CODE_LAW": escape_c_string(info["prior_code_law"]),
        "USES_INLINE_PRIOR": "true" if info["inline_prior"] else "false",
        "Z_DIM": str(info["z_dim"]),
        "NUM_PARTICLES": str(info["num_particles"]),
        "PRIOR_SIGMA": format_float_literal(info["sigma"]),
        "PRIOR_INIT_STD": format_float_literal(info["init_std"]),
        "PRIOR_SUMMARY": prior_summary,
        "PRIOR_SETUP_NOTE": prior_setup,
        "LATENT_INPUT_NAME": escape_c_string(info["latent_input_name"]),
        "OUTPUT_NAME": escape_c_string(info["output_name"]),
        "OUTPUT_SHAPE": str(info["output_shape"]),
        "OUTPUT_DTYPE": escape_c_string(info["output_dtype"]),
        "OUTPUT_LAYOUT": escape_c_string(info["output_layout"]),
        "OUTPUT_ADAPTER": escape_c_string(info["output_adapter"]),
        "IS_IMAGE": "true" if info["is_image"] else "false",
        "OUT_CHANNELS": str(info["out_channels"]),
        "OUT_HEIGHT": str(info["out_height"]),
        "OUT_WIDTH": str(info["out_width"]),
        "CONDITIONER_KIND": escape_c_string(info["conditioner_kind"]),
        "CONDITIONER_INPUT_NAME": escape_c_string(info["conditioner_input_name"]),
        "CONDITIONER_INPUT_NOTE": cond_input_note,
    }

    write_target_file(
        staging_dir,
        "targets/unity/package.json",
        render_template("unity/package.json", replacements),
    )
    write_target_file(
        staging_dir,
        "targets/unity/HyperGANGenerator.cs",
        render_template("unity/HyperGANGenerator.cs", replacements),
    )
    write_target_file(
        staging_dir,
        "targets/unity/HyperGANBlit.compute",
        read_template_bytes("unity/HyperGANBlit.compute"),
    )
    write_target_file(
        staging_dir,
        "targets/unity/README.md",
        render_template("unity/README.md", replacements),
    )

    return finalize_target_result(
        target="unity",
        staging_dir=staging_dir,
        dest_dir=dest_dir,
        target_subdir="targets/unity",
    )


def register() -> TargetPlugin:
    return register_target(
        TargetPlugin(
            name="unity",
            description="Unity Inference Engine (>= 2.6.0) C# & HLSL compute shader kit",
            kind="layer",
            default_precision="fp16",
            default_batch="static:1",
            requires_onnx=True,
            builder=_build_unity_target,
        ),
        replace=True,
    )


__all__ = ["register"]
