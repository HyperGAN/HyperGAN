"""``--target unreal`` builder: Unreal Engine 5.5-5.8 NNE (ORT / TensorRT-RTX) C++ kit."""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ..spec import BuildTargetResult, TargetPlugin, register_target
from ._common import (
    escape_c_string,
    extract_schema_summary,
    finalize_target_result,
    format_float_literal,
    render_template,
    write_target_file,
)


def _build_unreal_target(ctx: Mapping[str, Any]) -> BuildTargetResult:
    staging_dir = Path(ctx["staging_dir"])
    dest_dir = Path(ctx["dest_dir"])
    info = extract_schema_summary(ctx)

    prior_summary = (
        f"kind={info['prior_kind']}, mode={info['prior_mode']}, z_dim={info['z_dim']}"
        + (f", num_particles={info['num_particles']}" if info["num_particles"] else "")
    )
    if info["inline_prior"]:
        prior_setup = "Prior table is baked inline inside the ONNX graph (`particle_idx` + `eps`); no `prior.bin` file is required."
    elif info["prior_bin"]:
        prior_setup = (
            f"Copy `{info['prior_bin']}` to `Content/{info['prior_bin']}` and include `prior` in "
            "`Project Settings -> Packaging -> Additional Non-Asset Directories to Copy`."
        )
    else:
        prior_setup = "Model uses a Gaussian / fresh_gaussian prior; no `prior.bin` sidecar is required."

    ext_note = f" + `{info['primary_onnx_data']}`" if info["primary_onnx_data"] else ""
    ext_copy = (
        f" Keep sibling `{info['primary_onnx_data']}` alongside `{info['primary_onnx']}` before importing."
        if info["primary_onnx_data"]
        else ""
    )
    cond_input_note = (
        f" (input `{info['conditioner_input_name']}` shape `{info['conditioner_shape']}`)"
        if info["conditioner_input_name"]
        else ""
    )

    cond_shape_u32 = ", ".join(
        f"{int(d)}u" if (isinstance(d, int) and d > 0) else "1u"
        for d in (info["conditioner_shape"] or ())
    )
    cond_shape_expr = f"TArray<uint32>({{ {cond_shape_u32} }})" if cond_shape_u32 else "TArray<uint32>()"

    replacements = {
        "MODEL_NAME": info["name"],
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
        "CONDITIONER_SHAPE_EXPR": cond_shape_expr,
    }

    for name in ("HyperGANGenerator.h", "HyperGANGenerator.cpp", "README.md"):
        write_target_file(
            staging_dir,
            f"targets/unreal/{name}",
            render_template(f"unreal/{name}", replacements),
        )

    return finalize_target_result(
        target="unreal",
        staging_dir=staging_dir,
        dest_dir=dest_dir,
        target_subdir="targets/unreal",
    )


def register() -> TargetPlugin:
    return register_target(
        TargetPlugin(
            name="unreal",
            description="Unreal Engine 5.5-5.8 NNE (NNERuntimeORT / NNERuntimeTRT) C++ kit",
            kind="layer",
            default_precision="fp16",
            default_batch="static:1",
            requires_onnx=True,
            builder=_build_unreal_target,
        ),
        replace=True,
    )


__all__ = ["register"]
