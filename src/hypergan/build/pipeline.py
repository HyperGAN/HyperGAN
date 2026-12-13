"""End-to-end orchestrator backing ``hypergan build`` and ``hg.build(...)``."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
import copy
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
from typing import Any

import torch

from .. import __version__ as HYPERGAN_VERSION
from ..artifacts import LoadedGenerator
from ..checkpoints import (
    export_destination,
    export_directory_destination,
    extract_ema_bundle,
    resolve_checkpoint,
)
from ..run_state import sync_directory
from .adapters import (
    describe_output_contract,
    output_contract_to_dict,
    validate_adapter_for_sample,
)
from .conditioner import ConditionerArtifact, emit_conditioner_artifacts
from .ir import (
    OnnxExportResult,
    export_onnx_artifact,
    export_pt2_artifact,
    prepare_build_graph,
)
from .package import (
    commit_staging_dir,
    create_staging_dir,
    finalize_artifact_directory,
    sha256_file,
    write_sha256_sidecar,
)
from .precision import apply_precision_lowering, probe_activation_ranges
from .prior import (
    build_inline_prior_wrapper,
    emit_prior_sidecars,
    inspect_prior,
    sample_inline_prior_inputs,
)
from .spec import (
    ARTIFACT_FORMAT,
    DEFAULT_EXTERNAL_DATA_THRESHOLD_MB,
    DEFAULT_OPSET,
    LAYOUTS,
    MAX_OPSET,
    MIN_OPSET,
    MOE_LOWERING_MODES,
    OUTPUT_ADAPTERS,
    SINGLE_FILE_TARGETS,
    VERIFY_MODES,
    WINDOW_2D_MODES,
    BuildResult,
    BuildTargetResult,
    VerificationReport,
    get_target,
    normalize_build_config,
    normalize_targets,
    prune_export_config,
    redact_example_input,
    resolve_batch_for_targets,
    resolve_precision_for_targets,
)
from .verify import verify_onnx_build


def _slugify(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", value.strip()).strip("-.")
    return cleaned or "model"


def _write_pt_bundle(bundle: Mapping[str, Any], dest: Path, *, write_sidecar: bool = True) -> tuple[Path, str, Path | None]:
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_pt = dest.with_name(f".{dest.name}.{os.getpid()}.tmp")
    try:
        with tmp_pt.open("wb") as stream:
            torch.save(dict(bundle), stream)
            stream.flush()
            os.fsync(stream.fileno())
        tmp_pt.replace(dest)
        sync_directory(dest.parent)
    finally:
        tmp_pt.unlink(missing_ok=True)
    digest = sha256_file(dest)
    sidecar = write_sha256_sidecar(dest, digest)[0] if write_sidecar else None
    return dest, digest, sidecar


def _write_safetensors_bundle(
    bundle: Mapping[str, Any],
    dest: Path,
    *,
    pruned_config: Mapping[str, Any],
    write_sidecar: bool = True,
) -> tuple[Path, str, Path | None]:
    try:
        import safetensors.torch
    except ImportError as exc:
        raise ImportError(
            "Building SafeTensors artifacts requires safetensors: pip install 'hypergan[safetensors]'"
        ) from exc

    tensors: dict[str, torch.Tensor] = {}
    for comp_name, wdict in (bundle.get("model_states") or {}).items():
        if not isinstance(wdict, Mapping):
            continue
        for k, v in wdict.items():
            if isinstance(v, torch.Tensor):
                tensors[f"{comp_name}.{k}"] = v.detach().contiguous().cpu().clone()

    model_buffers_meta: dict[str, list[str]] = {}
    for comp_name, bdict in (bundle.get("model_buffers") or {}).items():
        if not isinstance(bdict, Mapping):
            continue
        saved_names: list[str] = []
        for k, v in bdict.items():
            if isinstance(v, torch.Tensor):
                saved_names.append(k)
                key = f"{comp_name}.{k}"
                if key not in tensors:
                    tensors[key] = v.detach().contiguous().cpu().clone()
        if saved_names:
            model_buffers_meta[comp_name] = sorted(saved_names)

    prior_extra_state = None
    if isinstance(bundle.get("prior"), Mapping):
        for k, v in bundle["prior"].items():
            if isinstance(v, torch.Tensor):
                tensors[f"prior.{k}"] = v.detach().contiguous().cpu().clone()
            elif k == "_extra_state":
                prior_extra_state = v

    prior_buffers_meta: list[str] = []
    if isinstance(bundle.get("prior_buffers"), Mapping):
        for k, v in bundle["prior_buffers"].items():
            if isinstance(v, torch.Tensor):
                prior_buffers_meta.append(k)
                key = f"prior.{k}"
                if key not in tensors:
                    tensors[key] = v.detach().contiguous().cpu().clone()

    raw_example_inputs = bundle.get("example_inputs", {})
    safe_example_inputs = {
        k: redact_example_input(v)
        for k, v in (raw_example_inputs.items() if isinstance(raw_example_inputs, Mapping) else ())
    }
    meta: dict[str, str] = {
        "format": "safetensors",
        "schema_version": "1",
        "step": str(bundle.get("step", 0)),
        "config": json.dumps(dict(pruned_config)),
        "example_inputs": json.dumps(safe_example_inputs),
    }
    if model_buffers_meta:
        meta["model_buffers"] = json.dumps(model_buffers_meta)
    if prior_buffers_meta:
        meta["prior_buffers"] = json.dumps(sorted(prior_buffers_meta))
    if prior_extra_state is not None:
        meta["prior_extra_state"] = json.dumps(prior_extra_state)

    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_st = dest.with_name(f".{dest.name}.{os.getpid()}.tmp")
    try:
        safetensors.torch.save_file(tensors, str(tmp_st), metadata=meta)
        with tmp_st.open("rb") as handle:
            os.fsync(handle.fileno())
        tmp_st.replace(dest)
        sync_directory(dest.parent)
    finally:
        tmp_st.unlink(missing_ok=True)

    digest = sha256_file(dest)
    sidecar = write_sha256_sidecar(dest, digest)[0] if write_sidecar else None
    return dest, digest, sidecar


def _resolve_source_bundle(
    run: Any,
    *,
    checkpoint: str | int | Path,
    include_example_inputs: bool,
) -> tuple[dict[str, Any], dict[str, Any], Path | None, Path | None, str, str, str]:
    """Resolve run/bundle source into ``(bundle, orig_config, run_dir, ckpt_dir, slug, run_id, ckpt_label)``."""
    from ..api import _run_path

    # Allow passing a direct standalone .pt bundle file directly to hypergan build!
    if isinstance(run, (str, Path)):
        cand = Path(run)
        if cand.is_file() and cand.suffix.lower() == ".pt":
            bundle = extract_ema_bundle(cand, include_example_inputs=include_example_inputs, include_evaluation_components=False)
            orig_cfg = dict(bundle.get("config") or {})
            parent_manifest = cand.parent / "manifest.json"
            if parent_manifest.is_file():
                try:
                    pm = json.loads(parent_manifest.read_text(encoding="utf-8"))
                    if isinstance(pm.get("config"), dict):
                        orig_cfg = pm["config"]
                except Exception:
                    pass
            identity = bundle.get("identity") if isinstance(bundle.get("identity"), dict) else {}
            run_id = str(identity.get("run_id") or "")
            name = str(orig_cfg.get("name") or cand.stem)
            return bundle, orig_cfg, cand.parent, None, _slugify(name), run_id, cand.name

    resolved_run = _run_path(run)
    ckpt_dir = resolve_checkpoint(resolved_run, target=checkpoint)
    bundle = extract_ema_bundle(ckpt_dir, include_example_inputs=include_example_inputs, include_evaluation_components=False)

    orig_cfg: dict[str, Any] = dict(bundle.get("config") or {})
    run_id = str((bundle.get("identity") or {}).get("run_id") or "")
    slug = resolved_run.name
    for mpath in (ckpt_dir / "manifest.json", resolved_run / "manifest.json"):
        if mpath.is_file():
            try:
                mdata = json.loads(mpath.read_text(encoding="utf-8"))
                if isinstance(mdata.get("config"), dict):
                    orig_cfg = mdata["config"]
                    if not run_id and mdata.get("run_id"):
                        run_id = str(mdata["run_id"])
                    if mdata.get("slug"):
                        slug = str(mdata["slug"])
                    break
            except Exception:
                pass
    ckpt_label = f"step-{bundle.get('step', 0):08d}"
    return bundle, orig_cfg, resolved_run, ckpt_dir, _slugify(slug), run_id, ckpt_label


def _is_single_file_mode(targets: tuple[str, ...], output: Path | str | None) -> bool:
    if len(targets) != 1 or targets[0] not in SINGLE_FILE_TARGETS:
        return False
    return True


def _package_versions(hndl_version: str | None) -> dict[str, str | None]:
    versions: dict[str, str | None] = {
        "hypergan": HYPERGAN_VERSION,
        "torch": torch.__version__,
        "hndl": hndl_version,
    }
    if versions["hndl"] is None:
        try:
            import hndl
            versions["hndl"] = getattr(hndl, "__version__", None)
        except ImportError:
            pass
    for pkg in ("onnx", "onnxscript", "onnxruntime"):
        try:
            mod = __import__(pkg)
            versions[pkg] = getattr(mod, "__version__", None)
        except ImportError:
            pass
    return versions


def build(
    run: Any = None,
    *,
    output: Path | str | None = None,
    targets: str | Iterable[str] | None = None,
    checkpoint: str | int | Path = "latest",
    precision: str | None = None,
    keep_sensitive_fp32: bool | None = None,
    opset: int | None = None,
    batch: str | None = None,
    bake_prior: str | None = None,
    output_adapter: str | None = None,
    layout: str | None = None,
    conditioner: str | None = None,
    prompt_bank: Path | str | None = None,
    remote_endpoint: str | None = None,
    include_preprocessor: bool | None = None,
    verify: str | None = None,
    budgets: Mapping[str, float | None] | None = None,
    unroll_loops: bool | None = None,
    moe_lowering: str | None = None,
    window_2d_mode: str | None = None,
    external_data_threshold_mb: int | None = None,
    ort_web_dir: Path | str | None = None,
    include_example_inputs: bool = False,
    device: str = "cpu",
    force: bool = False,
) -> BuildResult:
    """Compile and verify portable edge-compute artifacts from a trained run or EMA bundle."""
    bundle, orig_cfg, run_dir, ckpt_dir, slug, run_id, ckpt_label = _resolve_source_bundle(
        run,
        checkpoint=checkpoint,
        include_example_inputs=include_example_inputs,
    )

    # Merge observation-only [build] defaults from the run's recipe (explicit caller args win).
    toml_build = normalize_build_config(orig_cfg.get("build")) if isinstance(orig_cfg.get("build"), Mapping) else {}
    toml_hndl = toml_build.get("hndl") if isinstance(toml_build.get("hndl"), Mapping) else {}
    toml_verify = toml_build.get("verify") if isinstance(toml_build.get("verify"), Mapping) else {}

    eff_targets = normalize_targets(targets if targets is not None else toml_build.get("default_targets", ("bundle",)))
    eff_precision = resolve_precision_for_targets(
        precision if precision is not None else toml_build.get("precision", "auto"),
        eff_targets,
    )
    eff_keep_fp32 = (
        bool(keep_sensitive_fp32)
        if keep_sensitive_fp32 is not None
        else bool(toml_build.get("keep_sensitive_fp32", True))
    )
    eff_opset = int(opset if opset is not None else toml_build.get("opset", DEFAULT_OPSET))
    if not (MIN_OPSET <= eff_opset <= MAX_OPSET):
        raise ValueError(f"opset must be between {MIN_OPSET} and {MAX_OPSET}, got {eff_opset!r}")
    eff_batch = resolve_batch_for_targets(
        batch if batch is not None else toml_build.get("batch", "auto"),
        eff_targets,
    )
    eff_bake_prior = bake_prior if bake_prior is not None else toml_build.get("bake_prior", "sidecar")
    eff_adapter = output_adapter if output_adapter is not None else toml_build.get("output_adapter", "none")
    eff_layout = layout if layout is not None else toml_build.get("layout", "nchw")
    eff_conditioner = conditioner if conditioner is not None else toml_build.get("conditioner", "manifest")
    eff_include_prep = (
        bool(include_preprocessor)
        if include_preprocessor is not None
        else bool(toml_build.get("include_preprocessor", False))
    )
    eff_verify = verify if verify is not None else toml_verify.get("mode", "full")
    if eff_verify not in VERIFY_MODES:
        raise ValueError(f"verify must be one of {', '.join(VERIFY_MODES)}, got {eff_verify!r}")
    eff_unroll_loops = (
        bool(unroll_loops) if unroll_loops is not None else bool(toml_hndl.get("unroll_loops", True))
    )
    eff_moe_lowering = moe_lowering if moe_lowering is not None else toml_hndl.get("moe_lowering", "auto")
    if eff_moe_lowering not in MOE_LOWERING_MODES:
        raise ValueError(f"moe_lowering must be one of {', '.join(MOE_LOWERING_MODES)}, got {eff_moe_lowering!r}")
    eff_window_2d = window_2d_mode if window_2d_mode is not None else toml_hndl.get("window_2d_mode", "local")
    if eff_window_2d not in WINDOW_2D_MODES:
        raise ValueError(f"window_2d_mode must be one of {', '.join(WINDOW_2D_MODES)}, got {eff_window_2d!r}")
    eff_window_2d = "local" if eff_window_2d == "unfold" else eff_window_2d
    eff_strip_checks = bool(toml_hndl.get("strip_autocast_checks", True))
    eff_ext_threshold_mb = int(
        external_data_threshold_mb
        if external_data_threshold_mb is not None
        else toml_build.get("external_data_threshold_mb", DEFAULT_EXTERNAL_DATA_THRESHOLD_MB)
    )
    if eff_ext_threshold_mb < 1:
        raise ValueError("external_data_threshold_mb must be a positive integer")
    if eff_adapter not in OUTPUT_ADAPTERS:
        raise ValueError(f"output_adapter must be one of {', '.join(OUTPUT_ADAPTERS)}, got {eff_adapter!r}")
    if eff_layout not in LAYOUTS:
        raise ValueError(f"layout must be one of {', '.join(LAYOUTS)}, got {eff_layout!r}")

    eff_budgets: dict[str, float | None] = {
        key: toml_verify.get(key)
        for key in ("min_psnr", "min_ssim", "max_abs_err", "max_luma_err", "max_size_mb", "max_latency_ms")
    }
    if budgets:
        for key, val in budgets.items():
            if val is not None:
                eff_budgets[key] = float(val)

    kept_components = bundle["components"].keys() if isinstance(bundle.get("components"), Mapping) else None
    pruned_config = prune_export_config(bundle.get("config") or orig_cfg, keep_components=kept_components)
    # Ensure exported bundle always carries the pruned/redacted config.
    clean_bundle = dict(bundle)
    clean_bundle["config"] = pruned_config
    step = int(clean_bundle.get("step", 0))
    model_name = str(pruned_config.get("name") or orig_cfg.get("name") or slug)

    # ------------------------------------------------------------------
    # Fast path: single-file targets (pt / safetensors / pt2 / onnx)
    # ------------------------------------------------------------------
    if _is_single_file_mode(eff_targets, output):
        target_name = eff_targets[0]
        ext = get_target(target_name).single_file_ext or f".{target_name}"
        if output is not None:
            dest_raw: Path | str = output
        elif target_name == "pt" and run_dir is not None:
            dest_raw = run_dir
        else:
            dest_raw = Path("dist") / f"{slug}{ext}"

        dest = export_destination(dest_raw, ext, checkpoint=ckpt_dir)

        if target_name == "pt":
            out_path, digest, sidecar = _write_pt_bundle(clean_bundle, dest, write_sidecar=True)
            size_bytes = int(out_path.stat().st_size)
            files_list = [out_path.name] + ([sidecar.name] if sidecar else [])
            return BuildResult(
                output_dir=out_path.parent,
                primary_artifact=out_path,
                targets={
                    "pt": BuildTargetResult(
                        target="pt",
                        path=out_path,
                        files=files_list,
                        size_bytes=size_bytes,
                        sha256=digest,
                    )
                },
                step=step,
                run_id=run_id,
                precision="fp32",
                opset=eff_opset,
                files={
                    out_path.name: {"sha256": digest, "bytes": size_bytes, "content_type": "application/octet-stream"},
                },
            )

        if target_name == "safetensors":
            out_path, digest, sidecar = _write_safetensors_bundle(
                clean_bundle,
                dest,
                pruned_config=pruned_config,
                write_sidecar=True,
            )
            size_bytes = int(out_path.stat().st_size)
            files_list = [out_path.name] + ([sidecar.name] if sidecar else [])
            return BuildResult(
                output_dir=out_path.parent,
                primary_artifact=out_path,
                targets={
                    "safetensors": BuildTargetResult(
                        target="safetensors",
                        path=out_path,
                        files=files_list,
                        size_bytes=size_bytes,
                        sha256=digest,
                    )
                },
                step=step,
                run_id=run_id,
                precision="fp32",
                opset=eff_opset,
                files={
                    out_path.name: {"sha256": digest, "bytes": size_bytes, "content_type": "application/octet-stream"},
                },
            )

        # Graph-compiled single-file targets: pt2 or onnx.
        lg = LoadedGenerator(clean_bundle, device=device)
        prior_art = inspect_prior(lg, clean_bundle, requested_mode=eff_bake_prior)
        prepared = prepare_build_graph(
            lg,
            clean_bundle,
            include_preprocessor=eff_include_prep,
            moe_lowering=eff_moe_lowering,
            window_2d_mode=eff_window_2d,
            unroll_loops=eff_unroll_loops,
            strip_autocast_checks_flag=eff_strip_checks,
            opset=eff_opset,
            output_adapter=eff_adapter,
            layout=eff_layout,
            dynamic_batch=(eff_batch == "dynamic"),
        )
        validate_adapter_for_sample(prepared.sample_output_b1, adapter=eff_adapter, layout=eff_layout)

        probe = probe_activation_ranges(prepared.export_module, prepared.sample_inputs_b1)
        lowered_mod, prec_report = apply_precision_lowering(
            prepared.export_module,
            precision=eff_precision,
            keep_sensitive_fp32=eff_keep_fp32,
            overflow_modules=probe.overflow_risk_modules,
        )

        # Inline prior wrapping when explicitly requested on single-file onnx/pt2.
        use_inline = (prior_art.mode == "inline") and (prior_art.centers_fp16 is not None)
        export_mod = lowered_mod
        export_input_names = prepared.input_names
        export_b1 = prepared.sample_inputs_b1
        export_b2 = prepared.sample_inputs_b2
        inline_prior_obj = None
        inline_sampler = None
        if use_inline:
            cond_names = prepared.input_names[1:]
            export_mod = build_inline_prior_wrapper(
                lowered_mod,
                prior_art,
                cond_names=cond_names,
                latent_dtype=torch.float32,
                device=lg.device,
            )
            export_input_names = ("particle_idx", "eps", *cond_names)
            idx1, eps1, _ = sample_inline_prior_inputs(prior_art, 1, seed=42, device=lg.device)
            idx2, eps2, _ = sample_inline_prior_inputs(prior_art, 2, seed=142, device=lg.device)
            export_b1 = (idx1, eps1, *prepared.sample_inputs_b1[1:])
            export_b2 = (idx2, eps2, *prepared.sample_inputs_b2[1:])
            inline_prior_obj = prior_art
            inline_sampler = lambda bs, s: sample_inline_prior_inputs(prior_art, bs, seed=s, device=lg.device)

        if target_name == "pt2":
            out_path, digest, sidecar = export_pt2_artifact(
                export_mod,
                export_b1,
                export_b2,
                dest,
                batch_mode=eff_batch,
                write_sidecar=True,
            )
            size_bytes = int(out_path.stat().st_size)
            files_list = [out_path.name] + ([sidecar.name] if sidecar else [])
            return BuildResult(
                output_dir=out_path.parent,
                primary_artifact=out_path,
                targets={
                    "pt2": BuildTargetResult(
                        target="pt2",
                        path=out_path,
                        files=files_list,
                        size_bytes=size_bytes,
                        sha256=digest,
                    )
                },
                step=step,
                run_id=run_id,
                precision=eff_precision,
                opset=eff_opset,
                files={
                    out_path.name: {"sha256": digest, "bytes": size_bytes, "content_type": "application/octet-stream"},
                },
            )

        # Single-file ONNX target: stage & verify before committing to dest so failed verification never leaves broken files.
        cond_specs = [s for s in prepared.input_specs if s["role"] == "conditioning"]
        out_contract = describe_output_contract(
            prepared.sample_output_b1,
            name=prepared.output_name,
            adapter=eff_adapter,
            layout=eff_layout,
            dynamic_batch=(eff_batch == "dynamic"),
            natural_range=[-1.0, 1.0] if prepared.is_tanh_bounded else None,
        )
        cond_art = emit_conditioner_artifacts(
            orig_config=orig_cfg,
            cond_specs=cond_specs,
            output_shape=out_contract.shape,
            stripped_preprocessors=prepared.stripped_preprocessors,
            conditioner_dir=None,
            mode=eff_conditioner,
            prompt_bank=prompt_bank,
            remote_endpoint=remote_endpoint,
            include_preprocessor=eff_include_prep,
            run_dir=run_dir,
        )
        gray_idx, preproc_rgb_idx = _colorization_input_indices(
            cond_art, prepared.input_names, include_preprocessor=eff_include_prep
        )

        with tempfile.TemporaryDirectory(prefix=".hg-onnx-single-", dir=dest.parent) as tmp_stage:
            staged_dest = Path(tmp_stage) / dest.name
            onnx_res = export_onnx_artifact(
                export_mod,
                export_b1,
                export_b2,
                staged_dest,
                input_names=export_input_names,
                output_name=prepared.output_name,
                opset=eff_opset,
                batch_mode=eff_batch,
                external_data_threshold_mb=eff_ext_threshold_mb,
                write_sidecars=False,
            )
            total_bytes = int(onnx_res.onnx_path.stat().st_size) + (
                int(onnx_res.data_path.stat().st_size) if onnx_res.data_path else 0
            )
            ver_report = verify_onnx_build(
                onnx_path=onnx_res.onnx_path,
                input_names=export_input_names,
                output_name=prepared.output_name,
                reference_fn=prepared.reference_fn,
                sample_inputs_b1=prepared.sample_inputs_b1,
                mode=eff_verify,
                precision=eff_precision,
                batch_mode=eff_batch,
                output_adapter=eff_adapter,
                layout=eff_layout,
                is_tanh_bounded=prepared.is_tanh_bounded,
                colorization_gray_index=gray_idx,
                colorization_rgb_preproc_index=preproc_rgb_idx,
                activation_probe=probe,
                budgets=eff_budgets,
                total_size_bytes=total_bytes,
                verification_dir=None,
                device=device,
                inline_prior=inline_prior_obj,
                prior_sampler=inline_sampler,
                extra_warnings=[*prec_report.warnings, *cond_art.warnings],
            )
            if not ver_report.passed:
                raise RuntimeError(
                    "ONNX build verification failed:\n- " + "\n- ".join(ver_report.warnings or ["unknown failure"])
                )

            final_data: Path | None = None
            data_sidecar: Path | None = None
            if onnx_res.data_path is not None:
                final_data = dest.parent / onnx_res.data_path.name
                onnx_res.data_path.replace(final_data)
                data_sidecar = write_sha256_sidecar(final_data, onnx_res.data_sha256)[0]
            onnx_res.onnx_path.replace(dest)
            onnx_sidecar = write_sha256_sidecar(dest, onnx_res.onnx_sha256)[0]
            sync_directory(dest.parent)

        files_list = [dest.name, onnx_sidecar.name]
        files_map: dict[str, dict[str, Any]] = {
            dest.name: {
                "sha256": onnx_res.onnx_sha256,
                "bytes": int(dest.stat().st_size),
                "content_type": "application/octet-stream",
            }
        }
        if final_data is not None and onnx_res.data_sha256 is not None:
            files_list.append(final_data.name)
            if data_sidecar is not None:
                files_list.append(data_sidecar.name)
            files_map[final_data.name] = {
                "sha256": onnx_res.data_sha256,
                "bytes": int(final_data.stat().st_size),
                "content_type": "application/octet-stream",
            }
        return BuildResult(
            output_dir=dest.parent,
            primary_artifact=dest,
            targets={
                "onnx": BuildTargetResult(
                    target="onnx",
                    path=dest,
                    files=files_list,
                    size_bytes=total_bytes,
                    sha256=onnx_res.onnx_sha256,
                )
            },
            step=step,
            run_id=run_id,
            precision=eff_precision,
            opset=eff_opset,
            verification=ver_report,
            files=files_map,
        )

    # ------------------------------------------------------------------
    # Directory artifact mode: canonical hypergan-artifact/1 (+ extra targets / layer kits)
    # ------------------------------------------------------------------
    dest_dir = export_directory_destination(
        output if output is not None else (Path("dist") / slug),
        checkpoint=ckpt_dir,
        force=force,
    )

    lg = LoadedGenerator(clean_bundle, device=device)
    prior_art = inspect_prior(lg, clean_bundle, requested_mode=eff_bake_prior)
    prepared = prepare_build_graph(
        lg,
        clean_bundle,
        include_preprocessor=eff_include_prep,
        moe_lowering=eff_moe_lowering,
        window_2d_mode=eff_window_2d,
        unroll_loops=eff_unroll_loops,
        strip_autocast_checks_flag=eff_strip_checks,
        opset=eff_opset,
        output_adapter=eff_adapter,
        layout=eff_layout,
        dynamic_batch=(eff_batch == "dynamic"),
    )
    validate_adapter_for_sample(prepared.sample_output_b1, adapter=eff_adapter, layout=eff_layout)
    out_contract = describe_output_contract(
        prepared.sample_output_b1,
        name=prepared.output_name,
        adapter=eff_adapter,
        layout=eff_layout,
        dynamic_batch=(eff_batch == "dynamic"),
        natural_range=[-1.0, 1.0] if prepared.is_tanh_bounded else None,
    )

    # Probe FP32 activations before precision lowering.
    probe = probe_activation_ranges(prepared.export_module, prepared.sample_inputs_b1)

    staging = create_staging_dir(dest_dir)
    try:
        models_dir = staging / "models"
        prior_dir = staging / "prior"
        cond_dir = staging / "conditioner"
        ver_dir = staging / "verification"
        models_dir.mkdir(parents=True, exist_ok=True)

        target_results: dict[str, BuildTargetResult] = {}

        # Export FP32 .pt2 before applying in-place FP16 lowering if requested alongside FP16 targets.
        if "pt2" in eff_targets and eff_precision == "fp16":
            pt2_path, pt2_sha, pt2_sc = export_pt2_artifact(
                prepared.export_module,
                prepared.sample_inputs_b1,
                prepared.sample_inputs_b2,
                models_dir / "generator.pt2",
                batch_mode=eff_batch,
                write_sidecar=True,
            )
            pt2_files = [pt2_path.relative_to(staging).as_posix()]
            if pt2_sc:
                pt2_files.append(pt2_sc.relative_to(staging).as_posix())
            target_results["pt2"] = BuildTargetResult(
                target="pt2",
                path=dest_dir / "models" / "generator.pt2",
                files=pt2_files,
                size_bytes=int(pt2_path.stat().st_size),
                sha256=pt2_sha,
            )

        lowered_mod, prec_report = apply_precision_lowering(
            prepared.export_module,
            precision=eff_precision,
            keep_sensitive_fp32=eff_keep_fp32,
            overflow_modules=probe.overflow_risk_modules,
        )

        # 1. Emit prior sidecars when requested (auto-skipped for fresh_gaussian / gaussian).
        emit_prior_sidecars(prior_art, prior_dir)

        # 2. Emit conditioner spec + optional train_mean / prompt_bank.
        cond_specs = [s for s in prepared.input_specs if s["role"] == "conditioning"]
        cond_art = emit_conditioner_artifacts(
            orig_config=orig_cfg,
            cond_specs=cond_specs,
            output_shape=out_contract.shape,
            stripped_preprocessors=prepared.stripped_preprocessors,
            conditioner_dir=cond_dir,
            mode=eff_conditioner,
            prompt_bank=prompt_bank,
            remote_endpoint=remote_endpoint,
            include_preprocessor=eff_include_prep,
            run_dir=run_dir,
        )

        needs_onnx = any(get_target(t).requires_onnx for t in eff_targets) or ("bundle" in eff_targets)
        primary_onnx_res: OnnxExportResult | None = None
        inline_onnx_res: OnnxExportResult | None = None

        # Determine primary ONNX signature:
        # - bake_prior == "inline": primary models/generator.onnx wraps inline prior (particle_idx, eps, *cond)
        # - bake_prior in ("sidecar", "none", "both"): primary models/generator.onnx takes (latent, *cond)
        # - bake_prior == "both": additionally emits models/generator_inline_prior.onnx
        primary_uses_inline = (prior_art.mode == "inline") and (prior_art.centers_fp16 is not None)
        if primary_uses_inline:
            cond_names = prepared.input_names[1:]
            primary_mod = build_inline_prior_wrapper(
                lowered_mod,
                prior_art,
                cond_names=cond_names,
                latent_dtype=torch.float32,
                device=lg.device,
            )
            primary_input_names = ("particle_idx", "eps", *cond_names)
            idx1, eps1, _ = sample_inline_prior_inputs(prior_art, 1, seed=42, device=lg.device)
            idx2, eps2, _ = sample_inline_prior_inputs(prior_art, 2, seed=142, device=lg.device)
            primary_b1 = (idx1, eps1, *prepared.sample_inputs_b1[1:])
            primary_b2 = (idx2, eps2, *prepared.sample_inputs_b2[1:])
            schema_inputs = [
                {
                    "name": "particle_idx",
                    "shape": ["B" if eff_batch == "dynamic" else 1],
                    "dtype": "int32",
                    "role": "prior_particle_index",
                    "range": [0, max(0, prior_art.num_particles - 1)],
                },
                {
                    "name": "eps",
                    "shape": ["B" if eff_batch == "dynamic" else 1, prior_art.z_dim],
                    "dtype": "float32",
                    "role": "prior_noise",
                },
                *cond_specs,
            ]
        else:
            primary_mod = lowered_mod
            primary_input_names = prepared.input_names
            primary_b1 = prepared.sample_inputs_b1
            primary_b2 = prepared.sample_inputs_b2
            schema_inputs = list(prepared.input_specs)

        if needs_onnx:
            primary_onnx_res = export_onnx_artifact(
                primary_mod,
                primary_b1,
                primary_b2,
                models_dir / "generator.onnx",
                input_names=primary_input_names,
                output_name=prepared.output_name,
                opset=eff_opset,
                batch_mode=eff_batch,
                external_data_threshold_mb=eff_ext_threshold_mb,
                write_sidecars=True,
            )
            if prior_art.mode == "both" and prior_art.centers_fp16 is not None:
                cond_names = prepared.input_names[1:]
                inline_mod = build_inline_prior_wrapper(
                    lowered_mod,
                    prior_art,
                    cond_names=cond_names,
                    latent_dtype=torch.float32,
                    device=lg.device,
                )
                idx1, eps1, _ = sample_inline_prior_inputs(prior_art, 1, seed=42, device=lg.device)
                idx2, eps2, _ = sample_inline_prior_inputs(prior_art, 2, seed=142, device=lg.device)
                inline_onnx_res = export_onnx_artifact(
                    inline_mod,
                    (idx1, eps1, *prepared.sample_inputs_b1[1:]),
                    (idx2, eps2, *prepared.sample_inputs_b2[1:]),
                    models_dir / "generator_inline_prior.onnx",
                    input_names=("particle_idx", "eps", *cond_names),
                    output_name=prepared.output_name,
                    opset=eff_opset,
                    batch_mode=eff_batch,
                    external_data_threshold_mb=eff_ext_threshold_mb,
                    write_sidecars=True,
                )

        # 3. Emit optional additional core targets inside models/.
        if "pt" in eff_targets:
            pt_path, pt_sha, pt_sc = _write_pt_bundle(clean_bundle, models_dir / "model.pt", write_sidecar=True)
            pt_files = [pt_path.relative_to(staging).as_posix()]
            if pt_sc:
                pt_files.append(pt_sc.relative_to(staging).as_posix())
            target_results["pt"] = BuildTargetResult(
                target="pt",
                path=dest_dir / "models" / "model.pt",
                files=pt_files,
                size_bytes=int(pt_path.stat().st_size),
                sha256=pt_sha,
            )

        if "safetensors" in eff_targets:
            st_path, st_sha, st_sc = _write_safetensors_bundle(
                clean_bundle,
                models_dir / "model.safetensors",
                pruned_config=pruned_config,
                write_sidecar=True,
            )
            st_files = [st_path.relative_to(staging).as_posix()]
            if st_sc:
                st_files.append(st_sc.relative_to(staging).as_posix())
            target_results["safetensors"] = BuildTargetResult(
                target="safetensors",
                path=dest_dir / "models" / "model.safetensors",
                files=st_files,
                size_bytes=int(st_path.stat().st_size),
                sha256=st_sha,
            )

        if "pt2" in eff_targets and "pt2" not in target_results:
            pt2_path, pt2_sha, pt2_sc = export_pt2_artifact(
                lowered_mod,
                prepared.sample_inputs_b1,
                prepared.sample_inputs_b2,
                models_dir / "generator.pt2",
                batch_mode=eff_batch,
                write_sidecar=True,
            )
            pt2_files = [pt2_path.relative_to(staging).as_posix()]
            if pt2_sc:
                pt2_files.append(pt2_sc.relative_to(staging).as_posix())
            target_results["pt2"] = BuildTargetResult(
                target="pt2",
                path=dest_dir / "models" / "generator.pt2",
                files=pt2_files,
                size_bytes=int(pt2_path.stat().st_size),
                sha256=pt2_sha,
            )

        if "onnx" in eff_targets and primary_onnx_res is not None:
            onnx_files = [primary_onnx_res.onnx_path.relative_to(staging).as_posix()]
            onnx_bytes = int(primary_onnx_res.onnx_path.stat().st_size)
            if primary_onnx_res.onnx_sidecar:
                onnx_files.append(primary_onnx_res.onnx_sidecar.relative_to(staging).as_posix())
            if primary_onnx_res.data_path:
                onnx_files.append(primary_onnx_res.data_path.relative_to(staging).as_posix())
                onnx_bytes += int(primary_onnx_res.data_path.stat().st_size)
            if primary_onnx_res.data_sidecar:
                onnx_files.append(primary_onnx_res.data_sidecar.relative_to(staging).as_posix())
            target_results["onnx"] = BuildTargetResult(
                target="onnx",
                path=dest_dir / "models" / "generator.onnx",
                files=onnx_files,
                size_bytes=onnx_bytes,
                sha256=primary_onnx_res.onnx_sha256,
            )

        # 4. Run build-time ONNX Runtime verification gates.
        ver_report: VerificationReport | None = None
        if primary_onnx_res is not None:
            staged_bytes = sum(p.stat().st_size for p in staging.rglob("*") if p.is_file())
            gray_idx, preproc_rgb_idx = _colorization_input_indices(
                cond_art, prepared.input_names, include_preprocessor=eff_include_prep
            )
            ver_report = verify_onnx_build(
                onnx_path=primary_onnx_res.onnx_path,
                input_names=primary_input_names,
                output_name=prepared.output_name,
                reference_fn=prepared.reference_fn,
                sample_inputs_b1=prepared.sample_inputs_b1,
                mode=eff_verify,
                precision=eff_precision,
                batch_mode=eff_batch,
                output_adapter=eff_adapter,
                layout=eff_layout,
                is_tanh_bounded=prepared.is_tanh_bounded,
                colorization_gray_index=gray_idx,
                colorization_rgb_preproc_index=preproc_rgb_idx,
                activation_probe=probe,
                budgets=eff_budgets,
                total_size_bytes=staged_bytes,
                verification_dir=ver_dir,
                device=device,
                inline_prior=prior_art if primary_uses_inline else None,
                prior_sampler=(
                    (lambda bs, s: sample_inline_prior_inputs(prior_art, bs, seed=s, device=lg.device))
                    if primary_uses_inline
                    else None
                ),
                extra_warnings=[*prec_report.warnings, *cond_art.warnings],
            )
            if not ver_report.passed:
                raise RuntimeError(
                    "Build verification failed:\n- " + "\n- ".join(ver_report.warnings or ["unknown failure"])
                )
            # Also verify secondary inline ONNX when bake_prior == "both".
            if inline_onnx_res is not None and eff_verify != "none":
                inline_ver = verify_onnx_build(
                    onnx_path=inline_onnx_res.onnx_path,
                    input_names=("particle_idx", "eps", *prepared.input_names[1:]),
                    output_name=prepared.output_name,
                    reference_fn=prepared.reference_fn,
                    sample_inputs_b1=prepared.sample_inputs_b1,
                    mode="smoke" if eff_verify == "smoke" else "full",
                    precision=eff_precision,
                    batch_mode=eff_batch,
                    output_adapter=eff_adapter,
                    layout=eff_layout,
                    is_tanh_bounded=prepared.is_tanh_bounded,
                    colorization_gray_index=gray_idx,
                    colorization_rgb_preproc_index=preproc_rgb_idx,
                    activation_probe=None,
                    budgets=eff_budgets,
                    total_size_bytes=0,
                    verification_dir=None,
                    device=device,
                    inline_prior=prior_art,
                    prior_sampler=lambda bs, s: sample_inline_prior_inputs(prior_art, bs, seed=s, device=lg.device),
                )
                if not inline_ver.passed:
                    raise RuntimeError(
                        "Inline-prior ONNX verification failed:\n- "
                        + "\n- ".join(inline_ver.warnings or ["unknown failure"])
                    )

        # 5. Build machine-readable schema.json & invoke any registered layer target plugins (PR B).
        prior_meta = prior_art.to_metadata(staging)
        schema = {
            "format": ARTIFACT_FORMAT,
            "schema_version": 1,
            "batch": eff_batch,
            "precision": eff_precision,
            "opset": eff_opset,
            "models": {
                "primary_onnx": "models/generator.onnx" if primary_onnx_res else None,
                "primary_onnx_data": (
                    primary_onnx_res.data_path.relative_to(staging).as_posix()
                    if (primary_onnx_res and primary_onnx_res.data_path)
                    else None
                ),
                "inline_prior_onnx": (
                    inline_onnx_res.onnx_path.relative_to(staging).as_posix() if inline_onnx_res else None
                ),
            },
            "inputs": schema_inputs,
            "outputs": [output_contract_to_dict(out_contract)],
            "prior": prior_meta,
            "conditioner": cond_art.spec,
        }

        layer_context = {
            "staging_dir": staging,
            "dest_dir": dest_dir,
            "name": model_name,
            "slug": slug,
            "step": step,
            "run_id": run_id,
            "precision": eff_precision,
            "opset": eff_opset,
            "batch": eff_batch,
            "schema": schema,
            "prior": prior_art,
            "conditioner": cond_art,
            "verification": ver_report,
            "ort_web_dir": Path(ort_web_dir) if ort_web_dir is not None else None,
        }
        for target_name in eff_targets:
            plugin = get_target(target_name)
            if plugin.kind == "layer" and plugin.builder is not None:
                res = plugin.builder(layer_context)
                target_results[target_name] = res

        # 6. Finalize schema.json, README.md, manifest.json, and SHA256SUMS inside staging.
        model_summary: dict[str, Any] = {
            "name": model_name,
            "params": prepared.param_count,
            "flops": prepared.flops,
            "fp32_islands": list(prec_report.fp32_islands),
            "overflow_protected": list(prec_report.overflow_protected),
        }
        # Normalize verification smoke_grid_path to final dest_dir before serializing manifest.
        if ver_report is not None and ver_report.smoke_grid_path is not None and ver_report.smoke_grid_path.is_relative_to(staging):
            rel_grid = ver_report.smoke_grid_path.relative_to(staging)
            ver_report = VerificationReport(**{**dict(ver_report), "smoke_grid_path": dest_dir / rel_grid})

        _, _, all_files = finalize_artifact_directory(
            staging,
            name=model_name,
            step=step,
            run_id=run_id,
            checkpoint_label=ckpt_label,
            targets=eff_targets,
            precision=eff_precision,
            keep_sensitive_fp32=eff_keep_fp32,
            opset=eff_opset,
            batch=eff_batch,
            pruned_config=pruned_config,
            schema=schema,
            prior_info=prior_meta,
            conditioner_info=cond_art.spec,
            verification=ver_report,
            model_summary=model_summary,
            versions=_package_versions(prepared.hndl_version),
        )

        # Final size budget check over the complete packaged directory.
        total_dir_bytes = sum(int(entry["bytes"]) for entry in all_files.values())
        if ver_report is not None:
            ver_report = VerificationReport(**{**dict(ver_report), "total_size_bytes": total_dir_bytes})
        if eff_budgets.get("max_size_mb") is not None:
            if total_dir_bytes > float(eff_budgets["max_size_mb"]) * 1024.0 * 1024.0:
                raise RuntimeError(
                    f"Size budget exceeded: {total_dir_bytes / (1024 * 1024):.2f} MiB > "
                    f"{float(eff_budgets['max_size_mb']):.2f} MiB"
                )

        # 7. Atomically commit staging -> dest_dir.
        final_dir = commit_staging_dir(staging, dest_dir, force=force)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    if "bundle" in eff_targets or "bundle" not in target_results:
        bundle_files = sorted(all_files.keys()) + ["SHA256SUMS"]
        target_results["bundle"] = BuildTargetResult(
            target="bundle",
            path=final_dir,
            files=bundle_files,
            size_bytes=sum(int(entry["bytes"]) for entry in all_files.values()),
            sha256=sha256_file(final_dir / "manifest.json"),
        )

    return BuildResult(
        output_dir=final_dir,
        primary_artifact=final_dir,
        manifest_path=final_dir / "manifest.json",
        sha256sums_path=final_dir / "SHA256SUMS",
        targets=target_results,
        step=step,
        run_id=run_id,
        precision=eff_precision,
        opset=eff_opset,
        verification=ver_report,
        files=all_files,
    )


def _colorization_input_indices(
    cond_art: ConditionerArtifact,
    input_names: tuple[str, ...],
    *,
    include_preprocessor: bool,
) -> tuple[int | None, int | None]:
    if cond_art.kind != "colorization_luma":
        return None, None
    in_name = cond_art.spec.get("input_name")
    if isinstance(in_name, str) and in_name in input_names:
        idx = input_names.index(in_name)
        if include_preprocessor or in_name == "real":
            return None, idx
        return idx, None
    return None, None


__all__ = ["build"]
