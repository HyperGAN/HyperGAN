"""``--target web`` builder: offline WebGPU/WASM static app and ``hypergan-web.mjs`` SDK."""
from __future__ import annotations

from collections.abc import Mapping
from importlib.resources import files as resource_files
import json
from pathlib import Path
import re
from typing import Any
from urllib.parse import urlparse

from ...build_templates import read_template_bytes
from ..spec import BuildTargetResult, TargetPlugin, register_target
from ._common import (
    escape_html,
    extract_schema_summary,
    finalize_target_result,
    render_template,
    write_target_file,
)

_OFFLINE_255LABS_ASSETS: tuple[str, ...] = (
    "255labs-tokens.css",
    "brand.css",
    "theme.js",
    "logo.png",
    "255labs-lockup.svg",
    "manrope-latin-variable.woff2",
    "ibm-plex-mono-latin-400.woff2",
    "Manrope-OFL.txt",
    "IBM-Plex-Mono-OFL.txt",
    "THIRD_PARTY_LICENSES.txt",
)

_STATIC_WEB_TEMPLATES: tuple[str, ...] = (
    "hypergan-web.mjs",
    "app.mjs",
    "worker.mjs",
    "blit_nchw_to_rgba.wgsl",
    "style.css",
)

_ALLOWED_ORT_EXTS = frozenset({".mjs", ".js", ".wasm", ".json", ".txt", ".md"})


def _read_web_asset(name: str) -> bytes:
    try:
        return resource_files("hypergan.web_assets").joinpath(name).read_bytes()
    except Exception:
        fallback = Path(__file__).resolve().parents[2] / "web_assets" / name
        return fallback.read_bytes()


_SAFE_CSP_HOST_RE = re.compile(r"^[A-Za-z0-9.-]+$")
_SAFE_CSP_IPV6_RE = re.compile(r"^[0-9A-Fa-f:.]+$")


def _validated_csp_origin(remote_endpoint: str) -> str:
    raw = str(remote_endpoint).strip()
    if any(ch in raw for ch in (";", ",", "'", '"', "\\", "\r", "\n", "\t", " ")):
        raise ValueError(f"Unsafe characters in remote_endpoint URL for CSP: {remote_endpoint!r}")
    parsed = urlparse(raw)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"remote_endpoint must use http or https scheme, got {remote_endpoint!r}")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError(f"remote_endpoint must not include userinfo credentials: {remote_endpoint!r}")
    host = parsed.hostname
    if not host:
        raise ValueError(f"remote_endpoint missing hostname: {remote_endpoint!r}")
    if ":" in host:
        if not _SAFE_CSP_IPV6_RE.fullmatch(host):
            raise ValueError(f"Invalid IPv6 host in remote_endpoint: {remote_endpoint!r}")
        host_fmt = f"[{host}]"
    else:
        if not _SAFE_CSP_HOST_RE.fullmatch(host):
            raise ValueError(f"Invalid hostname in remote_endpoint: {remote_endpoint!r}")
        host_fmt = host
    port = parsed.port  # Validates integer port in 0..65535 (raises ValueError otherwise)
    port_fmt = f":{port}" if port is not None else ""
    return f"{parsed.scheme}://{host_fmt}{port_fmt}"


def _build_csp(remote_endpoint: str | None) -> str:
    connect_src = "'self'"
    if remote_endpoint:
        connect_src = f"'self' {_validated_csp_origin(remote_endpoint)}"
    return (
        "default-src 'self'; "
        "script-src 'self' 'wasm-unsafe-eval'; "
        "style-src 'self' 'unsafe-inline'; "
        f"connect-src {connect_src}; "
        "worker-src 'self'; "
        "img-src 'self' blob: data:; "
        "object-src 'none'; "
        "form-action 'self'; "
        "frame-ancestors 'none'"
    )


def _vendor_ort_web_dir(ort_web_dir: Path, staging_dir: Path) -> list[str]:
    src_dir = Path(ort_web_dir)
    if not src_dir.is_dir():
        raise FileNotFoundError(f"--ort-web-dir directory not found: {src_dir}")
    copied: list[str] = []
    has_runtime_file = False
    for entry in sorted(src_dir.iterdir()):
        if entry.name.startswith(".") or entry.is_symlink() or not entry.is_file():
            continue
        suffix = entry.suffix.lower()
        if suffix not in _ALLOWED_ORT_EXTS and not entry.name.upper().startswith("LICENSE"):
            continue
        if suffix in (".mjs", ".js", ".wasm"):
            has_runtime_file = True
        rel_dest = f"targets/web/vendor/ort/{entry.name}"
        write_target_file(staging_dir, rel_dest, entry.read_bytes())
        copied.append(entry.name)
    if not has_runtime_file:
        raise ValueError(
            "--ort-web-dir must contain at least one onnxruntime-web .mjs, .js, or .wasm distribution file"
        )
    return copied


def _build_web_target(ctx: Mapping[str, Any]) -> BuildTargetResult:
    staging_dir = Path(ctx["staging_dir"])
    dest_dir = Path(ctx["dest_dir"])
    info = extract_schema_summary(ctx)

    # 1. Copy self-hosted 255labs v2 offline assets (zero external CDN dependencies).
    for asset_name in _OFFLINE_255LABS_ASSETS:
        write_target_file(staging_dir, f"targets/web/assets/{asset_name}", _read_web_asset(asset_name))

    # 2. Copy static ES modules, WGSL blit shader, and stylesheet.
    for tpl_name in _STATIC_WEB_TEMPLATES:
        write_target_file(staging_dir, f"targets/web/{tpl_name}", read_template_bytes(f"web/{tpl_name}"))

    # 3. Optionally vendor local onnxruntime-web distribution files without leaking host paths.
    ort_web_dir = ctx.get("ort_web_dir")
    vendored_files: list[str] = []
    if ort_web_dir is not None:
        vendored_files = _vendor_ort_web_dir(Path(ort_web_dir), staging_dir)

    config_payload = {
        "format": "hypergan-web-config/1",
        "manifestUrl": "../../manifest.json",
        "ortBaseUrl": "./vendor/ort/",
        "ortVendored": bool(vendored_files),
        "ortFiles": vendored_files,
        "conditionerKind": info["conditioner_kind"],
        "precision": info["precision"],
        "opset": info["opset"],
        "batch": info["batch"],
    }
    write_target_file(
        staging_dir,
        "targets/web/config.json",
        json.dumps(config_payload, indent=2, allow_nan=False) + "\n",
    )

    remote_endpoint = info["conditioner"].get("remote_endpoint")
    csp_policy = _build_csp(remote_endpoint if isinstance(remote_endpoint, str) else None)

    out_summary = (
        f"{info['output_shape']} · {info['output_dtype']} · {info['output_layout']}/{info['output_adapter']}"
    )
    prior_summary = (
        f"{info['prior_kind']} ({info['prior_mode']}, z={info['z_dim']}"
        + (f", N={info['num_particles']}" if info["num_particles"] else "")
        + ")"
    )
    ext_data_note = f" + `{info['primary_onnx_data']}`" if info["primary_onnx_data"] else ""
    ort_vendor_note = (
        f"\n   *(Vendored at build time: {len(vendored_files)} file(s) already present in `targets/web/vendor/ort/`.)*"
        if vendored_files
        else ""
    )

    replacements = {
        "MODEL_NAME": info["name"],
        "MODEL_NAME_HTML": escape_html(info["name"]),
        "CONDITIONER_KIND": info["conditioner_kind"],
        "CONDITIONER_KIND_UPPER": escape_html(info["conditioner_kind"].upper()),
        "PRECISION": escape_html(info["precision"]),
        "OPSET": str(info["opset"]),
        "BATCH": escape_html(info["batch"]),
        "STEP": str(info["step"]),
        "OUT_WIDTH": str(info["out_width"] if info["is_image"] else 256),
        "OUT_HEIGHT": str(info["out_height"] if info["is_image"] else 256),
        "OUTPUT_SUMMARY_HTML": escape_html(out_summary),
        "PRIOR_SUMMARY": prior_summary,
        "PRIOR_SUMMARY_HTML": escape_html(prior_summary),
        "PRIMARY_ONNX": info["primary_onnx"],
        "EXTERNAL_DATA_NOTE": ext_data_note,
        "ORT_VENDOR_NOTE": ort_vendor_note,
        "CSP_POLICY": csp_policy,
    }

    for rendered_name in ("index.html", "_headers", "nginx.conf.snippet", "README.md"):
        rendered = render_template(f"web/{rendered_name}", replacements)
        write_target_file(staging_dir, f"targets/web/{rendered_name}", rendered)

    return finalize_target_result(
        target="web",
        staging_dir=staging_dir,
        dest_dir=dest_dir,
        target_subdir="targets/web",
    )


def register() -> TargetPlugin:
    return register_target(
        TargetPlugin(
            name="web",
            description="Offline WebGPU/WASM static app and standalone hypergan-web.mjs SDK",
            kind="layer",
            default_precision="fp16",
            default_batch="static:1",
            requires_onnx=True,
            builder=_build_web_target,
        ),
        replace=True,
    )


__all__ = ["register"]
