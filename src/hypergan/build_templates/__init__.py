"""Packaged build target templates for ``hypergan build`` (Torch-free)."""
from __future__ import annotations

from importlib.resources import files as resource_files
from pathlib import Path

_PACKAGE_ROOT = Path(__file__).resolve().parent


def read_template_bytes(rel_path: str) -> bytes:
    """Read a packaged build template file as raw bytes, working in both wheels and checkouts."""
    parts = [part for part in rel_path.strip("/").split("/") if part]
    try:
        node = resource_files(__name__)
        for part in parts:
            node = node.joinpath(part)
        return node.read_bytes()
    except Exception:
        fallback = _PACKAGE_ROOT.joinpath(*parts)
        return fallback.read_bytes()


def read_template_text(rel_path: str) -> str:
    """Read a packaged UTF-8 build template file as text."""
    return read_template_bytes(rel_path).decode("utf-8")


__all__ = ["read_template_bytes", "read_template_text"]
