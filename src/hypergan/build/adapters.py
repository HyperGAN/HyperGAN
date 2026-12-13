"""Optional in-graph output pixel adapters and layout conversion wrappers."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from .spec import LAYOUTS, OUTPUT_ADAPTERS


@dataclass(frozen=True)
class OutputContract:
    """Machine-readable description of the adapted generator output tensor."""

    name: str
    adapter: str
    layout: str
    dtype: str
    value_range: list[float] | None
    shape: list[int | str]


class OutputAdapterModule(nn.Module):
    """Apply optional in-graph pixel range/channel conversion and NCHW->NHWC layout transpose."""

    def __init__(self, *, adapter: str = "none", layout: str = "nchw") -> None:
        super().__init__()
        if adapter not in OUTPUT_ADAPTERS:
            raise ValueError(f"output_adapter must be one of {', '.join(OUTPUT_ADAPTERS)}, got {adapter!r}")
        if layout not in LAYOUTS:
            raise ValueError(f"layout must be one of {', '.join(LAYOUTS)}, got {layout!r}")
        self.adapter = adapter
        self.layout = layout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x
        if self.adapter != "none":
            out = out.to(torch.float32)
            out = out.clamp(-1.0, 1.0).mul(0.5).add(0.5)
            if self.adapter in ("rgba01", "rgba_u8"):
                if out.ndim != 4:
                    raise ValueError(f"output_adapter={self.adapter!r} requires a 4D NCHW image tensor")
                channels = out.shape[1]
                if channels == 1:
                    out = torch.cat((out, out, out), dim=1)
                elif channels == 4:
                    pass
                elif channels != 3:
                    raise ValueError(
                        f"output_adapter={self.adapter!r} expects 1, 3, or 4 channels, got {channels}"
                    )
                if out.shape[1] == 3:
                    alpha = torch.ones_like(out[:, :1, :, :])
                    out = torch.cat((out, alpha), dim=1)
            if self.adapter == "rgba_u8":
                out = out.mul(255.0).round().clamp(0.0, 255.0).to(torch.uint8)
        if self.layout == "nhwc":
            if out.ndim != 4:
                raise ValueError(f"layout='nhwc' requires a 4D image tensor, got rank {out.ndim}")
            out = out.permute(0, 2, 3, 1).contiguous()
        return out


def validate_adapter_for_sample(sample_output: torch.Tensor, *, adapter: str, layout: str) -> None:
    """Validate that ``adapter`` and ``layout`` are compatible with the generator output tensor."""
    if adapter not in OUTPUT_ADAPTERS:
        raise ValueError(f"output_adapter must be one of {', '.join(OUTPUT_ADAPTERS)}, got {adapter!r}")
    if layout not in LAYOUTS:
        raise ValueError(f"layout must be one of {', '.join(LAYOUTS)}, got {layout!r}")
    if adapter != "none":
        if sample_output.ndim != 4:
            raise ValueError(
                f"output_adapter={adapter!r} requires a 4D [B, C, H, W] image output, "
                f"got shape {list(sample_output.shape)}"
            )
        channels = int(sample_output.shape[1])
        if adapter == "rgb01" and channels not in (1, 3):
            raise ValueError(f"output_adapter='rgb01' expects 1 or 3 channels, got {channels}")
        if adapter in ("rgba01", "rgba_u8") and channels not in (1, 3, 4):
            raise ValueError(f"output_adapter={adapter!r} expects 1, 3, or 4 channels, got {channels}")
    if layout == "nhwc" and sample_output.ndim != 4:
        raise ValueError(
            f"layout='nhwc' requires a 4D [B, C, H, W] image output, got shape {list(sample_output.shape)}"
        )


def describe_output_contract(
    sample_output: torch.Tensor,
    *,
    name: str = "output",
    adapter: str = "none",
    layout: str = "nchw",
    dynamic_batch: bool = True,
    natural_range: list[float] | None = None,
) -> OutputContract:
    """Compute the exact post-adapter output shape, dtype, range, and layout."""
    validate_adapter_for_sample(sample_output, adapter=adapter, layout=layout)
    with torch.inference_mode():
        adapted = OutputAdapterModule(adapter=adapter, layout=layout)(sample_output[:1])
    shape: list[int | str] = ["B" if dynamic_batch else int(adapted.shape[0]), *(int(d) for d in adapted.shape[1:])]
    dtype_str = str(adapted.dtype).replace("torch.", "")
    if adapter == "rgb01" or adapter == "rgba01":
        val_range: list[float] | None = [0.0, 1.0]
    elif adapter == "rgba_u8":
        val_range = [0.0, 255.0]
    else:
        val_range = list(natural_range) if natural_range is not None else None
    return OutputContract(
        name=name,
        adapter=adapter,
        layout=layout if adapted.ndim == 4 else "flat",
        dtype=dtype_str,
        value_range=val_range,
        shape=shape,
    )


def adapt_reference_tensor(tensor: torch.Tensor, *, adapter: str = "none", layout: str = "nchw") -> torch.Tensor:
    """Apply the same adapter/layout transformation to an eager reference tensor for parity checks."""
    if adapter == "none" and layout == "nchw":
        return tensor
    with torch.inference_mode():
        return OutputAdapterModule(adapter=adapter, layout=layout)(tensor)


def output_contract_to_dict(contract: OutputContract) -> dict[str, Any]:
    return {
        "name": contract.name,
        "shape": list(contract.shape),
        "dtype": contract.dtype,
        "layout": contract.layout,
        "adapter": contract.adapter,
        "range": contract.value_range,
    }


__all__ = [
    "OutputAdapterModule",
    "OutputContract",
    "adapt_reference_tensor",
    "describe_output_contract",
    "output_contract_to_dict",
    "validate_adapter_for_sample",
]
