#!/usr/bin/env python3
# -*- coding:utf-8 -*-

import inspect
import re

import torch

_TORCH_VER = [
    int(m.group()) if (m := re.match(r"\d+", x)) else 0
    for x in torch.__version__.split(".")[:2]
]

_TORCH_LOAD_SUPPORTS_WEIGHTS_ONLY = (
    "weights_only" in inspect.signature(torch.load).parameters
)
_AMP_GRAD_SCALER_HAS_DEVICE = (
    hasattr(torch, "amp")
    and hasattr(torch.amp, "GradScaler")
    and "device" in inspect.signature(torch.amp.GradScaler.__init__).parameters
)

__all__ = [
    "meshgrid",
    "torch_load",
    "amp_autocast",
    "make_grad_scaler",
    "format_table",
]


def meshgrid(*tensors):
    if _TORCH_VER >= [1, 10]:
        return torch.meshgrid(*tensors, indexing="ij")
    else:
        return torch.meshgrid(*tensors)


def torch_load(f, map_location=None, weights_only=True, **kwargs):
    """PyTorch 2.x checkpoint loader defaulting to ``weights_only=True``.

    Pass ``weights_only=False`` explicitly only when loading a trusted legacy
    checkpoint that contains non-tensor Python/NumPy objects.
    """
    if _TORCH_LOAD_SUPPORTS_WEIGHTS_ONLY:
        kwargs["weights_only"] = weights_only
    return torch.load(f, map_location=map_location, **kwargs)


def amp_autocast(device_type="cuda", dtype=None, enabled=True):
    """Cross-version PyTorch 2.x autocast wrapper."""
    # Older PyTorch 2.x releases only accept "cuda" or "cpu" as device_type;
    # when autocast is disabled, "cpu" is always valid and avoids RuntimeError.
    if not enabled and device_type not in ("cuda", "cpu"):
        device_type = "cpu"
    if dtype is None:
        return torch.amp.autocast(device_type=device_type, enabled=enabled)
    return torch.amp.autocast(device_type=device_type, dtype=dtype, enabled=enabled)


def make_grad_scaler(device_type="cuda", enabled=True):
    """Cross-version PyTorch 2.x GradScaler factory."""
    if _AMP_GRAD_SCALER_HAS_DEVICE:
        return torch.amp.GradScaler(device_type, enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def format_table(rows, headers=(), tablefmt="pipe", floatfmt=".3f", numalign="left"):
    """Format a table using tabulate if installed, else a clean pipe-table fallback."""
    rows_list = list(rows)
    try:
        from tabulate import tabulate

        return tabulate(
            rows_list,
            headers=headers,
            tablefmt=tablefmt,
            floatfmt=floatfmt,
            numalign=numalign,
        )
    except ImportError:
        pass

    def _fmt(val):
        if val is None:
            return ""
        if isinstance(val, float):
            return format(val, floatfmt)
        return str(val)

    str_rows = [[_fmt(cell) for cell in row] for row in rows_list]
    header_list = [str(h) for h in headers] if headers else []
    num_cols = max(
        len(header_list),
        max((len(r) for r in str_rows), default=0),
    )
    if num_cols == 0:
        return ""

    widths = [0] * num_cols
    if header_list:
        for i, h in enumerate(header_list):
            widths[i] = max(widths[i], len(h))
    for r in str_rows:
        for i, cell in enumerate(r):
            widths[i] = max(widths[i], len(cell))
    widths = [max(w, 3) for w in widths]

    def _render_row(cells):
        padded = [
            (cells[i] if i < len(cells) else "").ljust(widths[i])
            for i in range(num_cols)
        ]
        return "| " + " | ".join(padded) + " |"

    lines = []
    if header_list:
        lines.append(_render_row(header_list))
        lines.append("| " + " | ".join("-" * w for w in widths) + " |")
    for r in str_rows:
        lines.append(_render_row(r))
    return "\n".join(lines)
