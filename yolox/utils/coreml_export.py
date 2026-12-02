#!/usr/bin/env python3
# -*- coding:utf-8 -*-
# Copyright (c) Playside. Apache-2.0 License.
"""CoreML / Apple Neural Engine (ANE) export helper for YOLOX models.

Default input contract matches ``yolox.data.ValTransform(legacy=False)``:
  - Tensor shape: ``(1, 3, H, W)`` float32
  - Pixel range: raw ``[0, 255]`` (``input_scale=1.0``)
  - Channel order: ``BGR`` (``input_color_format="BGR"``, ``swap_rb=False``)

Optional preprocessing baking:
  - If your runtime feeds ``[0, 1]`` float tensors to a standard ``[0, 255]``-trained
    YOLOX checkpoint, pass ``input_scale=255.0`` and ``input_range="[0, 1]"``.
  - If your runtime feeds ``RGB`` tensors to a ``BGR``-trained YOLOX checkpoint,
    pass ``swap_rb=True`` and ``input_color_format="RGB"``.

Default output contract (``decode_in_inference=False``):
  - Single ANE-friendly tensor ``(1, N_anchors, 5 + num_classes)`` containing raw
    ``(tx, ty, tw, th)`` box offsets followed by ``sigmoid(obj)`` and ``sigmoid(cls)``.
  - Set ``decode_in_inference=True`` to bake grid + stride decoding into the model
    so outputs are ``(cx, cy, w, h, obj_prob, cls_probs...)`` in input pixel space.
"""

from copy import deepcopy
from pathlib import Path
from typing import Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn

import yolox
from yolox.utils.model_utils import fuse_model

__all__ = ["export_coreml"]


class _CoreMLYOLOXWrapper(nn.Module):
    """Thin tracing wrapper that optionally bakes input scaling / RGB<->BGR swap."""

    def __init__(
        self,
        model: nn.Module,
        input_scale: float = 1.0,
        swap_rb: bool = False,
    ):
        super().__init__()
        self.model = model
        self.input_scale = float(input_scale)
        self.swap_rb = bool(swap_rb)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.swap_rb:
            x = torch.cat((x[:, 2:3, :, :], x[:, 1:2, :, :], x[:, 0:1, :, :]), dim=1)
        if self.input_scale != 1.0:
            x = x * self.input_scale
        return self.model(x)


def _resolve_img_size(img_size: Union[int, Sequence[int]]) -> Tuple[int, int]:
    if isinstance(img_size, int):
        h, w = img_size, img_size
    elif len(img_size) == 2:
        h, w = int(img_size[0]), int(img_size[1])
    else:
        raise ValueError(f"img_size must be an int or (H, W) pair, got {img_size!r}")
    if h <= 0 or w <= 0 or h % 32 != 0 or w % 32 != 0:
        raise ValueError(f"img_size must be positive multiples of 32, got ({h}, {w})")
    return h, w


def _copy_model_to_cpu_fp32(model: nn.Module) -> nn.Module:
    """Clone ``model`` onto CPU without duplicating tensors on CUDA/accelerator VRAM."""
    memo = {}
    for p in model.parameters():
        if id(p) not in memo:
            memo[id(p)] = nn.Parameter(
                p.detach().to(device="cpu", dtype=torch.float32).clone(),
                requires_grad=False,
            )
    for b in model.buffers():
        if id(b) not in memo:
            target_dtype = torch.float32 if b.is_floating_point() else b.dtype
            memo[id(b)] = b.detach().to(device="cpu", dtype=target_dtype).clone()
    return deepcopy(model, memo).eval()


def export_coreml(
    model: nn.Module,
    output_path: Union[str, Path],
    img_size: Union[int, Sequence[int]] = (640, 640),
    decode_in_inference: bool = False,
    compute_precision: str = "fp16",
    compute_units: str = "ALL",
    input_name: str = "images",
    output_name: str = "output",
    input_scale: float = 1.0,
    swap_rb: bool = False,
    input_color_format: Optional[str] = None,
    input_range: Optional[str] = None,
    fuse: bool = True,
    minimum_deployment_target=None,
):
    """Export a YOLOX ``nn.Module`` to a CoreML ``.mlpackage`` (ML Program).

    The input ``model`` is deep-copied onto CPU before fusing and tracing so the
    caller's model instance is never mutated.

    Args:
        model: YOLOX model instance (with weights already loaded).
        output_path: Destination ``.mlpackage`` path.
        img_size: ``(height, width)`` or square ``int``, multiples of 32.
        decode_in_inference: If ``False`` (default), exports raw head offsets +
            sigmoid scores for clean ANE execution. If ``True``, bakes grid/stride
            box decoding into the graph.
        compute_precision: ``"fp16"`` (default, ANE-friendly) or ``"fp32"``.
        compute_units: One of ``"ALL"``, ``"CPU_AND_NE"``, ``"CPU_AND_GPU"``,
            ``"CPU_ONLY"``.
        input_name: CoreML input tensor name.
        output_name: CoreML output tensor name.
        input_scale: Multiplicative factor applied to input tensor before model
            forward (``1.0`` for raw ``[0, 255]`` YOLOX inputs; ``255.0`` to accept
            ``[0, 1]`` inputs; ``1.0 / 255.0`` for legacy models).
        swap_rb: If ``True``, swaps R and B channels inside the exported graph
            (e.g., to feed RGB tensors to a BGR-trained YOLOX checkpoint).
        input_color_format: Metadata label for caller input order (``"BGR"`` or ``"RGB"``).
        input_range: Metadata label for expected caller pixel range. Defaults to
            ``"[0, 1]"`` if ``input_scale == 255.0``, else ``"[0, 255]"``.
        fuse: Whether to fuse Conv2d + BatchNorm2d layers prior to tracing.
        minimum_deployment_target: Optional ``coremltools.target.*`` enum.
            Defaults to ``ct.target.iOS16``.

    Returns:
        The exported ``coremltools.models.MLModel`` instance.
    """
    try:
        import coremltools as ct
    except ImportError as exc:
        raise ImportError(
            "coremltools is required for CoreML export. "
            "Install with `pip install 'playside-yolox[coreml]'`."
        ) from exc

    h, w = _resolve_img_size(img_size)
    precision_key = compute_precision.lower()
    precision_map = {
        "fp16": ct.precision.FLOAT16,
        "float16": ct.precision.FLOAT16,
        "fp32": ct.precision.FLOAT32,
        "float32": ct.precision.FLOAT32,
    }
    if precision_key not in precision_map:
        raise ValueError(
            f"Unsupported compute_precision '{compute_precision}'; expected 'fp16' or 'fp32'."
        )
    ct_precision = precision_map[precision_key]

    unit_key = compute_units.upper()
    unit_map = {
        "ALL": ct.ComputeUnit.ALL,
        "CPU_AND_NE": ct.ComputeUnit.CPU_AND_NE,
        "CPU_AND_GPU": ct.ComputeUnit.CPU_AND_GPU,
        "CPU_ONLY": ct.ComputeUnit.CPU_ONLY,
    }
    if unit_key not in unit_map:
        raise ValueError(
            f"Unsupported compute_units '{compute_units}'; expected one of {sorted(unit_map)}."
        )
    ct_units = unit_map[unit_key]

    from yolox.models import set_grad_checkpoint
    from yolox.utils.ema import is_parallel

    base_model = model.module if is_parallel(model) else model
    export_model = _copy_model_to_cpu_fp32(base_model)
    set_grad_checkpoint(export_model, False)
    if fuse:
        export_model = fuse_model(export_model)
    if hasattr(export_model, "head"):
        export_model.head.decode_in_inference = bool(decode_in_inference)

    wrapped = _CoreMLYOLOXWrapper(
        export_model,
        input_scale=input_scale,
        swap_rb=swap_rb,
    ).eval()

    dummy_input = torch.zeros(1, 3, h, w, dtype=torch.float32)
    with torch.no_grad():
        traced = torch.jit.trace(wrapped, dummy_input)

    if minimum_deployment_target is None:
        minimum_deployment_target = ct.target.iOS16

    mlmodel = ct.convert(
        traced,
        convert_to="mlprogram",
        inputs=[ct.TensorType(name=input_name, shape=(1, 3, h, w), dtype=np.float32)],
        outputs=[ct.TensorType(name=output_name)],
        compute_precision=ct_precision,
        compute_units=ct_units,
        minimum_deployment_target=minimum_deployment_target,
    )

    resolved_color = (
        input_color_format
        if input_color_format is not None
        else ("RGB" if swap_rb else "BGR")
    )
    resolved_range = input_range
    if resolved_range is None:
        resolved_range = "[0, 1]" if float(input_scale) == 255.0 else "[0, 255]"

    num_classes = getattr(getattr(export_model, "head", None), "num_classes", "")
    strides = getattr(getattr(export_model, "head", None), "strides", [8, 16, 32])
    mlmodel.short_description = (
        f"YOLOX object detector ({h}x{w}, {resolved_color} {resolved_range}, "
        f"decode_in_inference={bool(decode_in_inference)})"
    )
    mlmodel.user_defined_metadata.update(
        {
            "playside_yolox_version": str(yolox.__version__),
            "input_height": str(h),
            "input_width": str(w),
            "num_classes": str(num_classes),
            "strides": ",".join(str(s) for s in strides),
            "decode_in_inference": str(bool(decode_in_inference)),
            "input_color_format": str(resolved_color),
            "input_range": str(resolved_range),
            "input_scale": str(float(input_scale)),
            "swap_rb": str(bool(swap_rb)),
            "compute_precision": precision_key,
        }
    )

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mlmodel.save(str(out_path))
    return mlmodel
