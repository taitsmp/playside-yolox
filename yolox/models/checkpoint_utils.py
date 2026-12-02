#!/usr/bin/env python3
# -*- coding:utf-8 -*-
# Copyright (c) Playside. Apache-2.0 License.

from typing import Any, Callable, Sequence, Union

import torch
import torch.nn as nn
from torch.nn.modules.batchnorm import _BatchNorm
from torch.utils.checkpoint import checkpoint as _grad_checkpoint

__all__ = ["checkpoint_preserve_bn", "set_grad_checkpoint"]


def checkpoint_preserve_bn(
    modules: Union[nn.Module, Sequence[nn.Module]],
    fn: Callable[..., Any],
    *args: torch.Tensor,
) -> Any:
    """Run non-reentrant activation checkpointing without double-updating BatchNorm stats.

    During backward recomputation, snapshots ``running_mean``, ``running_var``,
    and ``num_batches_tracked`` of every ``_BatchNorm`` inside ``modules`` and
    restores them afterward so training outputs, gradients, and BatchNorm
    inference buffers match non-checkpointed execution identically.
    """
    mod_list = (modules,) if isinstance(modules, nn.Module) else tuple(modules)
    recomputing = False

    def _wrapped(*inner_args: torch.Tensor) -> Any:
        nonlocal recomputing
        if not recomputing:
            recomputing = True
            return fn(*inner_args)

        snapshots = []
        seen = set()
        for root in mod_list:
            for mod in root.modules():
                if (
                    isinstance(mod, _BatchNorm)
                    and mod.track_running_stats
                    and id(mod) not in seen
                ):
                    seen.add(id(mod))
                    snapshots.append(
                        (
                            mod,
                            mod.running_mean.clone()
                            if mod.running_mean is not None
                            else None,
                            mod.running_var.clone()
                            if mod.running_var is not None
                            else None,
                            mod.num_batches_tracked.clone()
                            if mod.num_batches_tracked is not None
                            else None,
                        )
                    )
        try:
            return fn(*inner_args)
        finally:
            with torch.no_grad():
                for mod, rm, rv, nbt in snapshots:
                    if rm is not None and mod.running_mean is not None:
                        mod.running_mean.copy_(rm)
                    if rv is not None and mod.running_var is not None:
                        mod.running_var.copy_(rv)
                    if nbt is not None and mod.num_batches_tracked is not None:
                        mod.num_batches_tracked.copy_(nbt)

    return _grad_checkpoint(_wrapped, *args, use_reentrant=False)


def set_grad_checkpoint(model: nn.Module, enabled: bool) -> nn.Module:
    """Enable or disable activation checkpointing on all supporting submodules."""
    flag = bool(enabled)
    for mod in model.modules():
        if hasattr(mod, "grad_checkpoint"):
            mod.grad_checkpoint = flag
    return model
