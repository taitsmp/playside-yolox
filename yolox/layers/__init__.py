#!/usr/bin/env python3
# -*- coding:utf-8 -*-
# Copyright (c) Megvii Inc. All rights reserved.

import importlib.util

# import torch first to make jit op work without `ImportError of libc10.so`
import torch  # noqa

from .jit_ops import FastCOCOEvalOp, JitOp

if importlib.util.find_spec("yolox.layers.fast_cocoeval") is not None:
    try:
        from .fast_coco_eval_api import COCOeval_opt  # noqa: F401
    except ImportError:
        pass
