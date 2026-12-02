#!/usr/bin/env python3
# -*- coding:utf-8 -*-
# Copyright (c) Playside. Apache-2.0 License.

import argparse
import os
from loguru import logger

from yolox.exp import get_exp
from yolox.utils import export_coreml, torch_load


def make_parser():
    parser = argparse.ArgumentParser("YOLOX CoreML / ANE export")
    parser.add_argument(
        "--output-name",
        type=str,
        default="yolox.mlpackage",
        help="output .mlpackage path",
    )
    parser.add_argument(
        "--input", default="images", type=str, help="input tensor name"
    )
    parser.add_argument(
        "--output", default="output", type=str, help="output tensor name"
    )
    parser.add_argument(
        "-f",
        "--exp_file",
        default=None,
        type=str,
        help="experiment description file",
    )
    parser.add_argument("-expn", "--experiment-name", type=str, default=None)
    parser.add_argument("-n", "--name", type=str, default=None, help="model name")
    parser.add_argument("-c", "--ckpt", default=None, type=str, help="ckpt path")
    parser.add_argument(
        "--img-size",
        nargs="+",
        type=int,
        default=None,
        help="override input size as H or H W (defaults to exp.test_size)",
    )
    parser.add_argument(
        "--decode_in_inference",
        action="store_true",
        help="bake grid/stride decoding into the exported CoreML graph",
    )
    parser.add_argument(
        "--precision",
        type=str,
        default="fp16",
        choices=["fp16", "fp32"],
        help="CoreML compute precision",
    )
    parser.add_argument(
        "--compute-units",
        type=str,
        default="ALL",
        choices=["ALL", "CPU_AND_NE", "CPU_AND_GPU", "CPU_ONLY"],
        help="CoreML compute units",
    )
    parser.add_argument(
        "--input-scale",
        type=float,
        default=1.0,
        help="multiplicative input scale (1.0 for [0,255] raw inputs, 255.0 for [0,1] inputs)",
    )
    parser.add_argument(
        "--swap-rb",
        action="store_true",
        help="bake RGB->BGR channel swap into the exported graph",
    )
    parser.add_argument(
        "--input-color-format",
        type=str,
        default=None,
        choices=["BGR", "RGB"],
        help="color format metadata label (defaults to RGB with --swap-rb, else BGR)",
    )
    parser.add_argument(
        "--no-fuse",
        action="store_true",
        help="disable Conv+BN fusing before export",
    )
    parser.add_argument(
        "opts",
        help="Modify config options using the command-line",
        default=None,
        nargs=argparse.REMAINDER,
    )
    return parser


@logger.catch(reraise=True)
def main():
    args = make_parser().parse_args()
    logger.info("args value: {}".format(args))
    exp = get_exp(args.exp_file, args.name)
    exp.merge(args.opts)

    if not args.experiment_name:
        args.experiment_name = exp.exp_name

    model = exp.get_model()
    if args.ckpt is None:
        file_name = os.path.join(exp.output_dir, args.experiment_name)
        ckpt_file = os.path.join(file_name, "best_ckpt.pth")
    else:
        ckpt_file = args.ckpt

    ckpt = torch_load(ckpt_file, map_location="cpu")
    if isinstance(ckpt, dict) and "model" in ckpt:
        ckpt = ckpt["model"]
    model.load_state_dict(ckpt, strict=True)
    logger.info("loaded checkpoint done.")

    if args.img_size is None:
        img_size = exp.test_size
    elif len(args.img_size) == 1:
        img_size = (args.img_size[0], args.img_size[0])
    elif len(args.img_size) == 2:
        img_size = (args.img_size[0], args.img_size[1])
    else:
        raise ValueError(f"--img-size expects 1 or 2 ints, got {args.img_size}")

    export_coreml(
        model=model,
        output_path=args.output_name,
        img_size=img_size,
        decode_in_inference=args.decode_in_inference,
        compute_precision=args.precision,
        compute_units=args.compute_units,
        input_name=args.input,
        output_name=args.output,
        input_scale=args.input_scale,
        swap_rb=args.swap_rb,
        input_color_format=args.input_color_format,
        fuse=not args.no_fuse,
    )
    logger.info("generated CoreML model at {}".format(args.output_name))


if __name__ == "__main__":
    main()
