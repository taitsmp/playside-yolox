#!/usr/bin/env python3
# -*- coding:utf-8 -*-
"""Comprehensive test suite for playside-yolox modernization."""

import hashlib
import json
import os
import sys
import tempfile
import urllib.request
from copy import deepcopy
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from yolox.core import Trainer, launch
from yolox.data import COCODataset, MosaicDetection, TrainTransform, ValTransform
from yolox.evaluators import COCOEvaluator
from yolox.exp import Exp, get_exp
from yolox.models import (
    CSPDarknet,
    YOLOPAFPN,
    YOLOX,
    YOLOXHead,
    checkpoint_utils,
    set_grad_checkpoint,
)
from yolox.tools.train import make_parser
from yolox.utils import (
    format_table,
    get_model_info,
    postprocess,
    torch_load,
    wait_for_the_master,
)


def _create_synthetic_coco_dir(root: Path, num_images: int = 4, img_hw=(128, 160)):
    """Create a minimal valid COCO dataset directory on disk for offline tests."""
    h, w = img_hw
    ann_dir = root / "annotations"
    train_dir = root / "train2017"
    val_dir = root / "val2017"
    ann_dir.mkdir(parents=True, exist_ok=True)
    train_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)
    images = []
    annotations = []
    ann_id = 1
    for img_id in range(1, num_images + 1):
        fname = f"{img_id:012d}.jpg"
        img = rng.integers(0, 255, size=(h, w, 3), dtype=np.uint8)
        # Draw a crisp bright rectangle so boxes correspond to visible content
        cv2.rectangle(img, (20, 20), (80, 90), (200, 100, 50), -1)
        cv2.imwrite(str(train_dir / fname), img)
        cv2.imwrite(str(val_dir / fname), img)
        images.append(
            {
                "id": img_id,
                "file_name": fname,
                "width": w,
                "height": h,
            }
        )
        annotations.append(
            {
                "id": ann_id,
                "image_id": img_id,
                "category_id": 1 if img_id % 2 == 1 else 2,
                "bbox": [20.0, 20.0, 60.0, 70.0],
                "area": 60.0 * 70.0,
                "iscrowd": 0,
                "segmentation": [],
            }
        )
        ann_id += 1

    coco_payload = {
        "images": images,
        "annotations": annotations,
        "categories": [
            {"id": 1, "name": "qb"},
            {"id": 2, "name": "center"},
        ],
    }
    for split_file in ("instances_train2017.json", "instances_val2017.json"):
        with open(ann_dir / split_file, "w") as f:
            json.dump(coco_payload, f)
    return root


# ---------------------------------------------------------------------------
# 1. Drop-in API compatibility & optional dependency guards
# ---------------------------------------------------------------------------


def test_dropin_api_imports_and_exp_merge():
    from yolox.core.trainer import Trainer as TrainerCls
    from yolox.tools.eval import make_parser as eval_make_parser
    from yolox.tools.export_coreml import make_parser as coreml_make_parser
    from yolox.tools.train import main as train_main

    assert TrainerCls is Trainer
    assert callable(launch)
    assert callable(postprocess)
    assert callable(wait_for_the_master)
    assert callable(train_main)
    assert callable(eval_make_parser)
    assert callable(coreml_make_parser)

    exp = get_exp(exp_name="yolox-s")
    assert isinstance(exp, Exp)
    assert exp.amp_dtype == "fp16"
    assert exp.grad_accumulate == 1
    assert exp.grad_checkpoint is False

    # Verify merge handles tuples, ints, floats, and bools (Python 3.11+ safe)
    exp.merge(
        [
            "input_size",
            "(320, 320)",
            "max_epoch",
            "5",
            "grad_checkpoint",
            "True",
            "ema",
            "False",
            "amp_dtype",
            "bf16",
            "grad_accumulate",
            "4",
        ]
    )
    assert exp.input_size == (320, 320)
    assert exp.max_epoch == 5
    assert exp.grad_checkpoint is True
    assert exp.ema is False
    assert exp.amp_dtype == "bf16"
    assert exp.grad_accumulate == 4


def test_optional_deps_fallback(monkeypatch):
    # Ensure format_table and get_model_info work without tabulate or thop
    monkeypatch.setitem(sys.modules, "tabulate", None)
    monkeypatch.setitem(sys.modules, "thop", None)

    table = format_table([("qb", 51.234), ("center", 48.9)], headers=["class", "AP"])
    assert "| class" in table
    assert "| qb" in table
    assert "51.234" in table

    exp = get_exp(exp_name="yolox-nano")
    assert "num_classes" in repr(exp)
    model = exp.get_model()
    info = get_model_info(model, (320, 320))
    assert "Params:" in info


def test_train_parser_modern_flags():
    parser = make_parser()
    args = parser.parse_args(
        [
            "-n",
            "yolox-s",
            "-b",
            "8",
            "--fp16",
            "--amp-dtype",
            "bf16",
            "--accumulate",
            "4",
            "--grad-checkpoint",
            "--logger",
            "none",
        ]
    )
    assert args.fp16 is True
    assert args.amp_dtype == "bf16"
    assert args.accumulate == 4
    assert args.grad_checkpoint is True
    assert args.logger == "none"


# ---------------------------------------------------------------------------
# 2. Weight-key compatibility & official Megvii checkpoint strict=True load
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("variant", ["yolox-s", "yolox-m", "yolox-nano"])
def test_state_dict_keys_identical_with_grad_checkpoint(variant):
    exp_off = get_exp(exp_name=variant)
    exp_off.grad_checkpoint = False
    model_off = exp_off.get_model()

    exp_on = get_exp(exp_name=variant)
    exp_on.grad_checkpoint = True
    model_on = exp_on.get_model()

    sd_off = model_off.state_dict()
    sd_on = model_on.state_dict()
    assert list(sd_off.keys()) == list(sd_on.keys())
    for k in sd_off:
        assert sd_off[k].shape == sd_on[k].shape
        assert sd_off[k].dtype == sd_on[k].dtype

    # Cross-loading must succeed with strict=True
    model_on.load_state_dict(sd_off, strict=True)
    model_off.load_state_dict(sd_on, strict=True)


_OFFICIAL_YOLOX_S_URL = (
    "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.pth"
)
_OFFICIAL_YOLOX_S_SHA256 = (
    "f55ded7181e1b0c13285c56e7790b8f0e8f8db590fe4edb37f0b7f345c913a30"
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test_official_megvii_yolox_s_strict_load():
    cache_dir = Path.home() / ".cache" / "playside-yolox-tests"
    cache_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = cache_dir / "yolox_s.pth"

    if ckpt_path.exists() and _sha256_file(ckpt_path) != _OFFICIAL_YOLOX_S_SHA256:
        ckpt_path.unlink()

    if not ckpt_path.exists():
        fd, tmp_name = tempfile.mkstemp(prefix="yolox_s_", suffix=".part", dir=str(cache_dir))
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            urllib.request.urlretrieve(_OFFICIAL_YOLOX_S_URL, str(tmp_path))
            digest = _sha256_file(tmp_path)
            assert digest == _OFFICIAL_YOLOX_S_SHA256, (
                f"Downloaded yolox_s.pth SHA-256 mismatch: {digest}"
            )
            os.replace(tmp_path, ckpt_path)
        except AssertionError:
            tmp_path.unlink(missing_ok=True)
            raise
        except Exception as exc:
            tmp_path.unlink(missing_ok=True)
            pytest.skip(f"Offline or unable to download official yolox_s.pth: {exc}")

    assert _sha256_file(ckpt_path) == _OFFICIAL_YOLOX_S_SHA256

    # Must load safely with weights_only=True default!
    ckpt = torch_load(str(ckpt_path), map_location="cpu")
    state_dict = ckpt["model"] if "model" in ckpt else ckpt

    exp = get_exp(exp_name="yolox-s")
    model = exp.get_model()
    incompatible = model.load_state_dict(state_dict, strict=True)
    assert len(incompatible.missing_keys) == 0
    assert len(incompatible.unexpected_keys) == 0

    model.eval()
    x = torch.zeros(1, 3, 320, 320, dtype=torch.float32)
    with torch.no_grad():
        out_decoded = model(x)
        model.head.decode_in_inference = False
        out_raw = model(x)

    expected_anchors = (320 // 8) ** 2 + (320 // 16) ** 2 + (320 // 32) ** 2
    assert out_decoded.shape == (1, expected_anchors, 85)
    assert out_raw.shape == (1, expected_anchors, 85)
    assert torch.isfinite(out_decoded).all()
    assert torch.isfinite(out_raw).all()


def test_torch_load_handles_legacy_numpy_scalar_metadata(tmp_path):
    """Legacy YOLOX checkpoints saved np.float64 APs (NumPy 1.x & 2.x); load safely."""
    exp = get_exp(exp_name="yolox-nano")
    exp.num_classes = 2
    model = exp.get_model().cpu()
    ckpt_path = tmp_path / "legacy_ckpt.pth"
    torch.save(
        {
            "start_epoch": 3,
            "model": model.state_dict(),
            "best_ap": np.float64(0.456),
            "curr_ap": np.float32(0.412),
        },
        ckpt_path,
    )
    loaded = torch_load(str(ckpt_path), map_location="cpu")
    assert float(loaded["best_ap"]) == pytest.approx(0.456)
    assert float(loaded["curr_ap"]) == pytest.approx(0.412, rel=1e-5)
    fresh = get_exp(exp_name="yolox-nano")
    fresh.num_classes = 2
    fresh.get_model().load_state_dict(loaded["model"], strict=True)

    # Also verify a real NumPy 1.x checkpoint ("numpy.core.multiarray.scalar") loads under NumPy 2
    import zipfile

    np1_ckpt = tmp_path / "np1_legacy.pth"
    with zipfile.ZipFile(ckpt_path, "r") as zin, zipfile.ZipFile(np1_ckpt, "w") as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename.endswith("data.pkl"):
                data = data.replace(b"numpy._core.multiarray", b"numpy.core.multiarray")
                assert b"numpy.core.multiarray" in data
            zout.writestr(item, data)

    loaded_np1 = torch_load(str(np1_ckpt), map_location="cpu")
    assert float(loaded_np1["best_ap"]) == pytest.approx(0.456)
    assert float(loaded_np1["curr_ap"]) == pytest.approx(0.412, rel=1e-5)
    fresh.get_model().load_state_dict(loaded_np1["model"], strict=True)

    # Caller's pre-registered safe_globals must remain intact after torch_load
    if hasattr(torch.serialization, "add_safe_globals") and hasattr(
        torch.serialization, "get_safe_globals"
    ):
        before = list(torch.serialization.get_safe_globals())
        torch.serialization.add_safe_globals([np.dtype])
        try:
            _ = torch_load(str(ckpt_path), map_location="cpu")
            assert np.dtype in torch.serialization.get_safe_globals()
        finally:
            if np.dtype not in before and hasattr(
                torch.serialization, "clear_safe_globals"
            ):
                torch.serialization.clear_safe_globals()
                if before:
                    torch.serialization.add_safe_globals(before)


def test_trainer_rejects_cpu_fp16(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    exp = get_exp(exp_name="yolox-nano")
    exp.output_dir = str(tmp_path / "out")
    args = make_parser().parse_args(["-n", "yolox-nano", "--fp16", "--logger", "none"])
    args.experiment_name = "cpu_fp16_err"
    with pytest.raises(ValueError, match="bf16"):
        Trainer(exp, args)


def test_decode_outputs_honors_explicit_dtype():
    exp = get_exp(exp_name="yolox-nano")
    exp.num_classes = 2
    model = exp.get_model().cpu().eval()
    model.head.decode_in_inference = False

    with torch.no_grad():
        raw_fp32 = model(torch.zeros(1, 3, 128, 128, dtype=torch.float32))
        raw_fp16 = raw_fp32.half()
        # fp16 -> fp32 (torch.dtype, legacy string, and legacy tensor class)
        dec_as_fp32 = model.head.decode_outputs(raw_fp16, dtype=torch.float32)
        dec_as_str = model.head.decode_outputs(raw_fp16, dtype="torch.FloatTensor")
        dec_as_cls = model.head.decode_outputs(raw_fp16, dtype=torch.FloatTensor)
        # fp32 -> fp16 (torch.dtype and legacy tensor class)
        dec_as_fp16 = model.head.decode_outputs(raw_fp32, dtype=torch.float16)
        dec_as_half_cls = model.head.decode_outputs(raw_fp32, dtype=torch.HalfTensor)
        dec_default = model.head.decode_outputs(raw_fp16)

    assert dec_as_fp32.dtype == torch.float32
    assert dec_as_str.dtype == torch.float32
    assert dec_as_cls.dtype == torch.float32
    assert dec_as_fp16.dtype == torch.float16
    assert dec_as_half_cls.dtype == torch.float16
    assert dec_default.dtype == torch.float16


def test_bf16_training_keeps_anchor_grids_in_fp32():
    """Wide inputs (>=1024px) must keep head grids in fp32 under bf16 autocast."""
    exp = get_exp(exp_name="yolox-nano")
    exp.num_classes = 2
    model = exp.get_model().cpu().train()
    x = torch.randn(1, 3, 128, 1056, dtype=torch.float32)
    targets = torch.zeros(1, 3, 5, dtype=torch.float32)
    targets[0, 0] = torch.tensor([0.0, 1036.0, 64.0, 24.0, 24.0])
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        out = model(x, targets)
    assert out["total_loss"].dtype == torch.float32
    assert torch.isfinite(out["total_loss"])
    assert model.head.grids[0].dtype == torch.float32


def test_mlflow_logger_does_not_require_packaging_at_import(monkeypatch):
    import importlib
    import yolox.utils.mlflow_logger as mlf

    monkeypatch.setitem(sys.modules, "packaging", None)
    monkeypatch.setitem(sys.modules, "packaging.version", None)
    reloaded = importlib.reload(mlf)
    assert hasattr(reloaded, "MlflowLogger")


def test_meter_buffer_defers_tensor_conversion():
    from yolox.utils import MeterBuffer

    meter = MeterBuffer(window_size=4)
    t1 = torch.tensor(2.0, dtype=torch.bfloat16)
    t2 = torch.tensor(4.0, dtype=torch.bfloat16)
    meter.update(loss=t1)
    meter.update(loss=t2)
    # Stored detached tensors until read
    assert isinstance(meter["loss"]._deque[-1], torch.Tensor)
    assert pytest.approx(meter["loss"].latest, rel=1e-3) == 4.0
    assert pytest.approx(meter["loss"].avg, rel=1e-3) == 3.0
    assert pytest.approx(meter["loss"].global_avg, rel=1e-3) == 3.0


# ---------------------------------------------------------------------------
# 3. Activation checkpointing forward, gradient, and BatchNorm stats parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("variant", ["yolox-s", "yolox-nano"])
def test_grad_checkpoint_exact_forward_grad_and_bn_parity(variant, monkeypatch):
    torch.manual_seed(0)
    exp = get_exp(exp_name=variant)
    exp.num_classes = 3
    model_off = exp.get_model().train()
    model_on = deepcopy(model_off).train()
    set_grad_checkpoint(model_on, True)

    assert model_on.backbone.grad_checkpoint is True
    assert model_on.backbone.backbone.grad_checkpoint is True

    # Spy on checkpoint invocations to prove checkpointing actually runs
    calls = []
    orig_ckpt = checkpoint_utils._grad_checkpoint

    def _spy_ckpt(*args, **kwargs):
        calls.append(True)
        return orig_ckpt(*args, **kwargs)

    monkeypatch.setattr(checkpoint_utils, "_grad_checkpoint", _spy_ckpt)

    x = torch.randn(2, 3, 128, 128, dtype=torch.float32)
    targets = torch.zeros(2, 5, 5, dtype=torch.float32)
    targets[0, 0] = torch.tensor([0.0, 64.0, 64.0, 40.0, 40.0])
    targets[1, 0] = torch.tensor([2.0, 50.0, 70.0, 30.0, 50.0])

    # Run non-checkpointed baseline
    out_off = model_off(x, targets)
    out_off["total_loss"].backward()
    assert len(calls) == 0

    # Run checkpointed model
    out_on = model_on(x, targets)
    out_on["total_loss"].backward()
    assert len(calls) == 8  # 4 in CSPDarknet + 4 in YOLOPAFPN

    # Forward loss parity
    for k in ("total_loss", "iou_loss", "conf_loss", "cls_loss"):
        assert torch.allclose(out_off[k].detach(), out_on[k].detach(), atol=1e-5, rtol=1e-5), k

    # Parameter gradient parity
    for (name, p_off), (_, p_on) in zip(
        model_off.named_parameters(), model_on.named_parameters()
    ):
        assert p_off.grad is not None and p_on.grad is not None, name
        assert torch.allclose(p_off.grad, p_on.grad, atol=1e-4, rtol=1e-4), (
            f"Grad mismatch in {name}: max diff={(p_off.grad - p_on.grad).abs().max().item()}"
        )

    # BatchNorm running stats MUST match identically (zero double-update!)
    for (name, b_off), (_, b_on) in zip(
        model_off.named_buffers(), model_on.named_buffers()
    ):
        assert torch.equal(b_off, b_on) if not b_off.is_floating_point() else torch.allclose(
            b_off, b_on, atol=1e-6, rtol=1e-6
        ), f"BN buffer mismatch in {name}"

    # Eval mode must NEVER invoke checkpointing
    calls.clear()
    model_on.eval()
    with torch.no_grad():
        eval_off = model_off.eval()(x)
        eval_on = model_on(x)
    assert len(calls) == 0
    assert torch.allclose(eval_off, eval_on, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# 4. NumPy 2.x data transforms & MosaicDetection
# ---------------------------------------------------------------------------


def test_numpy2_transforms_and_mosaic(tmp_path):
    dataset_root = _create_synthetic_coco_dir(tmp_path, num_images=4, img_hw=(128, 160))

    img = np.random.default_rng(0).integers(0, 255, size=(120, 160, 3), dtype=np.uint8)
    vt_std = ValTransform(legacy=False)
    out_std, _ = vt_std(img, None, (128, 128))
    assert out_std.shape == (3, 128, 128)
    assert out_std.dtype == np.float32

    vt_leg = ValTransform(legacy=True)
    out_leg, _ = vt_leg(img, None, (128, 128))
    assert out_leg.shape == (3, 128, 128)
    assert out_leg.dtype == np.float32

    tt = TrainTransform(max_labels=10, flip_prob=0.5, hsv_prob=1.0)
    boxes = np.array([[10.0, 15.0, 60.0, 80.0, 1.0]], dtype=np.float32)
    out_t, lbl_t = tt(img.copy(), boxes, (128, 128))
    assert out_t.shape == (3, 128, 128)
    assert out_t.dtype == np.float32
    assert lbl_t.shape == (10, 5)
    assert lbl_t.dtype == np.float32

    # Empty targets case
    out_empty, lbl_empty = tt(img.copy(), np.zeros((0, 5), dtype=np.float32), (128, 128))
    assert out_empty.shape == (3, 128, 128)
    assert (lbl_empty == 0).all()

    coco_ds = COCODataset(
        data_dir=str(dataset_root),
        json_file="instances_train2017.json",
        name="train2017",
        img_size=(128, 128),
        preproc=TrainTransform(max_labels=20, flip_prob=0.5, hsv_prob=1.0),
    )
    mosaic_ds = MosaicDetection(
        dataset=coco_ds,
        mosaic=True,
        img_size=(128, 128),
        preproc=TrainTransform(max_labels=20, flip_prob=0.5, hsv_prob=1.0),
        enable_mixup=True,
        mosaic_prob=1.0,
        mixup_prob=1.0,
    )
    m_img, m_lbl, _, _ = mosaic_ds[(True, 0)]
    assert m_img.shape == (3, 128, 128)
    assert m_lbl.shape == (20, 5)
    nom_img, nom_lbl, _, _ = mosaic_ds[(False, 0)]
    assert nom_img.shape == (3, 128, 128)
    assert nom_lbl.shape == (20, 5)


# ---------------------------------------------------------------------------
# 5. COCOEvaluator pure pycocotools fallback (zero C++ compile)
# ---------------------------------------------------------------------------


def test_coco_evaluator_pycocotools_fallback(tmp_path):
    dataset_root = _create_synthetic_coco_dir(tmp_path, num_images=2, img_hw=(128, 128))
    val_ds = COCODataset(
        data_dir=str(dataset_root),
        json_file="instances_val2017.json",
        name="val2017",
        img_size=(128, 128),
        preproc=ValTransform(legacy=False),
    )
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=2, shuffle=False, num_workers=0)
    evaluator = COCOEvaluator(
        dataloader=val_loader,
        img_size=(128, 128),
        confthre=0.001,
        nmsthre=0.65,
        num_classes=2,
    )

    exp = get_exp(exp_name="yolox-nano")
    exp.num_classes = 2
    model = exp.get_model().cpu().eval()

    (ap50_95, ap50, summary), outputs = evaluator.evaluate(
        model, distributed=False, half=False, return_outputs=True
    )
    assert isinstance(ap50_95, (int, float, np.floating))
    assert isinstance(ap50, (int, float, np.floating))
    assert "Average forward time" in summary
    assert isinstance(outputs, dict)

    # Also explicitly test evaluate_prediction with a known-good detection -> AP > 0
    stats = torch.tensor([0.01, 0.001, 2.0])
    perfect_dets = [
        {
            "image_id": 1,
            "category_id": 1,
            "bbox": [20.0, 20.0, 60.0, 70.0],
            "score": 0.99,
            "segmentation": [],
        },
        {
            "image_id": 2,
            "category_id": 2,
            "bbox": [20.0, 20.0, 60.0, 70.0],
            "score": 0.99,
            "segmentation": [],
        },
    ]
    ap_all, ap_50, det_summary = evaluator.evaluate_prediction(perfect_dets, stats)
    assert ap_all > 0.99
    assert ap_50 > 0.99
    assert "per class AP:" in det_summary
    assert "qb" in det_summary
    assert "center" in det_summary


# ---------------------------------------------------------------------------
# 6. Gradient accumulation equivalence & Trainer smoke (bf16 + accum + ckpt)
# ---------------------------------------------------------------------------


def test_grad_accumulate_equivalence_and_remainder_flush(tmp_path):
    """Verify grad_accumulate=2 matches exact averaged gradients and flushes remainders."""
    torch.manual_seed(123)
    exp_ref = get_exp(exp_name="yolox-nano")
    exp_ref.num_classes = 2
    model_ref = exp_ref.get_model().train()

    # Create 3 deterministic micro-batches (so accum=2 has window [0,1] + remainder [2])
    batches = []
    for i in range(3):
        x = torch.randn(2, 3, 128, 128, dtype=torch.float32)
        t = torch.zeros(2, 5, 5, dtype=torch.float32)
        t[0, 0] = torch.tensor([float(i % 2), 60.0, 60.0, 40.0, 40.0])
        t[1, 0] = torch.tensor([float((i + 1) % 2), 48.0, 72.0, 32.0, 36.0])
        batches.append((x, t))

    # Compute exact reference grads for window [0, 1]: (g0 + g1) / 2
    model_ref.zero_grad()
    (model_ref(*batches[0])["total_loss"] / 2.0).backward()
    (model_ref(*batches[1])["total_loss"] / 2.0).backward()
    ref_grads = {k: p.grad.clone() for k, p in model_ref.named_parameters()}

    # Now drive a real Trainer with grad_accumulate=2 on the exact same batches
    class _FakePrefetcher:
        def __init__(self, items):
            self._iter = iter(items)

        def next(self):
            return next(self._iter)

    exp_acc = get_exp(exp_name="yolox-nano")
    exp_acc.num_classes = 2
    exp_acc.input_size = (128, 128)
    exp_acc.test_size = (128, 128)
    exp_acc.max_epoch = 1
    exp_acc.warmup_epochs = 0
    exp_acc.no_aug_epochs = 0
    exp_acc.print_interval = 10
    exp_acc.output_dir = str(tmp_path / "out")
    exp_acc.grad_accumulate = 2
    exp_acc.ema = True

    args = make_parser().parse_args(
        ["-n", "yolox-nano", "-b", "2", "--accumulate", "2", "--logger", "none"]
    )
    args.experiment_name = "accum_test"

    trainer = Trainer(exp_acc, args)
    trainer.device = "cpu"
    trainer.device_type = "cpu"
    trainer.data_type = torch.float32
    trainer.target_dtype = torch.float32
    trainer.model = deepcopy(exp_ref.get_model()).train()
    # Copy initial weights from before model_ref ran (re-init identically)
    torch.manual_seed(123)
    exp_fresh = get_exp(exp_name="yolox-nano")
    exp_fresh.num_classes = 2
    fresh = exp_fresh.get_model().train()
    trainer.model.load_state_dict(fresh.state_dict(), strict=True)
    exp_acc.model = trainer.model
    trainer.optimizer = exp_acc.get_optimizer(batch_size=4)
    trainer.max_iter = 3
    trainer.epoch = 0
    trainer.lr_scheduler = exp_acc.get_lr_scheduler(0.01, trainer.max_iter)
    trainer._current_lr = trainer.optimizer.param_groups[0]["lr"]
    from yolox.utils import ModelEMA

    trainer.ema_model = ModelEMA(trainer.model, 0.9998)
    trainer.prefetcher = _FakePrefetcher(batches)

    # Spy on optimizer.step to verify exact step counts & grads right before step 1
    step_count = 0
    captured_step1_grads = {}
    orig_step = trainer.optimizer.step

    def _spy_step(*s_args, **s_kwargs):
        nonlocal step_count
        step_count += 1
        if step_count == 1:
            for k, p in trainer.model.named_parameters():
                captured_step1_grads[k] = p.grad.clone()
        return orig_step(*s_args, **s_kwargs)

    trainer.optimizer.step = _spy_step

    # Iter 0: accumulate only (no step, no EMA update)
    trainer.iter = 0
    trainer.train_one_iter()
    assert step_count == 0
    assert trainer.ema_model.updates == 0
    assert trainer._accum_count == 1

    # Iter 1: step 1 fires with exact (g0 + g1) / 2!
    trainer.iter = 1
    trainer.train_one_iter()
    assert step_count == 1
    assert trainer.ema_model.updates == 1
    assert trainer._accum_count == 0
    for k, g_ref in ref_grads.items():
        assert torch.allclose(captured_step1_grads[k], g_ref, atol=1e-5, rtol=1e-5), k

    # Iter 2 (final iter of epoch, remainder of 1): flushes cleanly with divisor 1!
    trainer.iter = 2
    trainer.train_one_iter()
    assert step_count == 2
    assert trainer.ema_model.updates == 2
    assert trainer._accum_count == 0


def test_trainer_end_to_end_bf16_accum_grad_checkpoint_smoke(tmp_path, monkeypatch):
    """End-to-end 1-epoch synthetic training smoke with bf16 + accumulate=2 + grad_checkpoint."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    dataset_root = _create_synthetic_coco_dir(tmp_path / "coco", num_images=4, img_hw=(128, 128))

    class _SmokeExp(Exp):
        def __init__(self):
            super().__init__()
            self.depth = 0.33
            self.width = 0.25
            self.num_classes = 2
            self.data_dir = str(dataset_root)
            self.input_size = (128, 128)
            self.test_size = (128, 128)
            self.multiscale_range = 0
            self.data_num_workers = 0
            self.max_epoch = 1
            self.warmup_epochs = 0
            self.no_aug_epochs = 0
            self.eval_interval = 1
            self.print_interval = 1
            self.save_history_ckpt = False
            self.output_dir = str(tmp_path / "outputs")
            self.exp_name = "smoke_bf16"

    exp = _SmokeExp()
    args = make_parser().parse_args(
        [
            "-b",
            "2",
            "--amp-dtype",
            "bf16",
            "--accumulate",
            "2",
            "--grad-checkpoint",
            "--logger",
            "none",
        ]
    )
    args.experiment_name = exp.exp_name

    trainer = Trainer(exp, args)
    assert trainer.amp_training is True
    assert trainer.amp_dtype == torch.bfloat16
    assert trainer.use_grad_scaler is False
    assert trainer.scaler.is_enabled() is False
    assert trainer.target_dtype == torch.float32
    assert trainer.grad_accumulate == 2
    assert trainer.grad_checkpoint is True

    trainer.train()

    latest_ckpt = Path(trainer.file_name) / "latest_ckpt.pth"
    assert latest_ckpt.exists()
    loaded = torch_load(str(latest_ckpt), map_location="cpu")
    assert "model" in loaded
    fresh_model = _SmokeExp().get_model()
    fresh_model.load_state_dict(loaded["model"], strict=True)


# ---------------------------------------------------------------------------
# 7. CoreML / ANE export + numerical parity (macOS with coremltools)
# ---------------------------------------------------------------------------


def test_coreml_export_and_numerical_parity(tmp_path):
    ct = pytest.importorskip("coremltools")
    from yolox.utils import export_coreml

    torch.manual_seed(7)
    exp = get_exp(exp_name="yolox-nano")
    exp.num_classes = 2
    model = exp.get_model().cpu().eval()

    # 1) Default ANE-friendly raw output (decode_in_inference=False), rectangular (128, 192)
    pkg_raw = tmp_path / "yolox_nano_raw.mlpackage"
    ml_raw = export_coreml(
        model,
        output_path=pkg_raw,
        img_size=(128, 192),
        decode_in_inference=False,
        compute_precision="fp16",
        compute_units="ALL",
    )
    assert pkg_raw.exists()
    meta = dict(ml_raw.user_defined_metadata)
    assert meta["input_height"] == "128"
    assert meta["input_width"] == "192"
    assert meta["num_classes"] == "2"
    assert meta["decode_in_inference"] == "False"
    assert meta["input_color_format"] == "BGR"
    assert meta["input_range"] == "[0, 255]"

    # Original model must NOT have been mutated by export_coreml
    assert model.head.decode_in_inference is True

    # 2) Decoded output with baked [0,1] RGB -> [0,255] BGR preprocessing in FP32
    #    (input_color_format omitted to verify auto-derivation to "RGB" when swap_rb=True)
    pkg_dec = tmp_path / "yolox_nano_dec_rgb.mlpackage"
    ml_dec = export_coreml(
        model,
        output_path=pkg_dec,
        img_size=(128, 128),
        decode_in_inference=True,
        compute_precision="fp32",
        compute_units="CPU_ONLY",
        input_scale=255.0,
        swap_rb=True,
    )
    assert pkg_dec.exists()
    meta_dec = dict(ml_dec.user_defined_metadata)
    assert meta_dec["decode_in_inference"] == "True"
    assert meta_dec["input_color_format"] == "RGB"
    assert meta_dec["input_range"] == "[0, 1]"
    assert meta_dec["swap_rb"] == "True"

    # Numerical prediction requires the macOS CoreML runtime; conversion/metadata run cross-platform
    if sys.platform == "darwin":
        rng = np.random.default_rng(11)
        sample_bgr = rng.uniform(0.0, 255.0, size=(1, 3, 128, 192)).astype(np.float32)

        ref_model = deepcopy(model).eval()
        ref_model.head.decode_in_inference = False
        with torch.no_grad():
            pt_raw = ref_model(torch.from_numpy(sample_bgr)).numpy()

        cm_raw = ml_raw.predict({"images": sample_bgr})["output"]
        assert cm_raw.shape == pt_raw.shape
        assert np.isfinite(cm_raw).all()
        max_diff_fp16 = float(np.max(np.abs(cm_raw - pt_raw)))
        assert max_diff_fp16 < 5e-2, f"CoreML FP16 raw parity diff too high: {max_diff_fp16}"

        sample_rgb_01 = rng.uniform(0.0, 1.0, size=(1, 3, 128, 128)).astype(np.float32)
        sample_bgr_255 = sample_rgb_01[:, [2, 1, 0], :, :] * 255.0
        with torch.no_grad():
            pt_dec = model(torch.from_numpy(sample_bgr_255)).numpy()
        cm_dec = ml_dec.predict({"images": sample_rgb_01})["output"]
        assert cm_dec.shape == pt_dec.shape
        max_diff_fp32 = float(np.max(np.abs(cm_dec - pt_dec)))
        assert max_diff_fp32 < 1e-3, f"CoreML FP32 decoded parity diff too high: {max_diff_fp32}"

    assert ct.__version__  # sanity check coremltools imported
