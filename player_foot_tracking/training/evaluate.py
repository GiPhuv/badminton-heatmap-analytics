"""Quantitative evaluation script for TinyUNet player_net and feet_net.

Computes metrics ready for Technical Report tables & comparison against
MOG2+Flow / MobileNet-SSD baselines:
- ``player``: Dice, IoU, Params, Weight Size (MB), Inference FPS
- ``feet``:   Mean/Median keypoint error (px on 128x64), PCK@5px, PCK@10px, Params, FPS
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..config import FEET_INPUT_H, FEET_INPUT_W, PLAYER_INPUT_H, PLAYER_INPUT_W
from ..core.feet_estimator import extract_subpixel_peak
from ..models import build_feet_net, build_player_net, count_parameters
from .dataset_feet import FeetHeatmapDataset
from .dataset_player import PlayerTripletDataset
from .losses import compute_mask_dice_iou


@torch.no_grad()
def evaluate_player(
    weights_path: str,
    manifest_path: str,
    root_dir: str | None,
    batch_size: int = 8,
) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(weights_path, map_location=device)
    base_ch = ckpt.get("base_ch", 16) if isinstance(ckpt, dict) else 16
    mode = ckpt.get("player_mode", "5ch") if isinstance(ckpt, dict) else "5ch"
    state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt

    model = build_player_net(input_mode=mode, base_ch=base_ch).to(device)
    model.load_state_dict(state)
    model.eval()

    ds = PlayerTripletDataset(
        manifest_path, root_dir=root_dir, input_w=PLAYER_INPUT_W, input_h=PLAYER_INPUT_H,
        input_mode=mode, augment=False, temporal_dropout_p=0.0
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)

    dices, ious = [], []
    n_imgs = 0
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        d, iou = compute_mask_dice_iou(logits, y)
        dices.append(d)
        ious.append(iou)
        n_imgs += x.shape[0]

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = max(1e-6, time.perf_counter() - t0)

    size_mb = Path(weights_path).stat().st_size / (1024.0 * 1024.0)
    return {
        "task": "player",
        "player_mode": mode,
        "base_ch": base_ch,
        "params": count_parameters(model),
        "weight_mb": round(size_mb, 2),
        "samples": n_imgs,
        "dice": round(float(np.mean(dices)), 4) if dices else 0.0,
        "iou": round(float(np.mean(ious)), 4) if ious else 0.0,
        "fps": round(n_imgs / elapsed, 2),
        "device": str(device),
    }


@torch.no_grad()
def evaluate_feet(
    weights_path: str,
    manifest_path: str,
    root_dir: str | None,
    batch_size: int = 16,
) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(weights_path, map_location=device)
    base_ch = ckpt.get("base_ch", 16) if isinstance(ckpt, dict) else 16
    state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt

    model = build_feet_net(base_ch=base_ch).to(device)
    model.load_state_dict(state)
    model.eval()

    ds = FeetHeatmapDataset(
        manifest_path, root_dir=root_dir, target_h=FEET_INPUT_H, target_w=FEET_INPUT_W, augment=False
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)

    errs = []
    n_imgs = 0
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for x, y in loader:
        x = x.to(device)
        probs = torch.sigmoid(model(x).float()).cpu().numpy()
        gt = y.numpy()
        for i in range(probs.shape[0]):
            for ch in range(2):
                if float(gt[i, ch].max()) < 0.5:
                    continue
                px, py, _ = extract_subpixel_peak(probs[i, ch])
                gx, gy, _ = extract_subpixel_peak(gt[i, ch])
                errs.append(float(np.hypot(px - gx, py - gy)))
        n_imgs += x.shape[0]

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = max(1e-6, time.perf_counter() - t0)

    errs_arr = np.asarray(errs, dtype=np.float64) if errs else np.zeros(1)
    size_mb = Path(weights_path).stat().st_size / (1024.0 * 1024.0)
    return {
        "task": "feet",
        "base_ch": base_ch,
        "params": count_parameters(model),
        "weight_mb": round(size_mb, 2),
        "samples": n_imgs,
        "visible_keypoints": len(errs),
        "mean_err_px": round(float(errs_arr.mean()), 3),
        "median_err_px": round(float(np.median(errs_arr)), 3),
        "pck_5px": round(float((errs_arr <= 5.0).mean() * 100.0), 2),
        "pck_10px": round(float((errs_arr <= 10.0).mean() * 100.0), 2),
        "fps": round(n_imgs / elapsed, 2),
        "device": str(device),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate TinyUNet checkpoints.")
    parser.add_argument("--task", required=True, choices=["player", "feet"])
    parser.add_argument("--weights", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--root-dir", default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--out-json", default=None)
    args = parser.parse_args()

    if args.task == "player":
        res = evaluate_player(args.weights, args.manifest, args.root_dir, args.batch_size)
    else:
        res = evaluate_feet(args.weights, args.manifest, args.root_dir, args.batch_size)

    print(json.dumps(res, indent=2, ensure_ascii=False))
    if args.out_json:
        p = Path(args.out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
