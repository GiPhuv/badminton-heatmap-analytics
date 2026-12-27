"""Unified from-scratch training script for player_net and feet_net.

Usage examples:
    python -m player_foot_tracking.training.train --task player \
        --train-manifest data/player_train.json --val-manifest data/player_val.json \
        --save-path weights/player_3frame_unet.pth

    python -m player_foot_tracking.training.train --task feet \
        --train-manifest data/feet_train.json --val-manifest data/feet_val.json \
        --save-path weights/feet_mini_unet.pth
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import torch
from torch.utils.data import DataLoader

from ..config import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_LR,
    DEFAULT_WEIGHT_DECAY,
    FEET_BASE_CH,
    FEET_HEATMAP_SIGMA,
    FEET_INPUT_H,
    FEET_INPUT_W,
    FEET_POS_THRESH,
    FEET_POS_WEIGHT,
    PLAYER_BASE_CH,
    PLAYER_INPUT_H,
    PLAYER_INPUT_MODE,
    PLAYER_INPUT_W,
    PLAYER_TEMPORAL_DROPOUT_P,
)
from ..models import build_feet_net, build_player_net, count_parameters
from .dataset_feet import FeetHeatmapDataset
from .dataset_player import PlayerTripletDataset
from .losses import (
    BCEDiceLoss,
    FocalHeatmapLoss,
    WeightedHeatmapMSELoss,
    compute_mask_dice_iou,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train TinyUNet from scratch for badminton player/foot tracking."
    )
    parser.add_argument("--task", type=str, required=True, choices=["player", "feet"])
    parser.add_argument("--train-manifest", type=str, required=True)
    parser.add_argument("--val-manifest", type=str, required=True)
    parser.add_argument("--root-dir", type=str, default=None)
    parser.add_argument("--save-path", type=str, required=True)

    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--weight-decay", type=float, default=DEFAULT_WEIGHT_DECAY)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--cache-in-ram", action="store_true")
    parser.add_argument("--no-amp", action="store_true")

    # Task-specific options (for ablation studies)
    parser.add_argument(
        "--player-mode",
        type=str,
        default=PLAYER_INPUT_MODE,
        choices=["5ch", "9ch", "3ch_single"],
    )
    parser.add_argument("--base-ch", type=int, default=None)
    parser.add_argument(
        "--feet-loss", type=str, default="weighted_mse", choices=["weighted_mse", "focal"]
    )
    parser.add_argument(
        "--init-weights",
        type=str,
        default=None,
        help="Optional OWN checkpoint (e.g. stage-1 model trained here) to fine-tune from. "
        "Never an external pretrained model.",
    )
    return parser.parse_args()


def run_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None,
    scaler: torch.amp.GradScaler | None,
    device: torch.device,
    use_amp: bool,
    task: str,
) -> Tuple[float, float]:
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    total_metric = 0.0
    n_batches = 0

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        if is_train:
            optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type=device.type, enabled=use_amp and device.type == "cuda"):
            logits = model(x)
            loss = criterion(logits, y)

        if is_train:
            if scaler is not None and use_amp and device.type == "cuda":
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

        total_loss += float(loss.item())
        if task == "player":
            dice, _ = compute_mask_dice_iou(logits, y)
            total_metric += dice
        else:
            probs = torch.sigmoid(logits.detach().float())
            total_metric += float(torch.abs(probs - y.float()).mean().item())
        n_batches += 1

    if n_batches == 0:
        return 0.0, 0.0
    return total_loss / n_batches, total_metric / n_batches


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = (not args.no_amp) and device.type == "cuda"

    if args.task == "player":
        base_ch = args.base_ch if args.base_ch is not None else PLAYER_BASE_CH
        model = build_player_net(input_mode=args.player_mode, base_ch=base_ch).to(device)
        criterion = BCEDiceLoss(bce_weight=0.5, dice_weight=0.5)
        train_ds = PlayerTripletDataset(
            args.train_manifest,
            root_dir=args.root_dir,
            input_w=PLAYER_INPUT_W,
            input_h=PLAYER_INPUT_H,
            input_mode=args.player_mode,
            augment=True,
            temporal_dropout_p=PLAYER_TEMPORAL_DROPOUT_P,
            cache_in_ram=args.cache_in_ram,
        )
        val_ds = PlayerTripletDataset(
            args.val_manifest,
            root_dir=args.root_dir,
            input_w=PLAYER_INPUT_W,
            input_h=PLAYER_INPUT_H,
            input_mode=args.player_mode,
            augment=False,
            temporal_dropout_p=0.0,
            cache_in_ram=args.cache_in_ram,
        )
    else:
        base_ch = args.base_ch if args.base_ch is not None else FEET_BASE_CH
        model = build_feet_net(base_ch=base_ch).to(device)
        if args.feet_loss == "weighted_mse":
            criterion = WeightedHeatmapMSELoss(
                pos_weight=FEET_POS_WEIGHT, pos_thresh=FEET_POS_THRESH
            )
        else:
            criterion = FocalHeatmapLoss()
        train_ds = FeetHeatmapDataset(
            args.train_manifest,
            root_dir=args.root_dir,
            target_h=FEET_INPUT_H,
            target_w=FEET_INPUT_W,
            sigma=FEET_HEATMAP_SIGMA,
            augment=True,
            cache_in_ram=args.cache_in_ram,
        )
        val_ds = FeetHeatmapDataset(
            args.val_manifest,
            root_dir=args.root_dir,
            target_h=FEET_INPUT_H,
            target_w=FEET_INPUT_W,
            sigma=FEET_HEATMAP_SIGMA,
            augment=False,
            cache_in_ram=args.cache_in_ram,
        )

    if args.init_weights:
        init_ckpt = torch.load(args.init_weights, map_location=device)
        model.load_state_dict(init_ckpt["state_dict"] if "state_dict" in init_ckpt else init_ckpt)
        print(f"[FINE-TUNE] initialized from own checkpoint: {args.init_weights}")

    print(
        f"[TRAIN] task={args.task} | device={device} | amp={use_amp} | "
        f"params={count_parameters(model):,}"
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_loss = float("inf")
    save_path = Path(args.save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    metric_name = "dice" if args.task == "player" else "mae"
    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_metric = run_epoch(
            model, train_loader, criterion, optimizer, scaler, device, use_amp, args.task
        )
        with torch.no_grad():
            va_loss, va_metric = run_epoch(
                model, val_loader, criterion, None, None, device, use_amp, args.task
            )
        scheduler.step()

        if va_loss < best_val_loss:
            best_val_loss = va_loss
            torch.save(
                {
                    "task": args.task,
                    "epoch": epoch,
                    "val_loss": va_loss,
                    "state_dict": model.state_dict(),
                    "base_ch": base_ch,
                    "player_mode": args.player_mode if args.task == "player" else None,
                },
                save_path,
            )
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(
                f"Epoch {epoch:03d}/{args.epochs:03d} | "
                f"train_loss={tr_loss:.4f} {metric_name}={tr_metric:.4f} | "
                f"val_loss={va_loss:.4f} {metric_name}={va_metric:.4f} | "
                f"lr={scheduler.get_last_lr()[0]:.2e}"
            )

    print(f"Done. Best val_loss={best_val_loss:.4f} saved to {save_path}")


if __name__ == "__main__":
    main()
