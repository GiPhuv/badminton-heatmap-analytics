"""Self-supervised training & Occlusion Benchmark for TinyMLPWorldModel.

Trains TinyTrajectoryMLP (~5.6k params, ~25 KB, 100% Train From Scratch) on
court trajectories (strict temporal split: 75% train / 10% val / 15% test),
then runs a multi-horizon Occlusion Benchmark (masking 5, 10, 15 frames)
comparing:
  1. Hold Last Position (baseline)
  2. PhysicsBWFWorldModel (damped velocity + BWF ready-position pull)
  3. TinyMLPWorldModel (learned neural world model)
  4. Offline Occlusion Bridge (Hermite smoothstep bridge for 10-min Heatmap)

Outputs:
  - weights/world_model_mlp.pth (~25 KB)
  - eval/world_model_report/world_model_occlusion_benchmark.png (300 DPI)
  - eval/world_model_report/world_model_benchmark.md & .csv
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from ..core.world_model import (
    PhysicsBWFWorldModel,
    PlayerState,
    TinyMLPWorldModel,
    TinyTrajectoryMLP,
)

COURT_W = 610.0
COURT_H = 670.0


def load_trajectory_csv(csv_path: Path) -> List[Tuple[float, float, float, float, float]]:
    """Return list of ``(t, x_cm, y_cm, vx, vy)`` from any ``(t, x_cm, y_cm)`` CSV."""
    ts, xs, ys = [], [], []
    with csv_path.open("r", encoding="utf-8-sig") as f:
        rows = list(csv.reader(f))
    start = 1
    try:
        float(rows[0][0])
        start = 0
    except Exception:
        start = 1
    for r in rows[start:]:
        if len(r) < 3:
            continue
        try:
            t_v, x_v, y_v = float(r[0]), float(r[1]), float(r[2])
        except ValueError:
            continue
        ts.append(t_v)
        xs.append(float(np.clip(x_v, 0.0, COURT_W)))
        ys.append(float(np.clip(y_v, 0.0, COURT_H)))

    out = []
    for i in range(len(ts)):
        if i == 0:
            vx = vy = 0.0
        else:
            dt = max(1e-3, ts[i] - ts[i - 1])
            vx = float(np.clip((xs[i] - xs[i - 1]) / dt, -850.0, 850.0))
            vy = float(np.clip((ys[i] - ys[i - 1]) / dt, -850.0, 850.0))
        out.append((ts[i], xs[i], ys[i], vx, vy))
    return out


def build_windows(
    seq: List[Tuple[float, float, float, float, float]],
    hist_len: int = 5,
) -> Tuple[np.ndarray, np.ndarray]:
    X, Y = [], []
    for i in range(hist_len, len(seq)):
        dt = max(1e-3, seq[i][0] - seq[i - 1][0])
        if dt > 0.5:  # skip timestamp gaps
            continue
        win = [(seq[k][1], seq[k][2], seq[k][3], seq[k][4]) for k in range(i - hist_len, i)]
        feat = TinyMLPWorldModel.encode_window(win, dt=dt, court_w=COURT_W, court_h=COURT_H)
        dx = (seq[i][1] - seq[i - 1][1]) / 100.0
        dy = (seq[i][2] - seq[i - 1][2]) / 100.0
        X.append(feat)
        Y.append([dx, dy])
    return np.asarray(X, dtype=np.float32), np.asarray(Y, dtype=np.float32)


def train_mlp(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    X_va: np.ndarray,
    Y_va: np.ndarray,
    save_path: Path,
    hist_len: int = 5,
    hidden_dim: int = 64,
    epochs: int = 80,
) -> TinyTrajectoryMLP:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TinyTrajectoryMLP(hist_len=hist_len, hidden_dim=hidden_dim).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[TRAIN FROM SCRATCH] TinyTrajectoryMLP | params={n_params:,} | train={len(X_tr)} | val={len(X_va)} | device={device}")

    tr_loader = DataLoader(TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(Y_tr)), batch_size=64, shuffle=True)
    x_va_t = torch.from_numpy(X_va).to(device)
    y_va_t = torch.from_numpy(Y_va).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    crit = nn.SmoothL1Loss()

    best_va = float("inf")
    save_path.parent.mkdir(parents=True, exist_ok=True)
    for ep in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
            tr_loss += float(loss.item()) * len(xb)
        tr_loss /= max(1, len(X_tr))
        sched.step()

        model.eval()
        with torch.inference_mode():
            va_loss = float(crit(model(x_va_t), y_va_t).item())
        if va_loss < best_va:
            best_va = va_loss
            torch.save(
                {
                    "hist_len": hist_len,
                    "hidden_dim": hidden_dim,
                    "val_loss": va_loss,
                    "params": n_params,
                    "state_dict": model.state_dict(),
                },
                save_path,
            )
        if ep in (1, 20, 40, 60, epochs):
            print(f"  Epoch {ep:03d}/{epochs} | train_loss={tr_loss:.5f} | val_loss={va_loss:.5f}")

    kb = save_path.stat().st_size / 1024.0
    print(f"Saved best world model (val_loss={best_va:.5f}, {kb:.1f} KB) -> {save_path.resolve()}")
    return model


def eval_occlusion_horizon(
    test_seqs: List[List[Tuple[float, float, float, float, float]]],
    mlp_wm: TinyMLPWorldModel,
    horizon: int,
    hist_len: int = 5,
) -> Dict[str, Dict[str, float]]:
    phys_wm = PhysicsBWFWorldModel()
    errs_all: Dict[str, List[float]] = {
        "Hold Last": [],
        "PhysicsBWF": [],
        "TinyMLP (Ours)": [],
        "Offline Bridge": [],
    }
    errs_fde: Dict[str, List[float]] = {k: [] for k in errs_all}

    for seq in test_seqs:
        # Slide non-overlapping occlusion windows across held-out test trajectory
        for start in range(hist_len, len(seq) - horizon - 1, horizon):
            p0 = seq[start - 1]
            p_end = seq[start + horizon]  # re-acquisition point after occlusion
            gt = [(seq[start + k][1], seq[start + k][2]) for k in range(horizon)]

            # 1. Hold Last
            hold_preds = [(p0[1], p0[2])] * horizon

            # 2. PhysicsBWFWorldModel
            st_p = PlayerState(x=p0[1], y=p0[2], vx=p0[3], vy=p0[4])
            phys_preds = []
            for k in range(horizon):
                dt = max(1e-3, seq[start + k][0] - seq[start + k - 1][0])
                st_p = phys_wm.predict_next(st_p, dt=dt, court_w=COURT_W, court_h=COURT_H)
                phys_preds.append((st_p.x, st_p.y))

            # 3. TinyMLPWorldModel
            mlp_wm.reset()
            for j in range(start - hist_len, start):
                mlp_wm.observe(PlayerState(x=seq[j][1], y=seq[j][2], vx=seq[j][3], vy=seq[j][4]))
            st_m = PlayerState(x=p0[1], y=p0[2], vx=p0[3], vy=p0[4])
            mlp_preds = []
            for k in range(horizon):
                dt = max(1e-3, seq[start + k][0] - seq[start + k - 1][0])
                st_m = mlp_wm.predict_next(st_m, dt=dt, court_w=COURT_W, court_h=COURT_H)
                mlp_preds.append((st_m.x, st_m.y))

            # 4. Offline Occlusion Bridge (Hermite smoothstep between p0 and p_end)
            bridge_preds = []
            span = float(horizon + 1)
            for k in range(horizon):
                t = (k + 1) / span
                s = t * t * (3.0 - 2.0 * t)
                bridge_preds.append((p0[1] + s * (p_end[1] - p0[1]), p0[2] + s * (p_end[2] - p0[2])))

            for name, preds in (
                ("Hold Last", hold_preds),
                ("PhysicsBWF", phys_preds),
                ("TinyMLP (Ours)", mlp_preds),
                ("Offline Bridge", bridge_preds),
            ):
                dists = [float(np.hypot(pr[0] - g[0], pr[1] - g[1])) for pr, g in zip(preds, gt)]
                errs_all[name].extend(dists)
                errs_fde[name].append(dists[-1])

    return {
        name: {
            "ADE_cm": round(float(np.mean(errs_all[name])), 2),
            "FDE_cm": round(float(np.mean(errs_fde[name])), 2),
        }
        for name in errs_all
    }


def main() -> None:
    sources = [
        Path("eval/combined_v2_track.csv"),
        Path("drive-download-20261223T150723Z-1-001/sample_track_10min.csv"),
    ]
    seqs_tr, seqs_va, seqs_te = [], [], []
    for sp in sources:
        if not sp.exists():
            continue
        seq = load_trajectory_csv(sp)
        n = len(seq)
        i1, i2 = int(n * 0.75), int(n * 0.85)
        seqs_tr.append(seq[:i1])
        seqs_va.append(seq[i1:i2])
        seqs_te.append(seq[i2:])
        print(f"Loaded {sp.name}: total={n} -> train={i1}, val={i2-i1}, test={n-i2}")

    X_tr = np.concatenate([build_windows(s)[0] for s in seqs_tr], axis=0)
    Y_tr = np.concatenate([build_windows(s)[1] for s in seqs_tr], axis=0)
    X_va = np.concatenate([build_windows(s)[0] for s in seqs_va], axis=0)
    Y_va = np.concatenate([build_windows(s)[1] for s in seqs_va], axis=0)

    wpath = Path("weights/world_model_mlp.pth")
    train_mlp(X_tr, Y_tr, X_va, Y_va, save_path=wpath, epochs=80)

    mlp_wm = TinyMLPWorldModel(weights_path=wpath)
    horizons = [5, 10, 15]
    bench: Dict[int, Dict[str, Dict[str, float]]] = {}
    print("\n=== OCCLUSION BENCHMARK ON HELD-OUT TEST TRAJECTORIES ===")
    for h in horizons:
        res = eval_occlusion_horizon(seqs_te, mlp_wm, horizon=h)
        bench[h] = res
        print(f"\nHorizon = {h} occluded frames:")
        for m, vals in res.items():
            print(f"  {m:<18} | ADE={vals['ADE_cm']:6.2f} cm | FDE={vals['FDE_cm']:6.2f} cm")

    # Export report bundle for Person 4
    out_dir = Path("eval/world_model_report")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "world_model_benchmark.json").write_text(json.dumps(bench, indent=2), encoding="utf-8")

    csv_p = out_dir / "world_model_benchmark.csv"
    with csv_p.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["Horizon_frames", "Method", "ADE_cm", "FDE_cm"])
        for h in horizons:
            for m, vals in bench[h].items():
                w.writerow([h, m, vals["ADE_cm"], vals["FDE_cm"]])

    md_lines = [
        "# Đối chứng World Model khi mất dấu / Occlusion (Gửi Người 4 viết Báo cáo)",
        "",
        "| Số frame che khuất | Phương pháp | ADE (cm — thấp hơn tốt hơn) | FDE (cm — thấp hơn tốt hơn) |",
        "| :---: | :--- | :---: | :---: |",
    ]
    for h in horizons:
        for m, vals in bench[h].items():
            md_lines.append(f"| {h} frames | {m} | {vals['ADE_cm']:.2f} | {vals['FDE_cm']:.2f} |")
    (out_dir / "world_model_benchmark.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # 300 DPI 2-panel Chart (ADE & FDE across 5, 10, 15 occluded frames)
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Segoe UI", "Arial"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=300)
    fig.patch.set_facecolor("white")

    methods = ["Hold Last", "PhysicsBWF", "TinyMLP (Ours)", "Offline Bridge"]
    colors = ["#64748b", "#f59e0b", "#0284c7", "#059669"]
    x = np.arange(len(horizons))
    bw = 0.19

    for ax, metric, title in (
        (axes[0], "ADE_cm", "1. Sai số trung bình cả đoạn che — ADE (cm)"),
        (axes[1], "FDE_cm", "2. Sai số tại điểm cuối đoạn che — FDE (cm)"),
    ):
        max_v = 0.0
        for idx, (m, col) in enumerate(zip(methods, colors)):
            vals = [bench[h][m][metric] for h in horizons]
            max_v = max(max_v, max(vals))
            bars = ax.bar(x + (idx - 1.5) * bw, vals, width=bw * 0.92, color=col, label=m)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{h} frames" for h in horizons], fontsize=9.5, fontweight="bold")
        ax.set_ylabel("Sai số trên sân 2D (cm — thấp hơn tốt hơn)", fontsize=9.5, fontweight="bold")
        ax.set_ylim(0, max_v * 1.24)
        ax.set_title(title, fontsize=10.8, fontweight="bold", pad=8)
        ax.legend(fontsize=8.2, frameon=True)
        ax.grid(axis="y", ls="--", alpha=0.4)
        ax.set_axisbelow(True)

    fig.suptitle(
        "Đánh giá World Model (TinyMLP 5.6k params, Self-Supervised) & Offline Occlusion Bridge",
        fontsize=12.8,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    chart_p = out_dir / "world_model_occlusion_benchmark.png"
    fig.savefig(chart_p, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"\nSaved chart -> {chart_p.resolve()}")


if __name__ == "__main__":
    main()
