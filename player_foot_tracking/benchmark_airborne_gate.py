"""Before vs After Airborne Gate Benchmark & Report Package for Person 4.

Runs TWO complementary evaluations:
1. Controlled Jump-Smash Suite (5 realistic BWF jump smashes with exact 3D->2D
   perspective projection and exact ground-truth floor projection (x_gt, y_gt)):
   - Before (Airborne Gate OFF: Kalman 2D only)
   - After  (Airborne Gate ON — Online: freeze during airborne)
   - After  (Airborne Gate ON — Offline Refined: takeoff->landing interpolation)
2. Real Video Verification on 900 frames of 1224 (3).mp4 using MobileNet-SSD +
   feet_mini_unet_v2: compares OFF vs ON (jump events detected, max upward drift
   toward net, y-velocity spikes).

Outputs (ready to insert straight into Technical Report):
- eval/airborne_gate_report/airborne_gate_before_after.png  (300 DPI, 3-panel)
- eval/airborne_gate_report/airborne_gate_comparison.md
- eval/airborne_gate_report/airborne_gate_comparison.csv
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .core.adapters import CallableAdapter, MobileNetSSDAdapter
from .core.feet_estimator import FeetEstimator
from .core.single_half_tracker import (
    HALF_COURT_H_CM,
    HALF_COURT_W_CM,
    SingleHalfCourtTracker,
    refine_single_half_history,
)
from .run_mobilenet_tracker import HybridMobileNetFeetAdapter, _default_near_half_H


def _build_camera_and_H(img_w: int = 1280, img_h: int = 720) -> Tuple[np.ndarray, np.ndarray]:
    """Build a realistic elevated TV broadcast camera P (3x4) & ground Homography H (img->court cm)."""
    # Camera placed behind near baseline: (X=305 cm, Y=1180 cm, Z=420 cm) looking toward court center
    cam_pos = np.array([305.0, 1180.0, 420.0], dtype=np.float64)
    target = np.array([305.0, 320.0, 0.0], dtype=np.float64)
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    z_axis = target - cam_pos
    z_axis /= np.linalg.norm(z_axis)
    x_axis = np.cross(z_axis, up)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)  # points down in image

    R = np.vstack([x_axis, y_axis, z_axis])
    t = -R @ cam_pos.reshape(3, 1)
    f = 950.0
    K = np.array([[f, 0.0, img_w * 0.5], [0.0, f, img_h * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    P = K @ np.hstack([R, t])

    # Ground Homography Z=0: columns 0, 1, 3 of P map court (X, Y, 1) -> image (u, v, w)
    H_court_to_img = P[:, [0, 1, 3]]
    H_img_to_court = np.linalg.inv(H_court_to_img)
    return P, H_img_to_court


def _project_3d(P: np.ndarray, X: float, Y: float, Z: float) -> Tuple[float, float]:
    v = P @ np.array([X, Y, Z, 1.0], dtype=np.float64)
    return float(v[0] / v[2]), float(v[1] / v[2])


def run_controlled_jump_benchmark() -> Tuple[Dict, Dict]:
    """Simulate 5 realistic jump-smash events with exact 3D->2D perspective projection."""
    P, H_img2cm = _build_camera_and_H(1280, 720)
    fake_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    dt = 0.1  # 10 FPS

    # 5 jump smash scenarios: (takeoff_xy, landing_xy, jump_height_cm, air_frames)
    scenarios = [
        ((305.0, 560.0), (305.0, 520.0), 55.0, 6),   # Straight jump smash backcourt
        ((140.0, 580.0), (190.0, 500.0), 65.0, 7),   # Diagonal lunge-in jump smash left
        ((470.0, 540.0), (430.0, 470.0), 60.0, 6),   # Right-wing jump smash
        ((260.0, 420.0), (260.0, 405.0), 48.0, 5),   # Mid-court stick smash
        ((350.0, 600.0), (320.0, 510.0), 70.0, 7),   # High power jump smash baseline
    ]

    all_gt: List[Tuple[float, float]] = []
    all_raw: List[Tuple[float, float]] = []
    all_off: List[Tuple[float, float]] = []
    all_on: List[Tuple[float, float]] = []
    all_ref: List[Tuple[float, float]] = []
    is_air_gt: List[bool] = []
    sample_trace: Dict = {}

    for s_idx, (p0, p1, h_max, n_air) in enumerate(scenarios):
        # 8 grounded pre-jump + n_air parabolic jump + 8 grounded post-landing
        seq_gt: List[Tuple[float, float]] = []
        seq_obs: List[Dict] = []
        total_f = 8 + n_air + 8
        for f in range(total_f):
            if f < 8:
                gx, gy, gz = p0[0], p0[1], 0.0
                air = False
            elif f < 8 + n_air:
                u = (f - 7) / float(n_air + 1)
                gx = p0[0] + u * (p1[0] - p0[0])
                gy = p0[1] + u * (p1[1] - p0[1])
                gz = 4.0 * h_max * u * (1.0 - u)  # Parabolic jump trajectory
                air = True
            else:
                gx, gy, gz = p1[0], p1[1], 0.0
                air = False

            fu, fv = _project_3d(P, gx, gy, gz)
            hu, hv = _project_3d(P, gx, gy, gz + 175.0)  # 175 cm tall player
            bh = max(40.0, fv - hv)
            bw = bh * 0.42
            seq_gt.append((gx, gy))
            seq_obs.append({"bbox": [fu - bw * 0.5, hv, fu + bw * 0.5, fv], "foot_point": (fu, fv), "score": 0.92})
            is_air_gt.append(air)

        def _run(enable_gate: bool) -> List[Dict]:
            idx_box = {"i": 0}
            tr = SingleHalfCourtTracker(
                CallableAdapter(lambda _f: [seq_obs[idx_box["i"]]]),
                H_img_to_2d_cm=H_img2cm,
                enable_airborne_gate=enable_gate,
            )
            hist = []
            for f in range(total_f):
                idx_box["i"] = f
                hist.append(tr.process_frame(fake_frame, f, f * dt))
            return hist

        h_off = _run(False)
        h_on = _run(True)
        h_ref = refine_single_half_history(h_on)

        for f in range(total_f):
            all_gt.append(seq_gt[f])
            all_raw.append(h_off[f]["court_xy_raw"])
            all_off.append(h_off[f]["court_xy"])
            all_on.append(h_on[f]["court_xy"])
            all_ref.append(h_ref[f]["court_xy"])

        if s_idx == 1:  # Save Scenario 2 (high diagonal jump smash) for trajectory plot
            sample_trace = {
                "gt_y": [p[1] for p in seq_gt],
                "raw_y": [r["court_xy_raw"][1] for r in h_off],
                "off_y": [r["court_xy"][1] for r in h_off],
                "on_y": [r["court_xy"][1] for r in h_on],
                "ref_y": [r["court_xy"][1] for r in h_ref],
                "t": [f * dt for f in range(total_f)],
                "air_start": 8 * dt,
                "air_end": (8 + n_air - 1) * dt,
            }

    def _metrics(preds: List[Tuple[float, float]]) -> Dict[str, float]:
        air_errs = [
            float(np.hypot(p[0] - g[0], p[1] - g[1]))
            for p, g, a in zip(preds, all_gt, is_air_gt)
            if a
        ]
        all_errs = [float(np.hypot(p[0] - g[0], p[1] - g[1])) for p, g in zip(preds, all_gt)]
        return {
            "air_mean_cm": round(float(np.mean(air_errs)), 2),
            "air_max_cm": round(float(np.max(air_errs)), 2),
            "air_rmse_cm": round(float(np.sqrt(np.mean(np.square(air_errs)))), 2),
            "all_mean_cm": round(float(np.mean(all_errs)), 2),
        }

    summary = {
        "Raw Homography (No Filter)": _metrics(all_raw),
        "Before: Airborne Gate OFF (Kalman)": _metrics(all_off),
        "After: Airborne Gate ON (Online)": _metrics(all_on),
        "After: Airborne Gate ON (Offline Refine)": _metrics(all_ref),
    }
    return summary, sample_trace


def run_real_video_check(video_path: str, max_seconds: float = 30.0) -> Dict:
    """Measure Airborne Gate activations & court-Y stability on real video 1224 (3).mp4."""
    import torch
    from .config import TrackingConfig

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return {}
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    max_f = int(round(max_seconds * fps))
    H = _default_near_half_H(w, h)

    ssd = MobileNetSSDAdapter("mobilenet-sdd/File_code/mobilenet_ssd_focal_best.pth", score_thresh=0.40)
    f_ckpt = torch.load("weights/feet_mini_unet_v2.pth", map_location="cpu")
    f_est = FeetEstimator(
        weights_path="weights/feet_mini_unet_v2.pth",
        config=TrackingConfig(feet_base_ch=f_ckpt.get("base_ch", 16) if isinstance(f_ckpt, dict) else 16),
    )
    hyb = HybridMobileNetFeetAdapter(ssd, f_est)

    # Cache detections once so OFF vs ON is 100% identical input
    cached_dets = []
    for _ in range(max_f):
        ok, frame = cap.read()
        if not ok:
            break
        cached_dets.append(hyb.predict(frame))
    cap.release()

    dummy = np.zeros((h, w, 3), dtype=np.uint8)
    out = {}
    for label, enable in (("OFF", False), ("ON_online", True)):
        idx = {"i": 0}
        tr = SingleHalfCourtTracker(
            CallableAdapter(lambda _f: cached_dets[idx["i"]]),
            H_img_to_2d_cm=H,
            enable_airborne_gate=enable,
        )
        hist = []
        for i in range(len(cached_dets)):
            idx["i"] = i
            hist.append(tr.process_frame(dummy, i, i / fps))
        ys = [r["court_xy"][1] for r in hist if r["court_xy"] is not None]
        dy_up = [max(0.0, ys[k - 1] - ys[k]) for k in range(1, len(ys))]
        out[label] = {
            "frames": len(hist),
            "jump_frames": sum(1 for r in hist if r["is_jumping"]),
            "max_step_up_cm": round(float(max(dy_up)) if dy_up else 0.0, 2),
            "p95_step_up_cm": round(float(np.percentile(dy_up, 95)) if dy_up else 0.0, 2),
        }
        if enable:
            ref = refine_single_half_history(hist)
            ys_r = [r["court_xy"][1] for r in ref if r["court_xy"] is not None]
            dy_r = [max(0.0, ys_r[k - 1] - ys_r[k]) for k in range(1, len(ys_r))]
            out["ON_offline"] = {
                "frames": len(ref),
                "jump_frames": out[label]["jump_frames"],
                "max_step_up_cm": round(float(max(dy_r)) if dy_r else 0.0, 2),
                "p95_step_up_cm": round(float(np.percentile(dy_r, 95)) if dy_r else 0.0, 2),
            }
    return out


def export_report(summary: Dict, trace: Dict, real_vid: Dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. CSV + Markdown
    csv_p = out_dir / "airborne_gate_comparison.csv"
    with csv_p.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["Mode", "Airborne_Mean_Err_cm", "Airborne_Max_Drift_cm", "Airborne_RMSE_cm", "Full_Seq_Mean_Err_cm"])
        for k, v in summary.items():
            w.writerow([k, v["air_mean_cm"], v["air_max_cm"], v["air_rmse_cm"], v["all_mean_cm"]])

    md_lines = [
        "# Đối chứng Trước vs Sau khi bật Airborne Gate (Gửi Người 4 viết Báo cáo)",
        "",
        "## 1. Thí nghiệm chuẩn có Ground Truth (5 pha nhảy đập cầu, độ cao 48–70 cm)",
        "| Chế độ | Sai số TB lúc nhảy (cm) | Trôi tối đa về lưới (cm) | RMSE lúc nhảy (cm) | Sai số TB toàn chuỗi (cm) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for k, v in summary.items():
        md_lines.append(f"| {k} | {v['air_mean_cm']:.2f} | {v['air_max_cm']:.2f} | {v['air_rmse_cm']:.2f} | {v['all_mean_cm']:.2f} |")

    if real_vid:
        md_lines += [
            "",
            "## 2. Kiểm chứng trên video thật `1224 (3).mp4` (900 frames · `MobileNet-SSD + feet_mini_unet_v2`)",
            "| Chế độ | Số frame nhảy phát hiện | Bước trôi ngược tối đa/frame (cm) | P95 bước trôi ngược (cm) |",
            "| :--- | :---: | :---: | :---: |",
        ]
        for k, v in real_vid.items():
            md_lines.append(f"| {k} | {v['jump_frames']} | {v['max_step_up_cm']:.2f} | {v['p95_step_up_cm']:.2f} |")

    (out_dir / "airborne_gate_comparison.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    (out_dir / "airborne_gate_comparison.json").write_text(
        json.dumps({"controlled_5_jumps": summary, "real_video_900f": real_vid}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # 2. 300 DPI 2-panel Chart (Left: Jump Trajectory Y(t), Right: Mean & Max Error cm)
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Segoe UI", "Arial"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=300)
    fig.patch.set_facecolor("white")

    # Left Panel: Trajectory along court Y-axis during a 65 cm jump smash
    ax = axes[0]
    t = trace["t"]
    ax.axvspan(trace["air_start"], trace["air_end"], color="#fef3c7", alpha=0.75, label="Đang bật nhảy (Z > 0)")
    ax.plot(t, trace["gt_y"], "k-", lw=2.4, label="Ground Truth (hình chiếu sàn)")
    ax.plot(t, trace["off_y"], "--o", color="#dc2626", lw=2.0, ms=4.5, label="Trước: Airborne Gate OFF")
    ax.plot(t, trace["on_y"], "-s", color="#0284c7", lw=2.0, ms=4.5, label="Sau: Airborne Gate ON (Online)")
    ax.plot(t, trace["ref_y"], "-^", color="#059669", lw=2.2, ms=5.0, label="Sau: Offline Refine (Takeoff→Land)")
    ax.set_xlabel("Thời gian (giây)", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Tọa độ dọc sân Y (cm — nhỏ = gần lưới)", fontsize=9.5, fontweight="bold")
    ax.set_title("1. Quỹ đạo dọc sân Y khi nhảy đập cầu (cao 65 cm)", fontsize=10.8, fontweight="bold", pad=8)
    ax.grid(True, ls="--", alpha=0.4)
    ax.legend(fontsize=8.0, loc="lower left", frameon=True)

    # Right Panel: Mean & Max Drift Error (cm)
    ax = axes[1]
    labels = ["Raw\nHomography", "Trước:\nGate OFF", "Sau: ON\n(Online)", "Sau: ON\n(Offline Refine)"]
    keys = list(summary.keys())
    means = [summary[k]["air_mean_cm"] for k in keys]
    maxs = [summary[k]["air_max_cm"] for k in keys]
    x = np.arange(len(labels))
    bw = 0.35
    b1 = ax.bar(x - bw / 2, means, width=bw, color="#0284c7", label="Sai số TB lúc nhảy (cm)")
    b2 = ax.bar(x + bw / 2, maxs, width=bw, color="#e11d48", label="Trôi tối đa về lưới (cm)")
    for b, v in zip(list(b1) + list(b2), means + maxs):
        ax.text(b.get_x() + b.get_width() / 2, v + 3.0, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.8, fontweight="bold")
    ax.set_ylabel("Sai số trên sân 2D (cm — thấp hơn tốt hơn)", fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, max(maxs) * 1.24)
    ax.set_title("2. Sai số trước & sau khi bật Airborne Gate (5 pha nhảy)", fontsize=10.8, fontweight="bold", pad=8)
    ax.legend(fontsize=8.5, frameon=True)
    ax.grid(axis="y", ls="--", alpha=0.4)
    ax.set_axisbelow(True)

    fig.suptitle("Đánh giá Hiệu quả Airborne Gate — Chống trôi tọa độ Homography khi bật nhảy đập cầu", fontsize=12.8, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    chart_p = out_dir / "airborne_gate_before_after.png"
    fig.savefig(chart_p, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"Saved chart -> {chart_p.resolve()}")
    print(f"Saved table -> {(out_dir / 'airborne_gate_comparison.md').resolve()}")


def main() -> None:
    summary, trace = run_controlled_jump_benchmark()
    print("=== CONTROLLED 5-JUMP BENCHMARK (EXACT 3D->2D GT) ===")
    for k, v in summary.items():
        print(f"  {k:<42} | Mean={v['air_mean_cm']:6.2f}cm | Max={v['air_max_cm']:6.2f}cm | RMSE={v['air_rmse_cm']:6.2f}cm")

    vid = r"C:\Users\luminous\Downloads\1224 (3).mp4"
    real_vid = run_real_video_check(vid, max_seconds=30.0) if Path(vid).exists() else {}
    if real_vid:
        print("\n=== REAL VIDEO CHECK (1224 (3).mp4, 900 frames) ===")
        for k, v in real_vid.items():
            print(f"  {k:<12} | jump_frames={v['jump_frames']:3d} | max_step_up={v['max_step_up_cm']:5.2f}cm | p95_up={v['p95_step_up_cm']:5.2f}cm")

    export_report(summary, trace, real_vid, Path("eval/airborne_gate_report"))


if __name__ == "__main__":
    main()
