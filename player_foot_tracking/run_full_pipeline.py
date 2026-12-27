"""End-to-end badminton analytics pipeline (1 command: Video -> Tracker -> Heatmap).

Connects all 3 team modules cleanly:
1. Homography H (3x3) from ``court calibration.py`` (``--homography homography.json``;
   falls back to default near-court trapezoid if omitted).
2. ``MobileNet-SSD+Focal`` (via ``MobileNetSSDAdapter``) + ``SingleHalfCourtTracker``
   (ROI Polygon + post-Homography BWF bounds + Kalman 2D + ``world_model.py`` + Adaptive EMA).
3. ``heatmap-engine.py`` (3-layer Spatio-Temporal KDE Heatmap, 6 tactical zones Z1-Z6,
   300 DPI report figures + CSV + JSON).

Usage:
    python -m player_foot_tracking.run_full_pipeline \
        --video "C:\\Users\\luminous\\Downloads\\1224 (3).mp4" \
        --homography "homography.json" \
        --out-dir "final_outputs" \
        --max-seconds 0
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from .core.adapters import MobileNetSSDAdapter
from .core.single_half_tracker import (
    HALF_COURT_H_CM,
    HALF_COURT_W_CM,
    SingleHalfCourtTracker,
    export_heatmap_csv,
    load_homography_matrix,
)


def _default_near_half_H(img_w: int, img_h: int) -> np.ndarray:
    src = np.array(
        [
            [img_w * 0.18, img_h * 0.32],
            [img_w * 0.82, img_h * 0.32],
            [img_w * 0.98, img_h * 0.99],
            [img_w * 0.02, img_h * 0.99],
        ],
        dtype=np.float32,
    )
    dst = np.array(
        [
            [0.0, 0.0],
            [HALF_COURT_W_CM, 0.0],
            [HALF_COURT_W_CM, HALF_COURT_H_CM],
            [0.0, HALF_COURT_H_CM],
        ],
        dtype=np.float32,
    )
    H, _ = cv2.findHomography(src, dst)
    return H


def _load_heatmap_module(engine_path: Path):
    spec = importlib.util.spec_from_file_location("heatmap_engine", str(engine_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load heatmap engine from {engine_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["heatmap_engine"] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    parser = argparse.ArgumentParser(description="Full pipeline: Video -> MobileNet-SSD + Tracker -> BWF Heatmap.")
    parser.add_argument("--video", required=True, help="Input match video (.mp4)")
    parser.add_argument("--weights", default="mobilenet-sdd/File_code/mobilenet_ssd_focal_best.pth")
    parser.add_argument("--homography", default=None, help="homography.json / H.npy from court calibration.py")
    parser.add_argument(
        "--heatmap-engine",
        default="drive-download-20261223T150723Z-1-001/heatmap-engine.py",
        help="Path to teammate's heatmap-engine.py",
    )
    parser.add_argument("--mode", choices=["doubles", "singles"], default="doubles")
    parser.add_argument("--sigma", type=float, default=42.0)
    parser.add_argument("--score-thresh", type=float, default=0.40)
    parser.add_argument("--max-seconds", type=float, default=0.0, help="0 = full video")
    parser.add_argument("--out-dir", default="final_outputs")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    demo_video_path = out_dir / "demo_tracked.mp4"
    track_csv_path = out_dir / "player_track_2d.csv"
    report_dir = out_dir / "heatmap_reports"

    # 1. Open video & load Homography
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    max_frames = int(round(args.max_seconds * fps)) if args.max_seconds > 0 else 0

    H = load_homography_matrix(args.homography) if args.homography else _default_near_half_H(width, height)
    H_inv = np.linalg.inv(H)

    # 2. Initialize MobileNet-SSD + SingleHalfCourtTracker
    adapter = MobileNetSSDAdapter(weights_path=args.weights, score_thresh=args.score_thresh)
    tracker = SingleHalfCourtTracker(detector=adapter, H_img_to_2d_cm=H)
    roi_pts = tracker.roi_polygon.astype(np.int32).reshape(-1, 1, 2)

    writer = cv2.VideoWriter(str(demo_video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    history = []
    smooth_bbox = None
    bbox_miss = 0
    t_start = time.perf_counter()
    f_idx = 0

    print(f"[1/2] Tracking {args.video} ({width}x{height} @ {fps:.1f} FPS) ...")
    try:
        while True:
            ok, frame = cap.read()
            if not ok or (max_frames > 0 and f_idx >= max_frames):
                break
            ts = f_idx / fps
            rec = tracker.process_frame(frame, frame_idx=f_idx, timestamp=ts)
            history.append(rec)

            vis = frame.copy()
            cv2.polylines(vis, [roi_pts], True, (255, 220, 0), 2, cv2.LINE_AA)

            # Speed-adaptive EMA BBox smoothing
            if rec["bbox"] is not None:
                cur_b = np.asarray(rec["bbox"], dtype=np.float64)
                if smooth_bbox is None or bbox_miss > 4:
                    smooth_bbox = cur_b
                else:
                    disp = float(np.max(np.abs(cur_b - smooth_bbox)))
                    alpha = 0.25 if disp < 6.0 else (0.85 if disp > 20.0 else 0.25 + (disp - 6.0) / 14.0 * 0.60)
                    smooth_bbox = alpha * cur_b + (1.0 - alpha) * smooth_bbox
                bbox_miss = 0
            else:
                bbox_miss += 1

            if smooth_bbox is not None and bbox_miss <= 3:
                x1, y1, x2, y2 = (int(round(v)) for v in smooth_bbox)
                col = (0, 165, 255) if rec["is_predicted_by_world_model"] else (0, 255, 100)
                cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)

            if rec["court_xy"] is not None:
                cx, cy = rec["court_xy"]
                p_img = cv2.perspectiveTransform(np.array([[[cx, cy]]], dtype=np.float64), H_inv)[0, 0]
                dot_col = (0, 165, 255) if rec["is_predicted_by_world_model"] else (0, 0, 255)
                cv2.circle(vis, (int(round(p_img[0])), int(round(p_img[1]))), 7, dot_col, -1)
                cv2.circle(vis, (int(round(p_img[0])), int(round(p_img[1]))), 9, (255, 255, 255), 2)

            elapsed = max(1e-6, time.perf_counter() - t_start)
            mode_txt = "WORLD_MODEL" if rec["is_predicted_by_world_model"] else "DETECTED"
            coord_txt = f"({rec['court_xy'][0]:.0f},{rec['court_xy'][1]:.0f})cm" if rec["court_xy"] else "N/A"
            cv2.rectangle(vis, (0, 0), (width, 40), (20, 20, 20), -1)
            cv2.putText(
                vis,
                f"MobileNet-SSD + Tracker | {mode_txt} | {coord_txt} | {(f_idx+1)/elapsed:.1f} FPS",
                (14, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.76,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            writer.write(vis)
            f_idx += 1
    finally:
        cap.release()
        writer.release()

    n_rows = export_heatmap_csv(history, track_csv_path)
    n_wm = sum(1 for r in history if r["is_predicted_by_world_model"])
    print(f"      Done {f_idx} frames @ {f_idx/max(1e-6, time.perf_counter()-t_start):.1f} FPS | world_model={n_wm} | CSV={n_rows}")

    # 3. Feed CSV directly into teammate's heatmap-engine.py
    print(f"[2/2] Generating BWF 2D Heatmaps & report bundle -> {report_dir} ...")
    hm = _load_heatmap_module(Path(args.heatmap_engine))
    track = hm.load_track_file(str(track_csv_path), None)
    res = hm.compute_spatio_temporal_kde(track, sigma_cm=args.sigma, zone_scheme="bwf")
    hm.print_summary_table(res)
    paths = hm.export_report_bundle(
        res, track, str(report_dir), court_mode=args.mode, zone_scheme="bwf", sigma_cm=args.sigma
    )
    print("\n=== ALL OUTPUTS READY ===")
    print(f"  - tracked_video : {demo_video_path.resolve()}")
    print(f"  - track_csv     : {track_csv_path.resolve()}")
    for k, p in paths.items():
        print(f"  - {k:<22}: {Path(p).resolve()}")


if __name__ == "__main__":
    main()
