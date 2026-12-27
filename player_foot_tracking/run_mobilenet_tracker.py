"""Run the team's finalized pipeline: MobileNet-SSD+Focal -> SingleHalfCourtTracker
(ROI Polygon + Homography + Kalman 2D + world_model) -> demo video & heatmap CSV.

Usage:
    python -m player_foot_tracking.run_mobilenet_tracker \
        --video "C:\\Users\\luminous\\Downloads\\1224 (3).mp4" \
        --weights "mobilenet-sdd\\File_code\\mobilenet_ssd_focal_best.pth" \
        --out-video "demo_mobilenet_tracker.mp4" \
        --out-csv "eval\\mobilenet_track_near.csv" \
        --max-seconds 30
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from .core.adapters import Detection, MobileNetSSDAdapter
from .core.court_auto_calib import auto_calibrate_video_homography
from .core.feet_estimator import FeetEstimator
from .core.single_half_tracker import (
    HALF_COURT_H_CM,
    HALF_COURT_W_CM,
    SingleHalfCourtTracker,
    export_heatmap_csv,
    load_homography_matrix,
    refine_full_history,
)


class HybridMobileNetFeetAdapter:
    """2-stage adapter: MobileNet-SSD detects player BBoxes, feet_mini_unet refines
    each candidate's foot_point to the true midpoint of left_foot & right_foot.
    """

    def __init__(self, ssd: MobileNetSSDAdapter, feet_est: FeetEstimator | None) -> None:
        self.ssd = ssd
        self.feet_est = feet_est
        self.last_feet: dict = {}

    def predict(self, frame_bgr: np.ndarray):
        dets = self.ssd.predict(frame_bgr)
        self.last_feet = {}
        if self.feet_est is None or not dets:
            return dets

        refined = []
        for idx, d in enumerate(dets):
            if d.bbox is None:
                refined.append(d)
                continue
            rx1, ry1, rx2, ry2 = (int(round(v)) for v in d.bbox)
            f_min_y = ry2 - 0.35 * max(1, ry2 - ry1)
            fout = self.feet_est.estimate_batch(frame_bgr, {"b": (rx1, ry1, rx2, ry2)})["b"]
            valid_l = valid_r = None
            foot_pt = d.foot_point
            src = d.source
            if fout is not None:
                lx, ly, lc = fout["left"]
                rx, ry, rc = fout["right"]
                if lc >= self.feet_est.cfg.feet_conf_thresh and ly >= f_min_y:
                    valid_l = (lx, ly, lc)
                if rc >= self.feet_est.cfg.feet_conf_thresh and ry >= f_min_y:
                    valid_r = (rx, ry, rc)
                if valid_l is not None and valid_r is not None:
                    # Horizontal center between feet, projected down onto lowest grounded foot plane
                    sole_off = 0.025 * max(1.0, float(ry2 - ry1))
                    fy_sole = min(float(ry2), max(ly, ry) + sole_off)
                    foot_pt = ((lx + rx) * 0.5, fy_sole)
                    src = "feet_lr"
                elif valid_l is not None:
                    sole_off = 0.025 * max(1.0, float(ry2 - ry1))
                    foot_pt = (lx, min(float(ry2), ly + sole_off))
                    src = "feet_l"
                elif valid_r is not None:
                    sole_off = 0.025 * max(1.0, float(ry2 - ry1))
                    foot_pt = (rx, min(float(ry2), ry + sole_off))
                    src = "feet_r"
            self.last_feet[d.bbox] = (valid_l, valid_r)
            refined.append(Detection(bbox=d.bbox, foot_point=foot_pt, score=d.score, source=src))
        return refined


def _default_near_half_H(img_w: int, img_h: int) -> np.ndarray:
    """Fallback trapezoid near-court Homography aligned to broadcast net floor line.
    (Pass --homography homography.json from court calibration.py for exact calibration.)
    """
    src = np.array(
        [
            [img_w * 0.21, img_h * 0.51],
            [img_w * 0.79, img_h * 0.51],
            [img_w * 0.84, img_h * 0.99],
            [img_w * 0.16, img_h * 0.99],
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


def main() -> None:
    parser = argparse.ArgumentParser(description="MobileNet-SSD + SingleHalfCourtTracker demo.")
    parser.add_argument("--video", required=True)
    parser.add_argument("--weights", default="weights/mobilenet_ssd_focal_best.pth")
    parser.add_argument("--feet-weights", default="weights/feet_mini_unet_v2.pth", help="Optional feet_net .pth for Hybrid 2-stage foot detection")
    parser.add_argument("--homography", default=None, help="Optional homography.json / H.npy from court calibration")
    parser.add_argument("--score-thresh", type=float, default=0.40)
    parser.add_argument("--max-seconds", type=float, default=30.0)
    parser.add_argument(
        "--simulate-occlusion",
        default="",
        help="Optional comma-separated frame ranges to blank out detector (e.g. '120:135,360:375') to demo World Model",
    )
    parser.add_argument(
        "--offline-refine",
        action="store_true",
        help="Apply offline Airborne + Occlusion Bridge refinement (refine_full_history) before rendering final video & CSV",
    )
    parser.add_argument("--out-video", default="demo_mobilenet_tracker.mp4")
    parser.add_argument("--out-csv", default="eval/mobilenet_track_near.csv")
    args = parser.parse_args()

    occ_ranges = []
    if args.simulate_occlusion.strip():
        for part in args.simulate_occlusion.split(","):
            part = part.strip()
            if ":" in part:
                a, b = part.split(":", 1)
                occ_ranges.append((int(a), int(b)))

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    max_frames = int(round(args.max_seconds * fps)) if args.max_seconds > 0 else 0

    if args.homography and args.homography.lower() != "auto":
        H = load_homography_matrix(args.homography)
    else:
        H_auto, sc, f_best = auto_calibrate_video_homography(args.video)
        if H_auto is not None:
            H = H_auto
            print(f"Auto Court Calibration ON: score={sc:.3f} (best frame={f_best}) via court calibration.py")
        else:
            H = _default_near_half_H(width, height)
            print("Auto Court Calibration fallback -> default trapezoid H")
    adapter = MobileNetSSDAdapter(weights_path=args.weights, score_thresh=args.score_thresh)
    feet_est = None
    if args.feet_weights and Path(args.feet_weights).exists():
        import torch
        from .config import TrackingConfig
        f_ckpt = torch.load(args.feet_weights, map_location="cpu")
        f_cfg = TrackingConfig(feet_base_ch=f_ckpt.get("base_ch", 16) if isinstance(f_ckpt, dict) else 16)
        feet_est = FeetEstimator(weights_path=args.feet_weights, config=f_cfg)
        print(f"Hybrid 2-stage ON: MobileNet-SSD + {args.feet_weights}")

    hybrid_adapter = HybridMobileNetFeetAdapter(adapter, feet_est)

    class _OcclusionWrapper:
        def __init__(self, inner, ranges):
            self.inner = inner
            self.ranges = ranges
            self.cur_idx = 0

        def predict(self, frame):
            for a, b in self.ranges:
                if a <= self.cur_idx < b:
                    return []
            return self.inner.predict(frame)

    wrapped_det = _OcclusionWrapper(hybrid_adapter, occ_ranges) if occ_ranges else hybrid_adapter
    tracker = SingleHalfCourtTracker(
        detector=wrapped_det,
        H_img_to_2d_cm=H,
        roi_y_top_cm=-15.0,
    )
    H_inv = np.linalg.inv(H)

    out_vid = Path(args.out_video)
    out_vid.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_vid), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    history = []
    feet_per_frame = []
    t_start = time.perf_counter()
    f_idx = 0

    if args.offline_refine:
        # Pass 1: Track all frames -> apply Offline Airborne + Occlusion Bridge
        while True:
            ok, frame = cap.read()
            if not ok or (max_frames > 0 and f_idx >= max_frames):
                break
            if occ_ranges:
                wrapped_det.cur_idx = f_idx
            ts = f_idx / fps
            rec = tracker.process_frame(frame, frame_idx=f_idx, timestamp=ts)
            history.append(rec)
            feet_per_frame.append(
                hybrid_adapter.last_feet.get(rec["bbox"]) if rec["bbox"] is not None else None
            )
            f_idx += 1
        history = refine_full_history(history)
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        f_idx = 0

    trail = []  # list of (ix, iy, mode) where mode in ('det', 'wm', 'jump')
    roi_pts = tracker.roi_polygon.astype(np.int32).reshape(-1, 1, 2)
    smooth_bbox = None
    bbox_miss = 0
    feet_used = 0
    jump_frames = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok or (max_frames > 0 and f_idx >= max_frames):
                break
            if args.offline_refine:
                rec = history[f_idx]
                cur_feet = feet_per_frame[f_idx]
            else:
                if occ_ranges:
                    wrapped_det.cur_idx = f_idx
                ts = f_idx / fps
                rec = tracker.process_frame(frame, frame_idx=f_idx, timestamp=ts)
                history.append(rec)
                cur_feet = (
                    hybrid_adapter.last_feet.get(rec["bbox"])
                    if rec["bbox"] is not None
                    else None
                )
            if rec["is_jumping"]:
                jump_frames += 1

            vis = frame.copy()
            # Draw ROI Polygon
            cv2.polylines(vis, [roi_pts], True, (255, 220, 0), 2, cv2.LINE_AA)

            # Speed-adaptive EMA BBox: steady when still, zero-lag when sprinting/lunging
            if rec["bbox"] is not None:
                cur_b = np.asarray(rec["bbox"], dtype=np.float64)
                if smooth_bbox is None or bbox_miss > 4:
                    smooth_bbox = cur_b
                else:
                    disp = float(np.max(np.abs(cur_b - smooth_bbox)))
                    if disp < 6.0:
                        alpha = 0.25
                    elif disp > 20.0:
                        alpha = 0.85
                    else:
                        alpha = 0.25 + (disp - 6.0) / 14.0 * 0.60
                    smooth_bbox = alpha * cur_b + (1.0 - alpha) * smooth_bbox
                bbox_miss = 0
            else:
                bbox_miss += 1

            # Draw BBox + exact L/R feet used to compute the midpoint fed into Kalman 2D
            foot_src = rec["source"].upper()
            if rec["source"].startswith("feet_"):
                feet_used += 1
            if smooth_bbox is not None and bbox_miss <= 3:
                x1, y1, x2, y2 = (int(round(v)) for v in smooth_bbox)
                if rec["is_predicted_by_world_model"]:
                    box_col = (0, 165, 255)
                elif rec["is_jumping"]:
                    box_col = (255, 0, 255)
                else:
                    box_col = (0, 255, 100)
                cv2.rectangle(vis, (x1, y1), (x2, y2), box_col, 2)

            if cur_feet is not None:
                valid_l, valid_r = cur_feet
                if valid_l is not None:
                    cv2.circle(vis, (int(round(valid_l[0])), int(round(valid_l[1]))), 6, (255, 220, 0), -1)
                if valid_r is not None:
                    cv2.circle(vis, (int(round(valid_r[0])), int(round(valid_r[1]))), 6, (0, 255, 0), -1)
                if valid_l is not None and valid_r is not None:
                    cv2.line(
                        vis,
                        (int(round(valid_l[0])), int(round(valid_l[1]))),
                        (int(round(valid_r[0])), int(round(valid_r[1]))),
                        (255, 255, 255),
                        1,
                    )

            if rec["court_xy"] is not None:
                # Re-project filtered court_xy back to image for visual confirmation
                cx, cy = rec["court_xy"]
                p_img = cv2.perspectiveTransform(
                    np.array([[[cx, cy]]], dtype=np.float64), H_inv
                )[0, 0]
                ix, iy = int(round(p_img[0])), int(round(p_img[1]))
                mode = (
                    "wm"
                    if rec["is_predicted_by_world_model"]
                    else ("jump" if rec["is_jumping"] else "det")
                )
                trail.append((ix, iy, mode))
                if len(trail) > 45:
                    trail.pop(0)
                for k in range(1, len(trail)):
                    px0, py0, _ = trail[k - 1]
                    px1, py1, m1 = trail[k]
                    tcol = (
                        (0, 165, 255)
                        if m1 == "wm"
                        else ((255, 0, 255) if m1 == "jump" else (0, 200, 255))
                    )
                    cv2.line(vis, (px0, py0), (px1, py1), tcol, 2, cv2.LINE_AA)
                dot_col = (
                    (0, 165, 255)
                    if mode == "wm"
                    else ((255, 0, 255) if mode == "jump" else (0, 0, 255))
                )
                cv2.circle(vis, (ix, iy), 7, dot_col, -1)
                cv2.circle(vis, (ix, iy), 9, (255, 255, 255), 2)

            elapsed = max(1e-6, time.perf_counter() - t_start)
            if rec["is_predicted_by_world_model"]:
                mode_txt = "WORLD_MODEL (OCCLUSION)"
            elif rec["is_jumping"]:
                mode_txt = f"AIRBORNE_GATE/{foot_src}"
            else:
                mode_txt = f"DETECTED/{foot_src}"
            coord_txt = f"({rec['court_xy'][0]:.0f},{rec['court_xy'][1]:.0f})cm" if rec["court_xy"] else "N/A"
            cv2.rectangle(vis, (0, 0), (width, 40), (20, 20, 20), -1)
            cv2.putText(
                vis,
                f"MobileNet+FeetUNet | {mode_txt} | {coord_txt} | {(f_idx+1)/elapsed:.1f} FPS",
                (14, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.72,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            writer.write(vis)
            f_idx += 1
    finally:
        cap.release()
        writer.release()

    n_csv = export_heatmap_csv(history, args.out_csv)
    n_wm = sum(1 for r in history if r["is_predicted_by_world_model"])
    total_t = max(1e-6, time.perf_counter() - t_start)
    print(
        f"Done! {f_idx} frames @ {f_idx/total_t:.1f} FPS | "
        f"feet_unet_used={feet_used} | jump_frames={jump_frames} | world_model_predicted={n_wm} | CSV rows={n_csv} -> {Path(args.out_csv).resolve()}"
    )
    print(f"Saved video -> {out_vid.resolve()}")


if __name__ == "__main__":
    main()
