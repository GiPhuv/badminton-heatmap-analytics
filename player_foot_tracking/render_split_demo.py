"""Render a publication-grade split-screen demo video (< 2 min):
Left  (1280x720): Full tracked match video (MobileNet-SSD + TinyUNet v2 + Airborne Gate + World Model)
Right ( 520x720): Live accumulating 2D BWF Half-Court KDE Heatmap + synced player dot + live stats.

Usage:
    python -m player_foot_tracking.render_split_demo \
        --video "1225.mp4" \
        --homography "eval/homography_1225.json" \
        --max-seconds 115 \
        --out-video "demo_split_1225_final.mp4" \
        --out-csv "eval/track_1225_full_2min.csv"
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import torch

from .config import TrackingConfig
from .core.adapters import MobileNetSSDAdapter
from .core.court_auto_calib import (
    CourtSceneVerifier,
    DynamicCourtHomographyTracker,
    auto_calibrate_video_homography,
)
from .core.feet_estimator import FeetEstimator
from .core.single_half_tracker import (
    HALF_COURT_H_CM,
    HALF_COURT_W_CM,
    SingleHalfCourtTracker,
    export_heatmap_csv,
    load_homography_matrix,
    refine_full_history,
)
from .run_mobilenet_tracker import HybridMobileNetFeetAdapter, _default_near_half_H


def _build_bwf_court_canvas(
    panel_w: int = 520,
    panel_h: int = 720,
) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """Draw a clean BWF half-court canvas and return (base_bgr, (ox, oy, cw, ch))."""
    canvas = np.full((panel_h, panel_w, 3), (28, 34, 30), dtype=np.uint8)

    # Court rectangle inside the right panel
    ox, oy = 45, 76
    cw = panel_w - 2 * ox  # 430 px -> 610 cm
    ch = int(round(cw * (HALF_COURT_H_CM / HALF_COURT_W_CM)))  # ~472 px -> 670 cm

    # Green BWF court surface
    cv2.rectangle(canvas, (ox - 12, oy - 12), (ox + cw + 12, oy + ch + 12), (72, 118, 56), -1)
    cv2.rectangle(canvas, (ox, oy), (ox + cw, oy + ch), (82, 134, 62), -1)

    def cm2px(x_cm: float, y_cm: float) -> Tuple[int, int]:
        px = ox + int(round((x_cm / HALF_COURT_W_CM) * cw))
        py = oy + int(round((y_cm / HALF_COURT_H_CM) * ch))
        return px, py

    # Header bar
    cv2.rectangle(canvas, (0, 0), (panel_w, 46), (20, 20, 20), -1)
    cv2.putText(
        canvas,
        "LIVE 2D BWF HEATMAP (610 x 670 cm)",
        (24, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "NET (0 cm)",
        (ox + cw // 2 - 44, oy - 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (120, 255, 255),
        1,
        cv2.LINE_AA,
    )

    # White BWF lines (drawn cleanly later on top of heatmap too via helper)
    return canvas, (ox, oy, cw, ch)


def _draw_bwf_lines(img: np.ndarray, rect: Tuple[int, int, int, int]) -> None:
    ox, oy, cw, ch = rect

    def cm2px(x_cm: float, y_cm: float) -> Tuple[int, int]:
        return (
            ox + int(round((x_cm / HALF_COURT_W_CM) * cw)),
            oy + int(round((y_cm / HALF_COURT_H_CM) * ch)),
        )

    white = (245, 245, 245)
    # Outer doubles court
    cv2.rectangle(img, cm2px(0, 0), cm2px(610, 670), white, 2, cv2.LINE_AA)
    # Net line (cyan-yellow accent at top)
    cv2.line(img, cm2px(0, 0), cm2px(610, 0), (0, 240, 255), 3, cv2.LINE_AA)
    # Short service line (198 cm)
    cv2.line(img, cm2px(0, 198), cm2px(610, 198), white, 2, cv2.LINE_AA)
    # Doubles long service line (594 cm)
    cv2.line(img, cm2px(0, 594), cm2px(610, 594), white, 2, cv2.LINE_AA)
    # Singles sidelines (46 cm, 564 cm)
    cv2.line(img, cm2px(46, 0), cm2px(46, 670), white, 2, cv2.LINE_AA)
    cv2.line(img, cm2px(564, 0), cm2px(564, 670), white, 2, cv2.LINE_AA)
    # Center service line (305 cm, from short service line to baseline)
    cv2.line(img, cm2px(305, 198), cm2px(305, 670), white, 2, cv2.LINE_AA)


def main() -> None:
    parser = argparse.ArgumentParser(description="Split-screen Left=Tracking | Right=Live 2D Heatmap")
    parser.add_argument("--video", required=True)
    parser.add_argument("--weights", default="weights/mobilenet_ssd_focal_best.pth")
    parser.add_argument("--feet-weights", default="weights/feet_mini_unet_v2.pth")
    parser.add_argument("--homography", default="auto", help="'auto' (per-frame TemporalCourtTracker from map/court calibration.py) or path to homography.json")
    parser.add_argument(
        "--static-court",
        action="store_true",
        help="Optional: lock 1 median Homography across 28 frames instead of per-frame dynamic TemporalCourtTracker",
    )
    parser.add_argument("--score-thresh", type=float, default=0.40)
    parser.add_argument("--max-seconds", type=float, default=115.0)
    parser.add_argument("--out-video", default="demo_split_1225_final.mp4")
    parser.add_argument("--out-csv", default="eval/track_1225_full_2min.csv")
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    max_frames = min(total_frames, int(round(args.max_seconds * fps))) if args.max_seconds > 0 else total_frames

    use_dynamic = (
        not args.static_court
        and (not args.homography or args.homography.lower() == "auto")
    )
    dyn_court = DynamicCourtHomographyTracker() if use_dynamic else None
    ref_frame_idx = min(100, max(0, total_frames - 1))
    if use_dynamic:
        H = _default_near_half_H(width, height)
        scene_verifier = None
        print("Dynamic Court Calibration ON (DEFAULT): per-frame TemporalCourtTracker via map/court calibration.py")
    else:
        if args.homography and args.homography.lower() != "auto" and Path(args.homography).exists():
            H = load_homography_matrix(args.homography)
        else:
            H_auto, sc, f_best = auto_calibrate_video_homography(args.video)
            if H_auto is not None:
                H = H_auto
                ref_frame_idx = f_best
                print(f"Auto Court Calibration ON: score={sc:.3f} (best frame={f_best}) via court calibration.py")
            else:
                H = _default_near_half_H(width, height)
                print("Auto Court Calibration fallback -> default trapezoid H")

        # Build ultra-fast NO_COURT Auto-Cut verifier from reference court frame
        cap.set(cv2.CAP_PROP_POS_FRAMES, ref_frame_idx)
        ok_ref, ref_frame = cap.read()
        scene_verifier = (
            CourtSceneVerifier(ref_frame, H, court_w=HALF_COURT_W_CM, court_h=HALF_COURT_H_CM)
            if ok_ref and ref_frame is not None
            else None
        )
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    H_inv = np.linalg.inv(H)

    adapter = MobileNetSSDAdapter(weights_path=args.weights, score_thresh=args.score_thresh)
    feet_est = None
    if args.feet_weights and Path(args.feet_weights).exists():
        f_ckpt = torch.load(args.feet_weights, map_location="cpu")
        f_cfg = TrackingConfig(feet_base_ch=f_ckpt.get("base_ch", 16) if isinstance(f_ckpt, dict) else 16)
        feet_est = FeetEstimator(weights_path=args.feet_weights, config=f_cfg)
        print(f"Hybrid 2-stage ON: MobileNet-SSD + {args.feet_weights}")

    hybrid_adapter = HybridMobileNetFeetAdapter(adapter, feet_est)
    # Disable blind online Airborne Gate in Pass 1: offline Parabolic Gate (with head-lift +
    # perspective-height guard) runs in refine_full_history() with ~0% false positives!
    tracker = SingleHalfCourtTracker(
        detector=hybrid_adapter,
        H_img_to_2d_cm=H,
        roi_y_top_cm=-15.0,
        enable_airborne_gate=False,
    )

    # Pass 1: Track all frames -> offline Parabolic Airborne Gate + Occlusion Bridge + Savitzky-Golay
    print(f"Pass 1/2: Tracking {max_frames} frames ({max_frames/fps:.1f}s) of {args.video} ...")
    t0 = time.perf_counter()
    history = []
    feet_per_frame = []
    H_inv_per_frame = []
    no_court_frames = 0
    f_idx = 0
    while f_idx < max_frames:
        ok, frame = cap.read()
        if not ok:
            break

        cur_is_court = True
        cur_H_inv = H_inv
        if dyn_court is not None:
            H_dyn, cur_is_court, _ = dyn_court.update(frame)
            if cur_is_court and H_dyn is not None:
                tracker.update_homography(H_dyn, recompute_roi=True)
                cur_H_inv = np.linalg.inv(H_dyn)
            else:
                cur_is_court = False
                cur_H_inv = None
        elif scene_verifier is not None:
            cur_is_court, _ = scene_verifier.is_court_frame(frame)

        if not cur_is_court:
            tracker.reset_state()
            no_court_frames += 1
            history.append(
                {
                    "frame_idx": int(f_idx),
                    "timestamp": float(f_idx / fps),
                    "bbox": None,
                    "foot_img": None,
                    "score": 0.0,
                    "source": "no_court",
                    "court_xy_raw": None,
                    "court_xy": None,
                    "is_jumping": False,
                    "is_occluded": False,
                    "is_predicted_by_world_model": False,
                    "is_no_court": True,
                }
            )
            feet_per_frame.append(None)
            H_inv_per_frame.append(None)
            f_idx += 1
            continue

        rec = tracker.process_frame(frame, frame_idx=f_idx, timestamp=f_idx / fps)
        rec["is_no_court"] = False
        history.append(rec)
        feet_per_frame.append(
            hybrid_adapter.last_feet.get(rec["bbox"]) if rec["bbox"] is not None else None
        )
        H_inv_per_frame.append(cur_H_inv)
        f_idx += 1
        if f_idx % 500 == 0:
            print(f"  Tracked {f_idx}/{max_frames} frames ({f_idx/(time.perf_counter()-t0):.1f} FPS)")

    history = refine_full_history(history)
    n_csv = export_heatmap_csv(history, args.out_csv)
    print(
        f"Pass 1 done in {time.perf_counter()-t0:.1f}s | no_court_skipped={no_court_frames} | "
        f"Exported {n_csv} CSV rows -> {args.out_csv}"
    )

    # Pass 2: Render Split-Screen Video (Left=1280x720, Right=520x720 -> Total=1800x720)
    panel_w = 520
    out_w = width + panel_w
    out_h = height
    base_right, court_rect = _build_bwf_court_canvas(panel_w=panel_w, panel_h=out_h)
    ox, oy, cw, ch = court_rect

    # Accumulator grid on court interior (downscaled 2x for fast smooth KDE)
    grid_w, grid_h = cw // 2, ch // 2
    accum = np.zeros((grid_h, grid_w), dtype=np.float32)

    out_vid = Path(args.out_video)
    out_vid.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_vid), cv2.VideoWriter_fourcc(*"mp4v"), fps, (out_w, out_h))

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    # Precompute FULL 9-line BWF half-court wireframe (matches map/court calibration.py style!)
    bwf_wireframe_cm = [
        ((-120.0, 0.0), (HALF_COURT_W_CM + 120.0, 0.0)),  # Net floor line extending to posts
        ((0.0, 0.0), (0.0, HALF_COURT_H_CM)),             # Left outer doubles sideline
        ((HALF_COURT_W_CM, 0.0), (HALF_COURT_W_CM, HALF_COURT_H_CM)),  # Right outer doubles sideline
        ((0.0, HALF_COURT_H_CM), (HALF_COURT_W_CM, HALF_COURT_H_CM)),  # Back baseline
        ((46.0, 0.0), (46.0, HALF_COURT_H_CM)),           # Left singles sideline
        ((564.0, 0.0), (564.0, HALF_COURT_H_CM)),         # Right singles sideline
        ((0.0, 198.0), (HALF_COURT_W_CM, 198.0)),         # Short service line
        ((0.0, 594.0), (HALF_COURT_W_CM, 594.0)),         # Doubles long service line
        ((305.0, 198.0), (305.0, HALF_COURT_H_CM)),       # Center service line
    ]
    wireframe_px = []
    for p1, p2 in bwf_wireframe_cm:
        pts = cv2.perspectiveTransform(np.array([[p1, p2]], dtype=np.float64), H_inv)[0]
        wireframe_px.append(
            (tuple(np.round(pts[0]).astype(int)), tuple(np.round(pts[1]).astype(int)))
        )
    smooth_bbox = None
    bbox_miss = 0
    trail_img: List[Tuple[int, int, str]] = []
    trail_2d: List[Tuple[int, int]] = []
    total_dist_m = 0.0
    prev_xy = None
    front_cnt = mid_cnt = back_cnt = 0
    feet_used = jump_frames = wm_frames = 0

    print(f"Pass 2/2: Rendering split-screen video {out_w}x{out_h} -> {out_vid} ...")
    t1 = time.perf_counter()
    for i in range(len(history)):
        ok, frame = cap.read()
        if not ok:
            break
        rec = history[i]
        cur_feet = feet_per_frame[i]
        if rec["source"].startswith("feet_"):
            feet_used += 1
        if rec["is_jumping"]:
            jump_frames += 1
        if rec["is_predicted_by_world_model"]:
            wm_frames += 1

        # ---- LEFT PANEL: Tracked video ----
        left = frame.copy()
        is_no_court = bool(rec.get("is_no_court", False))
        cur_H_inv = H_inv_per_frame[i] if H_inv_per_frame[i] is not None else H_inv
        if is_no_court:
            smooth_bbox = None
            bbox_miss = 99
            trail_img.clear()
            trail_2d.clear()
            prev_xy = None
        else:
            if use_dynamic and H_inv_per_frame[i] is not None:
                for p1, p2 in bwf_wireframe_cm:
                    pts = cv2.perspectiveTransform(np.array([[p1, p2]], dtype=np.float64), cur_H_inv)[0]
                    cv2.line(
                        left,
                        tuple(np.round(pts[0]).astype(int)),
                        tuple(np.round(pts[1]).astype(int)),
                        (238, 211, 34),
                        2,
                        cv2.LINE_AA,
                    )
            else:
                for p1_px, p2_px in wireframe_px:
                    cv2.line(left, p1_px, p2_px, (238, 211, 34), 2, cv2.LINE_AA)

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
            box_col = (
                (0, 165, 255)
                if rec["is_predicted_by_world_model"]
                else ((255, 0, 255) if rec["is_jumping"] else (0, 255, 100))
            )
            cv2.rectangle(left, (x1, y1), (x2, y2), box_col, 2)

        if cur_feet is not None:
            vl, vr = cur_feet
            if vl is not None:
                cv2.circle(left, (int(round(vl[0])), int(round(vl[1]))), 5, (255, 220, 0), -1)
            if vr is not None:
                cv2.circle(left, (int(round(vr[0])), int(round(vr[1]))), 5, (0, 255, 0), -1)
            if vl is not None and vr is not None:
                cv2.line(
                    left,
                    (int(round(vl[0])), int(round(vl[1]))),
                    (int(round(vr[0])), int(round(vr[1]))),
                    (255, 255, 255),
                    1,
                )

        # ---- RIGHT PANEL: Live 2D Heatmap ----
        right = base_right.copy()
        speed_ms = 0.0
        cur_px_2d = None

        if rec["court_xy"] is not None and not is_no_court:
            # Keep unclamped coords for left-video projection (follows player even stepping outside sidelines)
            raw_cx, raw_cy = float(rec["court_xy"][0]), float(rec["court_xy"][1])
            cx = float(np.clip(raw_cx, 0.0, HALF_COURT_W_CM))
            cy = float(np.clip(raw_cy, 0.0, HALF_COURT_H_CM))

            # Stats
            if prev_xy is not None:
                step_m = float(np.hypot(cx - prev_xy[0], cy - prev_xy[1])) / 100.0
                if step_m < 0.6:
                    total_dist_m += step_m
                    speed_ms = step_m * fps
            prev_xy = (cx, cy)

            if cy < 223.3:
                front_cnt += 1
            elif cy < 446.6:
                mid_cnt += 1
            else:
                back_cnt += 1

            # Project UNCLAMPED court_xy back to left panel using this frame's exact H_inv
            p_img = cv2.perspectiveTransform(np.array([[[raw_cx, raw_cy]]], dtype=np.float64), cur_H_inv)[0, 0]
            ix, iy = int(round(p_img[0])), int(round(p_img[1]))
            mode = "wm" if rec["is_predicted_by_world_model"] else ("jump" if rec["is_jumping"] else "det")
            trail_img.append((ix, iy, mode))
            if len(trail_img) > 40:
                trail_img.pop(0)
            for k in range(1, len(trail_img)):
                px0, py0, _ = trail_img[k - 1]
                px1, py1, m1 = trail_img[k]
                tcol = (0, 165, 255) if m1 == "wm" else ((255, 0, 255) if m1 == "jump" else (0, 215, 255))
                cv2.line(left, (px0, py0), (px1, py1), tcol, 2, cv2.LINE_AA)
            dot_col = (0, 165, 255) if mode == "wm" else ((255, 0, 255) if mode == "jump" else (0, 0, 255))
            cv2.circle(left, (ix, iy), 7, dot_col, -1)
            cv2.circle(left, (ix, iy), 9, (255, 255, 255), 2)

            # Accumulate on 2D heatmap grid
            gx = int(np.clip(round((cx / HALF_COURT_W_CM) * (grid_w - 1)), 0, grid_w - 1))
            gy = int(np.clip(round((cy / HALF_COURT_H_CM) * (grid_h - 1)), 0, grid_h - 1))
            accum[gy, gx] += 1.0

            cur_px_2d = (
                ox + int(round((cx / HALF_COURT_W_CM) * cw)),
                oy + int(round((cy / HALF_COURT_H_CM) * ch)),
            )
            trail_2d.append(cur_px_2d)
            if len(trail_2d) > 35:
                trail_2d.pop(0)

        # Render crisp fine-detail BWF multi-hotspot KDE heatmap (log-compressed)
        if accum.max() > 0:
            kde = cv2.GaussianBlur(accum, (0, 0), sigmaX=4.5, sigmaY=4.5)
            kmax = float(kde.max())
            if kmax > 1e-6:
                norm_vis = np.log1p(kde * 6.0) / np.log1p(kmax * 6.0)
                norm_vis = np.clip(norm_vis, 0.0, 1.0)
                # Classic JET palette with lighter, softer outer edge opacity
                heat_u8 = np.clip((0.08 + 0.90 * norm_vis) * 255.0, 0, 255).astype(np.uint8)
                heat_color = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
                heat_big = cv2.resize(heat_color, (cw, ch), interpolation=cv2.INTER_LINEAR)
                norm_big = cv2.resize(norm_vis.astype(np.float32), (cw, ch), interpolation=cv2.INTER_LINEAR)
                alpha_map = np.where(
                    norm_big >= 0.08,
                    np.clip(0.28 + 0.56 * norm_big, 0.0, 0.84),
                    0.0,
                ).astype(np.float32)
                roi_bg = right[oy : oy + ch, ox : ox + cw].astype(np.float32)
                blended = roi_bg * (1.0 - alpha_map[..., None]) + heat_big.astype(np.float32) * alpha_map[..., None]
                right[oy : oy + ch, ox : ox + cw] = np.clip(blended, 0, 255).astype(np.uint8)

        _draw_bwf_lines(right, court_rect)

        # Draw live trajectory tail + current dot on 2D court
        for k in range(1, len(trail_2d)):
            cv2.line(right, trail_2d[k - 1], trail_2d[k], (255, 255, 255), 2, cv2.LINE_AA)
        if cur_px_2d is not None:
            c2d = (0, 165, 255) if rec["is_predicted_by_world_model"] else ((255, 0, 255) if rec["is_jumping"] else (0, 0, 255))
            cv2.circle(right, cur_px_2d, 7, c2d, -1)
            cv2.circle(right, cur_px_2d, 9, (255, 255, 255), 2)

        # Bottom live stats card on right panel
        sy = oy + ch + 28
        tot_z = max(1, front_cnt + mid_cnt + back_cnt)
        fp, mp, bp = front_cnt * 100.0 / tot_z, mid_cnt * 100.0 / tot_z, back_cnt * 100.0 / tot_z
        cv2.rectangle(right, (24, sy), (panel_w - 24, out_h - 16), (38, 44, 40), -1)
        cv2.rectangle(right, (24, sy), (panel_w - 24, out_h - 16), (90, 110, 95), 1)
        t_sec = i / fps
        mm, ss = int(t_sec // 60), t_sec % 60
        cv2.putText(
            right,
            f"Time: {mm:02d}:{ss:04.1f}  |  Dist: {total_dist_m:5.1f} m",
            (38, sy + 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            right,
            f"Front: {fp:4.1f}%   Mid: {mp:4.1f}%   Back: {bp:4.1f}%",
            (38, sy + 58),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (150, 240, 180),
            1,
            cv2.LINE_AA,
        )
        status_txt = (
            "NO_COURT: CUTAWAY SKIPPED"
            if is_no_court
            else (
                "AIRBORNE GATE: FROZEN ON FLOOR"
                if rec["is_jumping"]
                else ("WORLD MODEL: OCCLUSION BRIDGE" if rec["is_predicted_by_world_model"] else "TRACKING: MobileNet-SSD + TinyUNet v2")
            )
        )
        st_col = (
            (180, 180, 180)
            if is_no_court
            else ((255, 120, 255) if rec["is_jumping"] else ((0, 185, 255) if rec["is_predicted_by_world_model"] else (120, 255, 140)))
        )
        cv2.putText(
            right,
            status_txt,
            (38, sy + 88),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            st_col,
            1,
            cv2.LINE_AA,
        )

        # Left HUD bar
        cv2.rectangle(left, (0, 0), (width, 46), (20, 20, 20), -1)
        mode_lbl = (
            "NO_COURT (SKIPPED)"
            if is_no_court
            else ("AIRBORNE_GATE" if rec["is_jumping"] else ("WORLD_MODEL" if rec["is_predicted_by_world_model"] else "TRACKED"))
        )
        coord_lbl = f"({rec['court_xy'][0]:.0f}, {rec['court_xy'][1]:.0f}) cm" if rec["court_xy"] else "N/A"
        cv2.putText(
            left,
            f"MobileNet-SSD + TinyUNet v2 (Scratch) | {mode_lbl} | {coord_lbl} | {mm:02d}:{ss:04.1f}",
            (16, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.68,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

        combined = np.hstack([left, right])
        writer.write(combined)

    cap.release()
    writer.release()
    print(
        f"DONE! {len(history)} frames ({len(history)/fps:.1f}s) rendered in {time.perf_counter()-t1:.1f}s | "
        f"feet_unet={feet_used} | jump_frames={jump_frames} | wm_frames={wm_frames}"
    )
    print(f"Saved split-screen demo -> {out_vid.resolve()}")


if __name__ == "__main__":
    main()
