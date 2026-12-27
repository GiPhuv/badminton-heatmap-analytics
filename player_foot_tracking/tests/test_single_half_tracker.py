"""Unit tests for universal SingleHalfCourtTracker, adapters, ROI Polygon, and world_model."""

from __future__ import annotations

import csv
import sys
import tempfile
from pathlib import Path

import numpy as np

_PKG_ROOT = Path(__file__).resolve().parents[2]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from player_foot_tracking.core.adapters import CallableAdapter, normalize_detections
from player_foot_tracking.core.single_half_tracker import (
    HALF_COURT_H_CM,
    HALF_COURT_W_CM,
    SingleHalfCourtTracker,
    export_heatmap_csv,
    refine_single_half_history,
)


def test_adapter_normalizes_bbox_mask_and_foot() -> None:
    dummy_mask = np.zeros((224, 384), dtype=np.float32)
    dummy_mask[110:200, 170:215] = 0.95  # clear player mask

    raw = [
        {"bbox": [100, 200, 160, 420], "score": 0.92},
        {"foot_point": (320.5, 510.2), "score": 0.88},
        {"mask": dummy_mask},
    ]
    dets = normalize_detections(raw, (720, 1280))
    assert len(dets) == 3, f"Expected 3 normalized detections, got {len(dets)}"
    sources = {d.source for d in dets}
    assert {"bbox", "foot", "mask"}.issubset(sources), f"Unexpected sources: {sources}"
    print("[PASS] normalize_detections handles BBox + Foot keypoint + Mask seamlessly")


def test_roi_polygon_and_post_homography_filtering() -> None:
    # Identity H: image coords == half-court cm (610 x 670)
    H = np.eye(3, dtype=np.float64)
    fake_frame = np.zeros((720, 1280, 3), dtype=np.uint8)

    def fake_detector(_frame):
        return [
            {"bbox": [-80, 100, -10, 320], "score": 0.99},   # umpire left of court -> reject
            {"bbox": [750, 200, 820, 420], "score": 0.98},   # spectator right -> reject
            {"bbox": [260, -250, 340, -60], "score": 0.97},  # opponent far half -> reject
            {"bbox": [260, 250, 340, 450], "score": 0.85},   # true near player (foot at 300, 450)
        ]

    tracker = SingleHalfCourtTracker(detector=CallableAdapter(fake_detector), H_img_to_2d_cm=H)
    res = tracker.process_frame(fake_frame, frame_idx=0, timestamp=0.0)
    assert not res["is_occluded"]
    assert res["court_xy"] is not None
    x, y = res["court_xy"]
    assert abs(x - 300.0) < 1e-3 and abs(y - 450.0) < 1e-3
    print(f"[PASS] ROI Polygon + Homography rejected umpire/spectator/opponent -> kept ({x:.1f}, {y:.1f})")


def test_kalman_and_world_model_occlusion_rollout() -> None:
    H = np.eye(3, dtype=np.float64)
    fake_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    step_box = {"idx": 0}

    def fake_detector(_frame):
        i = step_box["idx"]
        # Frames 0..9: visible player moving toward center-right
        if i <= 9:
            cx = 160.0 + i * 18.0
            cy = 520.0 - i * 8.0
            return [{"foot_point": (cx, cy), "score": 0.9}]
        # Frames 10..24 (15 frames = 1.5s): OCCLUDED / LOST!
        if 10 <= i <= 24:
            return []
        # Frames 25..29: re-acquired smoothly
        return [{"foot_point": (310.0, 360.0), "score": 0.92}]

    tracker = SingleHalfCourtTracker(detector=CallableAdapter(fake_detector), H_img_to_2d_cm=H)
    history = []
    for i in range(30):
        step_box["idx"] = i
        rec = tracker.process_frame(fake_frame, frame_idx=i, timestamp=i * 0.1)
        history.append(rec)

    # Verify world_model predicted all 15 occluded frames strictly inside court bounds
    occ = history[10:25]
    assert all(r["is_occluded"] and r["is_predicted_by_world_model"] for r in occ)
    for r in occ:
        x, y = r["court_xy"]
        assert -25.0 <= x <= HALF_COURT_W_CM + 25.0
        assert -25.0 <= y <= HALF_COURT_H_CM + 25.0

    # Verify re-acquisition succeeds cleanly
    assert not history[25]["is_occluded"]

    # Verify CSV export for heatmap-engine.py
    with tempfile.TemporaryDirectory() as tmp:
        csv_p = Path(tmp) / "track.csv"
        n_rows = export_heatmap_csv(history, csv_p)
        assert n_rows == 30
        with csv_p.open("r", encoding="utf-8") as f:
            rows = list(csv.reader(f))
        assert rows[0] == ["t", "x_cm", "y_cm", "is_occluded"]
        assert len(rows) == 31
    print("[PASS] Kalman 2D + world_model imagined 15 occluded frames smoothly + CSV exported")


def test_airborne_gate_before_vs_after() -> None:
    # Realistic broadcast perspective scale: 1 px vertical shift ~= 2.8 cm on court
    y_scale = 2.8
    H = np.diag([1.0, y_scale, 1.0]).astype(np.float64)
    fake_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    air_dy = [-22, -38, -50, -54, -44, -28, -16, -9]  # 8 airborne frames (px)
    y0_px = 540.0 / y_scale
    y1_px = 510.0 / y_scale

    def make_seq():
        step = {"i": 0}
        def det(_frame):
            i = step["i"]
            if i <= 9:
                fy = y0_px
            elif 10 <= i <= 17:
                fy = y0_px + air_dy[i - 10]
            else:
                fy = y1_px  # landed 30 cm closer to net
            return [{"bbox": [260.0, fy - 180.0, 340.0, fy], "foot_point": (300.0, fy), "score": 0.92}]
        return step, det

    # OFF (Before)
    s_off, d_off = make_seq()
    tr_off = SingleHalfCourtTracker(CallableAdapter(d_off), H, enable_airborne_gate=False)
    h_off = []
    for i in range(25):
        s_off["i"] = i
        h_off.append(tr_off.process_frame(fake_frame, i, i * 0.1))

    # ON (After)
    s_on, d_on = make_seq()
    tr_on = SingleHalfCourtTracker(CallableAdapter(d_on), H, enable_airborne_gate=True)
    h_on = []
    for i in range(25):
        s_on["i"] = i
        h_on.append(tr_on.process_frame(fake_frame, i, i * 0.1))
    h_ref = refine_single_half_history(h_on)

    # During jump frames 10..17: OFF drifts down toward y=486, while ON flags jumping & holds takeoff!
    assert all(h_on[i]["is_jumping"] for i in range(10, 18))
    min_y_off = min(h_off[i]["court_xy"][1] for i in range(10, 18))
    min_y_on = min(h_on[i]["court_xy"][1] for i in range(10, 18))
    assert min_y_on > min_y_off + 15.0, f"Expected ON ({min_y_on:.1f}) to suppress drift vs OFF ({min_y_off:.1f})"

    # Offline refined should lie strictly on straight line from (300, 540) to (300, 510)
    max_ref_err = 0.0
    for i in range(10, 18):
        frac = (i - 9) / float(18 - 9)
        ideal_y = 540.0 + frac * (510.0 - 540.0)
        max_ref_err = max(max_ref_err, abs(h_ref[i]["court_xy"][1] - ideal_y))
    assert max_ref_err < 5.0, f"Refined error too large: {max_ref_err:.2f} cm"
    print(f"[PASS] Airborne Gate OFF vs ON: drift suppressed (min_y {min_y_off:.1f} -> {min_y_on:.1f} cm), offline err={max_ref_err:.2f} cm")


if __name__ == "__main__":
    test_adapter_normalizes_bbox_mask_and_foot()
    test_roi_polygon_and_post_homography_filtering()
    test_kalman_and_world_model_occlusion_rollout()
    test_airborne_gate_before_vs_after()
    print("\nALL SINGLE-HALF TRACKER TESTS PASSED!")
