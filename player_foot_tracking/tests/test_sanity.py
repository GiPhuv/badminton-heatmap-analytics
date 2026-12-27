"""Sanity unit tests for player_foot_tracking (run with pytest or python)."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

# Ensure package parent directory is on sys.path when executed directly
_PKG_ROOT = Path(__file__).resolve().parents[2]
if str(_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(_PKG_ROOT))

from player_foot_tracking.core.feet_estimator import (
    extract_subpixel_peak,
    inverse_letterbox,
    letterbox_resize,
)
from player_foot_tracking.core.jump_handler import (
    PlayerKinematicsTracker,
    refine_airborne_segments,
)
from player_foot_tracking.core.player_detector import PlayerCandidate
from player_foot_tracking.core.player_tracker import (
    export_refined_trajectory,
    select_two_players,
)
from player_foot_tracking.models import (
    build_feet_net,
    build_player_net,
    count_parameters,
)
from player_foot_tracking.training.dataset_feet import generate_gaussian_heatmap
from player_foot_tracking.training.losses import BCEDiceLoss, WeightedHeatmapMSELoss


def test_player_net_forward_and_params() -> None:
    model = build_player_net(input_mode="5ch", base_ch=16)
    model.eval()
    x = torch.randn(2, 5, 224, 384)
    with torch.no_grad():
        y = model(x)
    assert y.shape == (2, 1, 224, 384), f"Unexpected player_net output shape: {y.shape}"
    n_params = count_parameters(model)
    assert n_params < 2_000_000, f"player_net too heavy: {n_params:,} params"

    # Also verify loss runs cleanly on raw logits
    criterion = BCEDiceLoss()
    target = (torch.rand(2, 1, 224, 384) > 0.8).float()
    loss = criterion(y, target)
    assert torch.isfinite(loss)
    print(f"[PASS] player_net shape={tuple(y.shape)}, params={n_params:,}, loss={loss.item():.4f}")


def test_feet_net_forward_and_loss() -> None:
    model = build_feet_net(base_ch=16)
    model.eval()
    x = torch.randn(2, 3, 128, 64)
    with torch.no_grad():
        y = model(x)
    assert y.shape == (2, 2, 128, 64), f"Unexpected feet_net output shape: {y.shape}"
    n_params = count_parameters(model)
    assert n_params < 2_000_000, f"feet_net too heavy: {n_params:,} params"

    criterion = WeightedHeatmapMSELoss(pos_weight=10.0, pos_thresh=0.1)
    gt = torch.zeros(2, 2, 128, 64)
    gt[:, 0] = torch.from_numpy(generate_gaussian_heatmap(128, 64, 22.0, 110.0, sigma=3.0))
    gt[:, 1] = torch.from_numpy(generate_gaussian_heatmap(128, 64, 42.0, 112.0, sigma=3.0))
    loss = criterion(y, gt)
    assert torch.isfinite(loss)

    # Also check subpixel extraction accuracy (5x5 CoM truncates sigma=3.0 tails slightly: ~0.24 px)
    hm = generate_gaussian_heatmap(128, 64, 24.3, 108.7, sigma=3.0)
    fx, fy, conf = extract_subpixel_peak(hm, window=5)
    assert abs(fx - 24.3) < 0.3 and abs(fy - 108.7) < 0.3 and conf > 0.9
    print(f"[PASS] feet_net shape={tuple(y.shape)}, params={n_params:,}, subpixel=({fx:.2f}, {fy:.2f})")


def test_letterbox_roundtrip() -> None:
    shapes = [
        (240, 80),   # Tall narrow standing pose
        (100, 180),  # Wide low lunging/diving pose
        (128, 64),   # Exact match
        (311, 137),  # Odd arbitrary dimensions
        (75, 75),    # Square crop
    ]
    for h, w in shapes:
        img = np.zeros((h, w, 3), dtype=np.uint8)
        canvas, meta = letterbox_resize(img, target_h=128, target_w=64)
        assert canvas.shape == (128, 64, 3)

        for ox, oy in [(0.0, 0.0), (w * 0.5, h * 0.5), (w - 1.0, h - 1.0), (w * 0.37, h * 0.89)]:
            lx = ox * meta["scale_x"] + meta["pad_left"]
            ly = oy * meta["scale_y"] + meta["pad_top"]
            rx, ry = inverse_letterbox(lx, ly, meta, offset_xy=(120.0, 45.0))
            err = max(abs(rx - (ox + 120.0)), abs(ry - (oy + 45.0)))
            assert err < 1e-4, f"Letterbox roundtrip error {err} >= 1e-4 for shape {(h, w)}"
    print(f"[PASS] letterbox_resize + inverse_letterbox roundtrip (<1e-4 px across {len(shapes)} ratios)")


def test_select_two_players_funnel() -> None:
    # Identity homography so image coordinates == court cm directly
    H_id = np.eye(3, dtype=np.float64)

    def _cand(cx: float, cy: float, score: float = 0.9) -> PlayerCandidate:
        x1, y1 = int(cx - 20), int(cy - 120)
        x2, y2 = int(cx + 20), int(cy)
        return PlayerCandidate(
            bbox=(x1, y1, x2, y2),
            score=score,
            area_px=600.0,
            foot_mid_img=(cx, cy),
        )

    top_player = _cand(300.0, 320.0, score=0.92)
    bot_player = _cand(315.0, 1020.0, score=0.90)
    umpire = _cand(-30.0, 670.0, score=0.99)         # Sitting close to net -> MUST be rejected
    spectator_1 = _cand(-120.0, 200.0, score=0.95)   # Outside court ROI
    spectator_2 = _cand(750.0, 1100.0, score=0.95)   # Outside court ROI

    selected, is_interrupted, _ = select_two_players(
        candidates=[umpire, spectator_1, top_player, spectator_2, bot_player],
        H=H_id,
        dt=0.1,
    )
    assert not is_interrupted
    assert selected["top"] is top_player, f"Wrong top player: {selected['top']}"
    assert selected["bottom"] is bot_player, f"Wrong bottom player: {selected['bottom']}"
    print("[PASS] select_two_players correctly filtered out umpire & spectators")


def test_jump_handler_and_offline_refinement() -> None:
    tracker = PlayerKinematicsTracker()
    fps = 10.0
    dt = 1.0 / fps
    history = []

    # Build 30-frame sequence:
    # frames 0..10: standing at (305, 1100), foot_y_img = 600, bbox_h = 200
    # frames 11..18 (8 frames): airborne jump! foot_y_img moves UP sharply -> court_xy_raw drifts to y=850
    # frames 19..29: landed smoothly at (305, 1060), foot_y_img = 598
    air_y_offsets = [-24, -40, -52, -56, -48, -32, -18, -10]
    for f in range(30):
        t = f * dt
        bbox_h = 200.0
        if f <= 10:
            foot_y_img = 600.0
            court_raw = (305.0, 1100.0)
        elif 11 <= f <= 18:
            off = air_y_offsets[f - 11]
            foot_y_img = 600.0 + off
            court_raw = (305.0, 850.0)  # Artificial homography drift while airborne
        else:
            foot_y_img = 600.0
            court_raw = (305.0, 1060.0)

        res = tracker.update(
            frame_idx=f,
            timestamp=t,
            foot_y_img=foot_y_img,
            bbox_h=bbox_h,
            court_xy_raw=court_raw,
            foot_conf=0.9,
            is_occluded=False,
        )
        history.append(
            {
                "frame_idx": f,
                "timestamp": t,
                "is_court_interrupted": False,
                "players": {
                    "top": None,
                    "bottom": {
                        "bbox": (280, int(foot_y_img - bbox_h), 330, int(foot_y_img)),
                        "feet_img": {
                            "left": (295.0, foot_y_img, 0.9),
                            "right": (315.0, foot_y_img, 0.9),
                            "mid": (305.0, foot_y_img),
                        },
                        "court_xy_raw": court_raw,
                        "court_xy_filtered": res["court_xy_filtered"],
                        "is_jumping": res["is_jumping"],
                        "is_occluded": res["is_occluded"],
                    },
                },
            }
        )

    jump_flags = [history[f]["players"]["bottom"]["is_jumping"] for f in range(11, 19)]
    assert all(jump_flags), f"Expected all 8 jump frames flagged True, got {jump_flags}"
    assert not history[10]["players"]["bottom"]["is_jumping"]
    assert not history[19]["players"]["bottom"]["is_jumping"]

    # Online coordinates must NOT drift up to y=850
    for f in range(11, 19):
        oy = history[f]["players"]["bottom"]["court_xy_filtered"][1]
        assert oy > 1050.0, f"Online coord drifted badly at frame {f}: y={oy:.2f}"

    # Offline smoothing: linear interpolation between (305, 1100) and (305, 1060)
    refined = refine_airborne_segments(history)
    p_start = refined[10]["players"]["bottom"]["court_xy_filtered"]
    p_end = refined[19]["players"]["bottom"]["court_xy_filtered"]
    max_err = 0.0
    for f in range(11, 19):
        frac = (f - 10) / float(19 - 10)
        exp_x = p_start[0] + frac * (p_end[0] - p_start[0])
        exp_y = p_start[1] + frac * (p_end[1] - p_start[1])
        got_x, got_y = refined[f]["players"]["bottom"]["court_xy_filtered"]
        # Also verify proximity to ideal line (305, 1100) -> (305, 1060)
        ideal_y = 1100.0 + frac * (1060.0 - 1100.0)
        assert abs(got_x - exp_x) < 1e-6 and abs(got_y - exp_y) < 1e-6
        max_err = max(max_err, abs(got_y - ideal_y))
    assert max_err < 5.0, f"Refined jump segment error too large: {max_err:.2f} cm"

    # Also verify JSON export helper
    with tempfile.TemporaryDirectory() as tmp:
        out_json = Path(tmp) / "trajectory.json"
        records = export_refined_trajectory(history, out_json)
        assert out_json.exists() and len(records) == 30
        loaded = json.loads(out_json.read_text(encoding="utf-8"))
        assert len(loaded) == 30

    print(f"[PASS] jump_handler online freeze + offline refine (max_err={max_err:.2f} cm < 5 cm)")


if __name__ == "__main__":
    test_player_net_forward_and_params()
    test_feet_net_forward_and_loss()
    test_letterbox_roundtrip()
    test_select_two_players_funnel()
    test_jump_handler_and_offline_refinement()
    print("\nALL SANITY TESTS PASSED!")
