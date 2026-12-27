"""Bridge module integrating teammate's ``court calibration.py`` Auto 4-Corner Detector
into ``player_foot_tracking`` for zero-click Homography calibration on unseen videos.

Samples frames across a video, runs ``detect_tiny_unet_4corners()``, selects the
highest-confidence valid BWF half-court detection, and rescales ``H_img_to_2d_cm``
(610 x 670 cm) to the video's native resolution.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np


_DEFAULT_CANDIDATES = (
    "map/court calibration.py",
    "court_calibration.py",
    "court calibration.py",
    "drive-download-20261225T092957Z-1-001/court calibration.py",
    "drive-download-20261223T150723Z-1-001 (1)/court calibration.py",
)

_CACHED_MOD = None


def _load_court_calib_module(court_calib_path: Optional[str | Path] = None):
    global _CACHED_MOD
    if _CACHED_MOD is not None and court_calib_path is None:
        return _CACHED_MOD

    search_paths = []
    if court_calib_path is not None:
        search_paths.append(Path(court_calib_path))
    repo_root = Path(__file__).resolve().parents[2]
    for rel in _DEFAULT_CANDIDATES:
        search_paths.append(repo_root / rel)
        search_paths.append(Path.cwd() / rel)

    target = next((p for p in search_paths if p.exists()), None)
    if target is None:
        return None

    mod_name = "_team_court_calibration"
    spec = importlib.util.spec_from_file_location(mod_name, str(target))
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    if court_calib_path is None:
        _CACHED_MOD = mod
    return mod


def auto_calibrate_video_homography(
    video_path: str | Path,
    n_samples: int = 28,
    min_score: float = 0.35,
    court_calib_path: Optional[str | Path] = None,
) -> Tuple[Optional[np.ndarray], float, int]:
    """Auto-detect 4 BWF near-half court corners using multi-frame median + ``warm_corners``
    (matching standalone ``map/court calibration.py`` to < 0.5 px) and compute
    ``H_img_to_2d_cm`` (610 x 670 cm).

    Returns:
        ``(H_native_3x3, best_score, best_frame_idx)`` or ``(None, 0.0, -1)`` if unavailable.
    """
    cc = _load_court_calib_module(court_calib_path)
    if cc is None:
        return None, 0.0, -1

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None, 0.0, -1

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if total <= 0 or width <= 0 or height <= 0:
        cap.release()
        return None, 0.0, -1

    # Sample evenly across [5%, 95%] of the video to skip intros / cutaways
    start_f = min(max(0, int(total * 0.05)), max(0, total - 1))
    end_f = max(start_f, int(total * 0.95))
    sample_indices = np.unique(np.linspace(start_f, end_f, max(1, n_samples), dtype=int))

    collected_corners = []
    collected_scores = []
    best_H_640: Optional[np.ndarray] = None
    best_score = 0.0
    best_idx = -1
    warm_corners = None
    dst_2d_ref = None

    for idx in sample_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        f640 = cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA)
        v_raw, h_raw, v_fine, h_fine = cc.extract_painted_ridges(f640, net_cut_y=None)
        u_res = cc.detect_tiny_unet_4corners(
            v_raw, h_raw, v_fine, h_fine, conf_thresh=0.45, warm_corners=warm_corners
        )
        if u_res.H is None or u_res.visible_count < 3 or u_res.score < min_score:
            continue
        H_i2s, img_pts, dst_2d = cc.compute_img_to_standard_2d_H(u_res.H, "doubles")
        if H_i2s is None or img_pts is None:
            continue
        # Feed painted corners forward as warm_corners just like standalone TemporalCourtTracker
        if u_res.visible_count == 4 and hasattr(u_res, "corners") and u_res.corners is not None:
            warm_corners = u_res.corners
        if u_res.visible_count == 4 and float(u_res.score) >= max(0.45, min_score):
            collected_corners.append(img_pts.astype(np.float64))
            collected_scores.append(float(u_res.score))
            dst_2d_ref = dst_2d
        if float(u_res.score) > best_score:
            best_score = float(u_res.score)
            best_H_640 = H_i2s
            best_idx = int(idx)

    cap.release()

    # Robust multi-frame median of the 4 image corners eliminates single-frame shoe occlusion jitter!
    if len(collected_corners) >= 3 and dst_2d_ref is not None:
        med_corners = np.median(np.stack(collected_corners, axis=0), axis=0)
        H_med = cc.compute_H(med_corners, dst_2d_ref)
        if H_med is not None:
            best_H_640 = H_med
            best_score = float(np.median(collected_scores))

    if best_H_640 is None:
        return None, 0.0, -1

    # Rescale H from 640x360 -> native (width, height)
    S = np.diag([640.0 / float(width), 360.0 / float(height), 1.0]).astype(np.float64)
    H_native = best_H_640 @ S
    if abs(H_native[2, 2]) > 1e-10:
        H_native = H_native / H_native[2, 2]
    return H_native, best_score, best_idx


class CourtSceneVerifier:
    """Ultra-fast (<0.2 ms/frame) NO_COURT cutaway/replay detector using HSV court-mat histogram."""

    def __init__(
        self,
        ref_frame_bgr: np.ndarray,
        H_img_to_2d_cm: np.ndarray,
        court_w: float = 610.0,
        court_h: float = 670.0,
        corr_thresh: float = 0.62,
    ) -> None:
        self.corr_thresh = corr_thresh
        h, w = ref_frame_bgr.shape[:2]
        H_inv = np.linalg.inv(H_img_to_2d_cm)
        corners = np.array(
            [[0.0, 0.0], [court_w, 0.0], [court_w, court_h], [0.0, court_h]],
            dtype=np.float64,
        ).reshape(-1, 1, 2)
        poly = cv2.perspectiveTransform(corners, H_inv).reshape(-1, 2)
        # Work at 320x180 for <0.2 ms/frame speed
        self.sw, self.sh = 320, 180
        sx, sy = self.sw / float(w), self.sh / float(h)
        poly_s = np.round(poly * np.array([sx, sy])).astype(np.int32)
        self.mask = np.zeros((self.sh, self.sw), dtype=np.uint8)
        cv2.fillConvexPoly(self.mask, poly_s, 255)
        self.ref_hist = self._calc_hist(ref_frame_bgr)

    def _calc_hist(self, frame_bgr: np.ndarray) -> np.ndarray:
        small = cv2.resize(frame_bgr, (self.sw, self.sh), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], self.mask, [24, 16], [0, 180, 0, 256])
        cv2.normalize(hist, hist, 0.0, 1.0, cv2.NORM_MINMAX)
        return hist

    def is_court_frame(self, frame_bgr: np.ndarray) -> Tuple[bool, float]:
        cur_hist = self._calc_hist(frame_bgr)
        corr = float(cv2.compareHist(self.ref_hist, cur_hist, cv2.HISTCMP_CORREL))
        return (corr >= self.corr_thresh), corr


class DynamicCourtHomographyTracker:
    """Per-frame live court tracker wrapping ``map/court calibration.py``'s
    ``TemporalCourtTracker`` + ``detect_tiny_unet_4corners`` (EMA smoothing + NO_COURT Auto-Cut).
    """

    def __init__(
        self,
        ema_alpha: float = 0.22,
        min_score: float = 0.18,
        court_calib_path: Optional[str | Path] = None,
    ) -> None:
        self.cc = _load_court_calib_module(court_calib_path)
        if self.cc is None:
            raise FileNotFoundError("Cannot find map/court calibration.py for --dynamic-court mode")
        self.min_score = min_score
        self.t_tracker = self.cc.TemporalCourtTracker(ema_alpha=ema_alpha, auto_cut=True)
        self._warm_corners = None

    def update(self, frame_bgr: np.ndarray) -> Tuple[Optional[np.ndarray], bool, float]:
        """Detect & EMA-smooth court Homography for one frame.

        Returns:
            ``(H_native_img_to_2d_cm, is_court, score)``
        """
        h, w = frame_bgr.shape[:2]
        f640 = cv2.resize(frame_bgr, (640, 360), interpolation=cv2.INTER_AREA)
        v_raw, h_raw, v_fine, h_fine = self.cc.extract_painted_ridges(f640, net_cut_y=None)
        u_res = self.cc.detect_tiny_unet_4corners(
            v_raw, h_raw, v_fine, h_fine, conf_thresh=0.45, warm_corners=self._warm_corners
        )
        has_court = bool(
            u_res.H is not None
            and u_res.score >= self.min_score
            and u_res.visible_count >= 2
        )
        if has_court and u_res.visible_count == 4 and getattr(u_res, "corners", None) is not None:
            self._warm_corners = u_res.corners

        H_smooth_w2i = self.t_tracker.update(
            u_res.H if has_court else None,
            has_court=has_court,
            fallback=bool(getattr(u_res, "fallback_active", False)),
        )
        if H_smooth_w2i is None:
            self._warm_corners = None
            return None, False, float(u_res.score)

        H_i2s, _, _ = self.cc.compute_img_to_standard_2d_H(H_smooth_w2i, "doubles")
        if H_i2s is None:
            return None, False, float(u_res.score)

        S = np.diag([640.0 / float(w), 360.0 / float(h), 1.0]).astype(np.float64)
        H_native = H_i2s @ S
        if abs(H_native[2, 2]) > 1e-10:
            H_native = H_native / H_native[2, 2]
        return H_native, True, float(u_res.score)
