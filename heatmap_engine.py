#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DỰ ÁN 2: SÂN CẦU LÔNG 2D CHUẨN BWF & SPATIO-TEMPORAL KDE HEATMAP (3 LỚP · 6 Ô CHIẾN THUẬT)
=========================================================================================
Chức năng đầy đủ cho Module Phân tích Chiến thuật & Xuất Báo cáo (Người 4):
  1. Vẽ chuẩn sân cầu lông 2D BWF (Đôi 6.10x6.70m / Đơn 5.18x6.70m, đủ vạch giao cầu ngắn 1.98m,
     giao cầu dài đôi 5.94m, trục giữa 3.05m, biên đơn 0.46m/5.64m) + chia lưới 6 ô chiến thuật (Z1-Z6).
  2. Nâng cấp đếm ô rời rạc (+1) lên Spatio-Temporal KDE Heatmap (làm mượt Gaussian real-time) 3 lớp:
       (1) Mật độ tích lũy 10 phút (Cumulative Density KDE)
       (2) Velocity Map (Nadaraya-Watson KDE vận tốc chạy m/s)
       (3) Time-Decay 60s (KDE suy giảm hàm mũ theo thời gian xem dịch chuyển vùng hoạt động)
  3. Thống kê % thời gian ở 6 ô theo 3 mốc phút (1-3, 4-7, 8-10) + diễn biến từng phút (1..10)
     và xuất bộ ảnh báo cáo 300 DPI (PNG) + CSV + JSON cho Người 4 viết báo cáo.
  4. Tích hợp trực tiếp Ma trận Homography H (3x3) xuất từ Dự án 1 (--homography homography.json)
     để chuyển tọa độ bàn chân pixel (t, u, v) từ Người 2/3A sang tọa độ sân 2D (x_cm, y_cm).

Cài đặt:
  pip install numpy opencv-python matplotlib scipy

Cách chạy nhanh:
  # 1. Chạy trận mẫu 10 phút & xuất toàn bộ 4 biểu đồ PNG 300 DPI + CSV + JSON cho Người 4
  python badminton_heatmap_analytics.py --demo --out-dir report_exports

  # 2. Chạy trên dữ liệu thật (t, x_cm, y_cm) hoặc (t, u, v) kèm ma trận H từ Dự án 1
  python badminton_heatmap_analytics.py --track player_feet.csv --homography homography.json --out-dir report_exports

  # 3. Xem mô phỏng Real-Time 3 lớp KDE bằng cửa sổ OpenCV (phím Space tạm dừng, q thoát)
  python badminton_heatmap_analytics.py --demo --realtime
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

try:
    from scipy.ndimage import gaussian_filter as _scipy_gaussian_filter
except Exception:
    _scipy_gaussian_filter = None

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle


# =============================================================================
# 0. CẤU HÌNH NHANH CHO VS CODE (Bấm nút Run ▶ là chạy ngay không cần gõ lệnh!)
# =============================================================================
DEFAULT_TRACK_PATH = ""         # Dán đường dẫn CSV/JSON quỹ đạo VĐV thật (để trống = chạy trận mẫu 10 phút)
DEFAULT_HOMOGRAPHY_PATH = ""    # Dán đường dẫn homography.json từ Dự án 1 (nếu file track là tọa độ pixel u,v)
DEFAULT_COURT_MODE = "doubles"  # "doubles" (6.10x6.70m) hoặc "singles" (5.18x6.70m)
DEFAULT_ZONE_SCHEME = "bwf"     # "bwf" (0-1.98-4.60-6.70m) hoặc "equal" (chia đều 3x2)
DEFAULT_SIGMA_CM = 42.0         # Bán kính Gaussian KDE cho 3 lớp tổng hợp (cm)
DEFAULT_SHOW_REALTIME = False   # Đổi thành True nếu muốn mở cửa sổ OpenCV xem 3 lớp KDE chạy Real-Time


# =============================================================================
# 1. HẰNG SỐ KÍCH THƯỚC CHUẨN QUỐC TẾ BWF (ĐƠN VỊ: CM)
# =============================================================================
BWF_W = 610.0         # Bề rộng sân đôi: 6.10 m
BWF_L = 670.0         # Chiều dài nửa sân (Lưới Y=0 -> Biên cuối Y=670): 6.70 m
SINGLES_L = 46.0      # Biên đơn trái: 0.46 m
SINGLES_R = 564.0     # Biên đơn phải: 5.64 m (rộng 5.18 m)
SHORT_Y = 198.0       # Vạch giao cầu ngắn cách lưới: 1.98 m
LONG_DBL_Y = 594.0    # Vạch giao cầu dài đôi cách lưới: 5.94 m (cách biên cuối 0.76 m)
CENTER_X = 305.0      # Đường trục giữa: 3.05 m

GRID_W = 122          # Độ phân giải lưới KDE: 5 cm / ô (122 x 134 = 16,348 ô)
GRID_H = 134
CELL_CM = 5.0

ZONES_META = [
    {"id": 0, "code": "Z1", "name": "Lưới Trái",  "row": 0, "col": 0, "color": "#0284c7"},
    {"id": 1, "code": "Z2", "name": "Lưới Phải",  "row": 0, "col": 1, "color": "#0891b2"},
    {"id": 2, "code": "Z3", "name": "Giữa Trái",  "row": 1, "col": 0, "color": "#059669"},
    {"id": 3, "code": "Z4", "name": "Giữa Phải",  "row": 1, "col": 1, "color": "#65a30d"},
    {"id": 4, "code": "Z5", "name": "Cuối Trái",  "row": 2, "col": 0, "color": "#d97706"},
    {"id": 5, "code": "Z6", "name": "Cuối Phải",  "row": 2, "col": 1, "color": "#e11d48"},
]


def get_zone_splits(scheme: str = "bwf") -> Tuple[float, float, float, float]:
    if scheme == "equal":
        return (0.0, BWF_L / 3.0, 2.0 * BWF_L / 3.0, BWF_L)
    return (0.0, SHORT_Y, 460.0, BWF_L)


def get_zone_index(x_cm: float, y_cm: float, scheme: str = "bwf") -> int:
    _, s1, s2, _ = get_zone_splits(scheme)
    col = 0 if x_cm < CENTER_X else 1
    row = 0 if y_cm < s1 else (1 if y_cm < s2 else 2)
    return row * 2 + col


def gaussian_smooth_2d(arr: np.ndarray, sigma_cells: float) -> np.ndarray:
    """Làm mượt Gaussian 2D chính xác (ưu tiên scipy, dự phòng OpenCV GaussianBlur)."""
    if _scipy_gaussian_filter is not None:
        return _scipy_gaussian_filter(arr.astype(np.float64), sigma=sigma_cells, mode="constant", cval=0.0)
    k = max(3, int(round(sigma_cells * 6.0)) | 1)
    return cv2.GaussianBlur(arr.astype(np.float32), (k, k), sigmaX=sigma_cells, sigmaY=sigma_cells, borderType=cv2.BORDER_CONSTANT).astype(np.float64)


# =============================================================================
# 2. SINH DỮ LIỆU TRẬN ĐẤU MẪU 10 PHÚT (3 PHA CHIẾN THUẬT) & NẠP FILE THẬT + H
# =============================================================================
def compute_smoothed_velocities(t: np.ndarray, x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    n = len(t)
    dt = np.full(n, 0.2, dtype=np.float64)
    v_raw = np.zeros(n, dtype=np.float64)
    if n >= 2:
        diffs = np.maximum(0.02, np.diff(t))
        dt[1:] = np.minimum(1.0, diffs)
        dt[0] = dt[1]
        dist_m = np.hypot(np.diff(x), np.diff(y)) / 100.0
        v_raw[1:] = np.minimum(9.0, dist_m / diffs)
        v_raw[0] = v_raw[1]
    # Làm mượt trọng số 3 điểm [0.25, 0.5, 0.25] khử nhiễu tracker
    v = v_raw.copy()
    if n >= 3:
        v[1:-1] = 0.25 * v_raw[:-2] + 0.50 * v_raw[1:-1] + 0.25 * v_raw[2:]
    return dt, v


def generate_demo_10min_match(seed: int = 202604) -> Dict[str, np.ndarray]:
    """
    Sinh dữ liệu quỹ đạo 10 phút chân thực theo bộ pháp cầu lông chuẩn BWF (3.000 mẫu @ 5 Hz):
    - Phân bố dạng chữ X 6 góc đặc trưng: cụm trụ tách bước trái/phải giữa sân, 2 cánh lao lưới chéo,
      2 túi thủ ngang giữa sân và 2 dải chân trụ cuối sân vắt ngang vạch giao cầu dài 5.94m.
    - Bảo toàn 3 pha chiến thuật rõ rệt: Phút 1-3 (cân bằng), Phút 4-7 (ép lưới tốc độ cao), Phút 8-10 (lùi sâu cuối sân).
    """
    rng = np.random.default_rng(seed)
    dt_step = 0.2
    n_steps = int(round(600.0 / dt_step)) + 1
    ts = np.zeros(n_steps, dtype=np.float64)
    xs = np.zeros(n_steps, dtype=np.float64)
    ys = np.zeros(n_steps, dtype=np.float64)

    # Cụm vị trí trụ tách bước giữa sân phân tán tự nhiên rộng khắp vùng trung tâm (trái/phải/trên/dưới)
    base_anchors = [
        (195.0, 392.0), (222.0, 342.0), (262.0, 326.0), (312.0, 362.0),
        (365.0, 355.0), (418.0, 396.0), (242.0, 442.0), (380.0, 448.0),
        (286.0, 408.0), (345.0, 412.0),
    ]
    # 6 góc tấn công/phòng thủ phân tán rộng sát biên dọc, sát lưới & vắt ngang vạch giao cầu dài 5.94m
    corners = {
        "front_l": [(125.0, 118.0), (178.0, 92.0), (225.0, 152.0), (105.0, 185.0), (162.0, 175.0)],
        "front_r": [(485.0, 118.0), (432.0, 92.0), (385.0, 152.0), (505.0, 185.0), (448.0, 175.0)],
        "mid_l":   [(98.0, 278.0), (138.0, 345.0), (88.0, 418.0), (185.0, 295.0), (145.0, 468.0)],
        "mid_r":   [(512.0, 278.0), (472.0, 345.0), (522.0, 418.0), (425.0, 295.0), (465.0, 468.0)],
        "back_l":  [(118.0, 562.0), (185.0, 568.0), (245.0, 565.0), (132.0, 632.0), (218.0, 636.0), (175.0, 512.0)],
        "back_r":  [(492.0, 562.0), (425.0, 568.0), (365.0, 565.0), (478.0, 632.0), (392.0, 636.0), (435.0, 512.0)],
    }

    x, y = 275.0, 375.0
    tx, ty = 275.0, 375.0
    hold_left = 0.4
    move_spd = 3.2
    rally_phase = "base"

    def pick_corner(key: str, spread: float = 40.0) -> Tuple[float, float]:
        opts = corners[key]
        cx0, cy0 = opts[int(rng.integers(0, len(opts)))]
        px = float(np.clip(cx0 + float(rng.normal(0.0, spread)), 24.0, BWF_W - 24.0))
        py = float(np.clip(cy0 + float(rng.normal(0.0, spread * 0.85)), 24.0, BWF_L - 18.0))
        return (px, py)

    def pick_target(t_sec: float) -> Tuple[float, float, float]:
        r = float(rng.random())
        # Thỉnh thoảng có pha rướn cứu cầu sát biên đôi/lưới tạo các đảo bước chân rời rạc quanh mép sân
        if r > 0.94:
            ex = float(rng.choice([rng.uniform(30, 95), rng.uniform(515, 580)]))
            ey = float(rng.uniform(55, 645))
            return (ex, ey, 4.4 + float(rng.random()) * 1.8)
        if t_sec < 180.0:
            spd = 2.6 + float(rng.random()) * 2.1
            if r < 0.16: px, py = pick_corner("front_l")
            elif r < 0.31: px, py = pick_corner("front_r")
            elif r < 0.49: px, py = pick_corner("mid_l")
            elif r < 0.67: px, py = pick_corner("mid_r")
            elif r < 0.82: px, py = pick_corner("back_l")
            else: px, py = pick_corner("back_r")
            return (px, py, spd)
        elif t_sec < 420.0:
            spd = 3.5 + float(rng.random()) * 2.6
            if r < 0.26: px, py = pick_corner("front_l")
            elif r < 0.50: px, py = pick_corner("front_r")
            elif r < 0.63: px, py = pick_corner("mid_l")
            elif r < 0.77: px, py = pick_corner("mid_r")
            elif r < 0.86: px, py = pick_corner("back_l")
            else: px, py = pick_corner("back_r")
            return (px, py, spd)
        else:
            spd = 2.0 + float(rng.random()) * 2.0
            if r < 0.08: px, py = pick_corner("front_l")
            elif r < 0.15: px, py = pick_corner("front_r")
            elif r < 0.27: px, py = pick_corner("mid_l")
            elif r < 0.39: px, py = pick_corner("mid_r")
            elif r < 0.68: px, py = pick_corner("back_l")
            else: px, py = pick_corner("back_r")
            return (px, py, spd)

    for i in range(n_steps):
        t = round(i * dt_step, 3)
        is_break = (t % 40.0) > 35.5
        if is_break:
            ba = base_anchors[int((t // 40.0) % len(base_anchors))]
            tx = float(np.clip(ba[0] + math.sin(t * 0.45) * 48.0, 35.0, BWF_W - 35.0))
            ty = float(np.clip(ba[1] + (32.0 if t >= 420.0 else 0.0) + math.cos(t * 0.35) * 32.0, 35.0, BWF_L - 30.0))
            move_spd = 0.90
        else:
            hold_left -= dt_step
            if math.hypot(tx - x, ty - y) < 24.0 and hold_left <= 0.0:
                if rally_phase == "target" and float(rng.random()) < 0.58:
                    rally_phase = "base"
                    ba = base_anchors[int(rng.integers(0, len(base_anchors)))]
                    y_shift = -20.0 if (180.0 <= t < 420.0) else (28.0 if t >= 420.0 else 0.0)
                    tx = float(np.clip(ba[0] + float(rng.normal(0.0, 30.0)), 35.0, BWF_W - 35.0))
                    ty = float(np.clip(ba[1] + y_shift + float(rng.normal(0.0, 28.0)), 35.0, BWF_L - 30.0))
                    move_spd = (2.8 + float(rng.random()) * 1.6) if t < 420.0 else (1.9 + float(rng.random()) * 1.2)
                    hold_left = 0.18 + float(rng.random()) * 0.48
                else:
                    rally_phase = "target"
                    tx, ty, move_spd = pick_target(t)
                    hold_left = 0.25 + float(rng.random()) * 0.55

        dx, dy = tx - x, ty - y
        d = math.hypot(dx, dy)
        max_step = move_spd * 100.0 * dt_step
        if d > 1e-3:
            gain = min(1.0, (max_step / d) * (0.72 + 0.28 * min(1.0, d / 90.0)))
            x += dx * gain + float(rng.normal(0.0, 7.2))
            y += dy * gain + float(rng.normal(0.0, 7.2))
        x = float(np.clip(x, 16.0, BWF_W - 16.0))
        y = float(np.clip(y, 16.0, BWF_L - 14.0))
        ts[i], xs[i], ys[i] = t, x, y

    dt, v = compute_smoothed_velocities(ts, xs, ys)
    return {"t": ts, "x": xs, "y": ys, "dt": dt, "v": v}


def load_homography_json(path: str) -> np.ndarray:
    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    H = obj.get("H_img_to_2d_cm") or obj.get("H") or obj.get("homography")
    arr = np.asarray(H, dtype=np.float64)
    if arr.shape != (3, 3):
        raise ValueError(f"Ma tran Homography trong {path} khong phai 3x3!")
    return arr


def load_track_file(path: str, H_img_to_2d: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
    """Đọc file quỹ đạo CSV hoặc JSON: hỗ trợ (t, x_cm, y_cm), (t, x_m, y_m), hoặc (t, u, v) + Ma trận H Dự án 1."""
    ext = os.path.splitext(path)[1].lower()
    ts, xs, ys = [], [], []

    def project_uv(u: float, v: float) -> Optional[Tuple[float, float]]:
        if H_img_to_2d is None:
            raise ValueError("File chua toa do pixel (u, v) — can truyen --homography homography.json tu Du an 1!")
        p = H_img_to_2d @ np.array([u, v, 1.0], dtype=np.float64)
        if abs(p[2]) < 1e-8:
            return None
        return (float(p[0] / p[2]), float(p[1] / p[2]))

    if ext == ".json":
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)
        arr = obj if isinstance(obj, list) else (obj.get("points") or obj.get("tracks") or obj.get("samples") or [])
        for i, it in enumerate(arr):
            t_val = float(it.get("t", it.get("time", it.get("sec", i * 0.2))))
            if "x_cm" in it and "y_cm" in it:
                xv, yv = float(it["x_cm"]), float(it["y_cm"])
            elif "x_m" in it and "y_m" in it:
                xv, yv = float(it["x_m"]) * 100.0, float(it["y_m"]) * 100.0
            elif "x" in it and "y" in it:
                xv, yv = float(it["x"]), float(it["y"])
            elif "u" in it and "v" in it:
                pr = project_uv(float(it["u"]), float(it["v"]))
                if pr is None:
                    continue
                xv, yv = pr
            else:
                continue
            if yv > BWF_L:
                yv -= BWF_L
            ts.append(t_val); xs.append(np.clip(xv, 0.0, BWF_W)); ys.append(np.clip(yv, 0.0, BWF_L))
    else:
        with open(path, "r", encoding="utf-8-sig") as f:
            rows = list(csv.reader(f))
        if not rows:
            raise ValueError("File CSV rong!")
        head = [c.strip().lower() for c in rows[0]]
        has_hdr = False
        try:
            float(head[0])
        except ValueError:
            has_hdr = True
        is_uv = has_hdr and any(k in head for k in ("u", "px", "foot_u"))
        is_m = has_hdr and any(k in head for k in ("x_m", "y_m"))
        for row in rows[1 if has_hdr else 0:]:
            if len(row) < 3:
                continue
            try:
                t_val, c1, c2 = float(row[0]), float(row[1]), float(row[2])
            except ValueError:
                continue
            if is_uv:
                pr = project_uv(c1, c2)
                if pr is None:
                    continue
                xv, yv = pr
            elif is_m:
                xv, yv = c1 * 100.0, c2 * 100.0
            else:
                xv, yv = c1, c2
            if yv > BWF_L:
                yv -= BWF_L
            ts.append(t_val); xs.append(np.clip(xv, 0.0, BWF_W)); ys.append(np.clip(yv, 0.0, BWF_L))

    if len(ts) < 5:
        raise ValueError("Khong du diem quy dao hop le (>= 5 mau)!")
    order = np.argsort(ts)
    t_arr = np.asarray(ts, dtype=np.float64)[order]
    t_arr -= t_arr[0]
    x_arr = np.asarray(xs, dtype=np.float64)[order]
    y_arr = np.asarray(ys, dtype=np.float64)[order]
    dt_arr, v_arr = compute_smoothed_velocities(t_arr, x_arr, y_arr)
    return {"t": t_arr, "x": x_arr, "y": y_arr, "dt": dt_arr, "v": v_arr}


# =============================================================================
# 3. BỘ TÍNH TOÁN SPATIO-TEMPORAL KDE 3 LỚP & THỐNG KÊ 6 Ô (1-3, 4-7, 8-10)
# =============================================================================
@dataclass
class AnalyticsResult:
    density_norm: np.ndarray     # (GRID_H, GRID_W) in [0..1]
    velocity_ms: np.ndarray      # (GRID_H, GRID_W) in m/s (-1 where unsupported)
    decay60_norm: np.ndarray     # (GRID_H, GRID_W) in [0..1]
    discrete_bin_norm: np.ndarray  # (GRID_H, GRID_W) coarse 20cm (+1) grid for comparison
    zone_pct_phases: np.ndarray  # (4, 6): [min 1-3, min 4-7, min 8-10, total 10m]
    phase_totals_sec: np.ndarray # (4,)
    zone_avg_vel: np.ndarray     # (6,)
    minute_rows_pct: np.ndarray  # (10, 3): [Front, Mid, Back] % per minute
    minute_avg_vel: np.ndarray   # (10,)
    minute_has_data: np.ndarray  # (10,) bool
    total_dist_m: float
    avg_vel_ms: float
    max_vel_ms: float
    duration_sec: float
    n_samples: int


def compute_spatio_temporal_kde(
    track: Dict[str, np.ndarray],
    t_now: Optional[float] = None,
    sigma_cm: float = 42.0,
    decay_window_sec: float = 60.0,
    decay_tau_sec: float = 28.0,
    zone_scheme: str = "bwf",
) -> AnalyticsResult:
    """Tính đồng thời cả 3 lớp Spatio-Temporal KDE + lưới đếm ô (+1) + thống kê % 6 ô theo mốc 1-3 / 4-7 / 8-10."""
    t_all, x_all, y_all, dt_all, v_all = track["t"], track["x"], track["y"], track["dt"], track["v"]
    t_end = float(t_all[-1]) if t_now is None else float(t_now)
    mask = t_all <= t_end + 1e-6
    t, x, y, dt, v = t_all[mask], x_all[mask], y_all[mask], dt_all[mask], v_all[mask]

    raw_den = np.zeros((GRID_H, GRID_W), dtype=np.float64)
    raw_vel = np.zeros((GRID_H, GRID_W), dtype=np.float64)
    raw_dec = np.zeros((GRID_H, GRID_W), dtype=np.float64)
    raw_cnt = np.zeros((GRID_H, GRID_W), dtype=np.float64)

    gx = np.clip((x / CELL_CM).astype(np.int32), 0, GRID_W - 1)
    gy = np.clip((y / CELL_CM).astype(np.int32), 0, GRID_H - 1)

    np.add.at(raw_den, (gy, gx), dt)
    np.add.at(raw_vel, (gy, gx), dt * v)
    np.add.at(raw_cnt, (gy, gx), 1.0)

    age = t_end - t
    in_win = (age >= 0.0) & (age <= decay_window_sec)
    if np.any(in_win):
        w_dec = dt[in_win] * np.exp(-age[in_win] / decay_tau_sec)
        np.add.at(raw_dec, (gy[in_win], gx[in_win]), w_dec)

    # Làm mượt Gaussian KDE (tương đương tính tổng nhân Gaussian tại mọi tọa độ!)
    sig_cells = max(1.0, sigma_cm / CELL_CM)
    den_sm = gaussian_smooth_2d(raw_den, sig_cells)
    vel_sm = gaussian_smooth_2d(raw_vel, sig_cells)
    dec_sm = gaussian_smooth_2d(raw_dec, max(1.8, sig_cells * 0.92))

    max_den = float(den_sm.max()) or 1e-6
    max_dec = float(dec_sm.max()) or 1e-6
    den_norm = den_sm / max_den
    dec_norm = dec_sm / max_dec

    # Nadaraya-Watson Velocity Map V(x,y) = sum(w*v)/sum(w) với mặt nạ ngưỡng mật độ tối thiểu
    vel_map = np.full((GRID_H, GRID_W), -1.0, dtype=np.float64)
    sup = den_sm >= (max_den * 0.045)
    vel_map[sup] = np.minimum(6.5, vel_sm[sup] / (den_sm[sup] + 1e-6))

    # Lưới đếm ô rời rạc (+1) kích thước 20cm x 20cm (4x4 cell) để đối chứng trực tiếp
    coarse = 4
    disc_bin = np.zeros((GRID_H, GRID_W), dtype=np.float64)
    for r0 in range(0, GRID_H, coarse):
        for c0 in range(0, GRID_W, coarse):
            s = float(raw_cnt[r0:r0 + coarse, c0:c0 + coarse].sum())
            disc_bin[r0:r0 + coarse, c0:c0 + coarse] = s
    if disc_bin.max() > 0:
        disc_bin /= float(disc_bin.max())

    # Thống kê % thời gian tại 6 ô theo 3 mốc phút (1-3, 4-7, 8-10) & Tổng 10 phút
    zone_time = np.zeros((4, 6), dtype=np.float64)
    zone_vel_s = np.zeros(6, dtype=np.float64)
    zone_vel_w = np.zeros(6, dtype=np.float64)
    min_row_t = np.zeros((10, 3), dtype=np.float64)
    min_vel_s = np.zeros(10, dtype=np.float64)
    min_vel_w = np.zeros(10, dtype=np.float64)

    _, s1, s2, _ = get_zone_splits(zone_scheme)
    cols = (x >= CENTER_X).astype(np.int32)
    rows = np.where(y < s1, 0, np.where(y < s2, 1, 2))
    z_idx = rows * 2 + cols
    ph_idx = np.where(t < 180.0, 0, np.where(t < 420.0, 1, 2))
    m_idx = np.clip((t // 60.0).astype(np.int32), 0, 9)

    for z in range(6):
        mz = z_idx == z
        if np.any(mz):
            zone_time[3, z] = float(dt[mz].sum())
            zone_vel_s[z] = float((v[mz] * dt[mz]).sum())
            zone_vel_w[z] = float(dt[mz].sum())
            for ph in range(3):
                mp = mz & (ph_idx == ph)
                if np.any(mp):
                    zone_time[ph, z] = float(dt[mp].sum())

    for m in range(10):
        mm = m_idx == m
        if np.any(mm):
            for r in range(3):
                min_row_t[m, r] = float(dt[mm & (rows == r)].sum())
            min_vel_s[m] = float((v[mm] * dt[mm]).sum())
            min_vel_w[m] = float(dt[mm].sum())

    phase_tot = zone_time.sum(axis=1)
    zone_pct = np.zeros((4, 6), dtype=np.float64)
    for ph in range(4):
        if phase_tot[ph] > 1e-6:
            zone_pct[ph] = (zone_time[ph] / phase_tot[ph]) * 100.0
    zone_avg_vel = np.where(zone_vel_w > 1e-6, zone_vel_s / np.maximum(1e-6, zone_vel_w), 0.0)

    min_tot = min_row_t.sum(axis=1)
    min_has = min_tot > 0.5
    min_rows_pct = np.where(min_tot[:, None] > 1e-6, (min_row_t / np.maximum(1e-6, min_tot[:, None])) * 100.0, 0.0)
    min_avg_vel = np.where(min_vel_w > 1e-6, min_vel_s / np.maximum(1e-6, min_vel_w), 0.0)

    total_dist_m = float(np.sum(np.hypot(np.diff(x), np.diff(y))) / 100.0) if len(x) >= 2 else 0.0
    tot_t = float(dt.sum())
    avg_vel = float((v * dt).sum() / tot_t) if tot_t > 1e-6 else 0.0
    max_vel = float(v.max()) if len(v) else 0.0

    return AnalyticsResult(
        density_norm=den_norm, velocity_ms=vel_map, decay60_norm=dec_norm,
        discrete_bin_norm=disc_bin, zone_pct_phases=zone_pct,
        phase_totals_sec=phase_tot, zone_avg_vel=zone_avg_vel,
        minute_rows_pct=min_rows_pct, minute_avg_vel=min_avg_vel,
        minute_has_data=min_has, total_dist_m=total_dist_m,
        avg_vel_ms=avg_vel, max_vel_ms=max_vel, duration_sec=t_end, n_samples=len(t),
    )


# =============================================================================
# 4. VẼ SÂN 2D CHUẨN BWF + XUẤT 4 BIỂU ĐỒ BÁO CÁO 300 DPI (PNG) & CSV/JSON
# =============================================================================
CMAP_DEN = LinearSegmentedColormap.from_list(
    "bwf_den", [(0.05, 0.16, 0.28, 0.0), (0.12, 0.39, 0.65, 0.60), (0.06, 0.73, 0.51, 0.80),
                (0.98, 0.80, 0.08, 0.90), (0.98, 0.45, 0.09, 0.94), (0.94, 0.27, 0.27, 0.96), (1.0, 0.96, 0.86, 0.98)]
)
CMAP_VEL = LinearSegmentedColormap.from_list(
    "bwf_vel", [(0.12, 0.23, 0.54, 0.85), (0.05, 0.65, 0.91, 0.88), (0.13, 0.77, 0.37, 0.90),
                (0.98, 0.80, 0.08, 0.92), (0.96, 0.25, 0.37, 0.95), (1.0, 0.90, 0.94, 0.98)]
)
CMAP_DEC = LinearSegmentedColormap.from_list(
    "bwf_dec", [(0.06, 0.09, 0.24, 0.0), (0.35, 0.11, 0.53, 0.62), (0.75, 0.15, 0.83, 0.82),
                (0.22, 0.74, 0.97, 0.92), (0.65, 0.95, 0.99, 0.96), (1.0, 1.0, 1.0, 0.98)]
)


def _draw_bwf_court_ax(ax, court_mode: str = "doubles", zone_scheme: str = "bwf", zone_labels: Optional[List[str]] = None):
    """Vẽ chuẩn bản vẽ kỹ thuật nửa sân cầu lông BWF 2D (đủ vạch giao cầu ngắn/dài + lưới 6 ô) trên trục Matplotlib."""
    ax.set_facecolor("#0f5c41")
    ax.add_patch(Rectangle((0, 0), BWF_W, BWF_L, facecolor="#147a56", edgecolor="none", zorder=0))

    if court_mode == "singles":
        ax.add_patch(Rectangle((0, 0), SINGLES_L, BWF_L, facecolor=(0, 0, 0, 0.28), edgecolor="none", zorder=1))
        ax.add_patch(Rectangle((SINGLES_R, 0), BWF_W - SINGLES_R, BWF_L, facecolor=(0, 0, 0, 0.28), edgecolor="none", zorder=1))

    # Các vạch sơn trắng chuẩn BWF
    lw = 1.6
    col = "#f8fafc"
    ax.plot([0, BWF_W, BWF_W, 0, 0], [0, 0, BWF_L, BWF_L, 0], color=col, lw=lw, zorder=5)
    ax.plot([SINGLES_L, SINGLES_L], [0, BWF_L], color=col, lw=lw, zorder=5)
    ax.plot([SINGLES_R, SINGLES_R], [0, BWF_L], color=col, lw=lw, zorder=5)
    ax.plot([0, BWF_W], [SHORT_Y, SHORT_Y], color=col, lw=lw, zorder=5)
    ax.plot([0, BWF_W], [LONG_DBL_Y, LONG_DBL_Y], color=col, lw=lw, zorder=5)
    ax.plot([CENTER_X, CENTER_X], [SHORT_Y, BWF_L], color=col, lw=lw, zorder=5)
    # Đường lưới Y=0
    ax.plot([-15, BWF_W + 15], [0, 0], color="#38bdf8", lw=3.0, zorder=6)

    # Lưới 6 ô chiến thuật (nét đứt)
    _, s1, s2, _ = get_zone_splits(zone_scheme)
    ax.plot([CENTER_X, CENTER_X], [0, BWF_L], color="#e0f2fe", lw=1.2, ls="--", alpha=0.85, zorder=6)
    ax.plot([0, BWF_W], [s1, s1], color="#e0f2fe", lw=1.2, ls="--", alpha=0.85, zorder=6)
    ax.plot([0, BWF_W], [s2, s2], color="#e0f2fe", lw=1.2, ls="--", alpha=0.85, zorder=6)

    if zone_labels is not None:
        splits = get_zone_splits(zone_scheme)
        for z, zm in enumerate(ZONES_META):
            cx = (0 + CENTER_X) * 0.5 if zm["col"] == 0 else (CENTER_X + BWF_W) * 0.5
            cy = (splits[zm["row"]] + splits[zm["row"] + 1]) * 0.5
            ax.text(
                cx, cy, f"{zm['code']} · {zm['name']}\n{zone_labels[z]}",
                ha="center", va="center", fontsize=8.0, fontweight="bold", color="white", zorder=8,
                bbox=dict(boxstyle="round,pad=0.28", facecolor="#0b1120", edgecolor="#cbd5e1", alpha=0.72, lw=0.8),
            )

    ax.set_xlim(-22, BWF_W + 22)
    ax.set_ylim(BWF_L + 22, -22)  # Lưới ở trên cùng (Y=0), biên cuối ở dưới (Y=670)
    ax.set_aspect("equal")
    ax.set_xticks([0, SINGLES_L, CENTER_X, SINGLES_R, BWF_W])
    ax.set_xticklabels(["0", "0.46", "3.05", "5.64", "6.10"], fontsize=7.0)
    ax.set_xlabel("Chiều rộng sân (m)", fontsize=7.8, labelpad=3)
    ax.set_yticks([0, SHORT_Y, s2, LONG_DBL_Y, BWF_L])
    ax.set_yticklabels(["0m\n(Lưới)", "1.98m", f"{s2/100:.2f}m", "5.94m", "6.70m"], fontsize=7.2)


def export_full_match_bwf_heatmap(
    track: Dict[str, np.ndarray],
    out_dir: str,
    sigma_detail_cm: float = 8.8,
) -> Tuple[str, str]:
    """
    Xuất Heatmap tổng cả trận theo đúng phong cách chuẩn cầu lông BWF (giống ảnh mẫu người dùng yêu cầu):
      - Nền thảm xanh rêu chuẩn giải đấu (#467c52)
      - KDE độ chi tiết cao (lưới 2.5 cm/ô, σ ≈ 11 cm) với ngưỡng cắt biên đảo hữu cơ sắc nét
      - Dải màu Thể thao BWF: Xanh dương đại dương -> Xanh ngọc -> Vàng lục -> Đỏ gạch nóng
      - Hệ vạch kẻ trắng chuẩn BWF sắc nét nổi lên trên cùng (biên đôi, biên đơn, giao cầu ngắn 1.98m, dài đôi 5.94m, trục giữa 3.05m).
    Xuất 2 bản: (1) Bản sạch không chữ (fig0_full_match_heatmap.png) và (2) Bản có thước đo & thang màu cho báo cáo Người 4.
    """
    os.makedirs(out_dir, exist_ok=True)
    # Lưới độ phân giải cao 2.5 cm / ô (244 x 268) giữ trọn chi tiết từng cụm tách bước & các đảo nhỏ quanh biên
    gw, gh, cell = 244, 268, 2.5
    raw = np.zeros((gh, gw), dtype=np.float64)
    gx = np.clip((track["x"] / cell).astype(np.int32), 0, gw - 1)
    gy = np.clip((track["y"] / cell).astype(np.int32), 0, gh - 1)
    np.add.at(raw, (gy, gx), track["dt"])

    # Kết hợp đa tỉ lệ mịn (0.82*fine σ=11cm + 0.18*mid σ=22cm) + chuẩn hóa bền vững phân vị 99.4% để nổi rõ nhiều đỉnh nóng trung tâm!
    fine = gaussian_smooth_2d(raw, sigma_detail_cm / cell)
    mid = gaussian_smooth_2d(raw, (sigma_detail_cm * 2.0) / cell)
    f_ref = float(np.percentile(fine[fine > 0], 99.4)) if np.any(fine > 0) else 1e-6
    m_ref = float(np.percentile(mid[mid > 0], 99.4)) if np.any(mid > 0) else 1e-6
    den = np.clip(0.82 * (fine / max(f_ref, 1e-6)) + 0.18 * (mid / max(m_ref, 1e-6)), 0.0, 1.0)
    d_vis = np.power(den, 0.78)

    # Dải màu khớp chính xác ảnh mẫu: Ocean Blue -> Teal -> Aqua -> Chartreuse Yellow-Green -> Warm Orange -> Deep Rust Red
    bwf_cmap = LinearSegmentedColormap.from_list(
        "bwf_match_classic",
        [
            (0.00, (0.12, 0.42, 0.62)),  # Deep Ocean Blue (outer skirt & micro-islands)
            (0.28, (0.14, 0.54, 0.64)),  # Ocean Slate Blue
            (0.46, (0.14, 0.68, 0.56)),  # Teal / Aqua Green
            (0.66, (0.60, 0.74, 0.19)),  # Chartreuse Yellow-Green
            (0.84, (0.78, 0.54, 0.14)),  # Warm Amber Orange
            (1.00, (0.64, 0.21, 0.12)),  # Deep Burnt Red-Brown Hot Peaks
        ],
    )

    # Tạo ảnh nền thảm xanh matte chuẩn BWF (#467c52) độ phân giải cao (915 x 1005 px)
    out_w, out_h = 915, 1005
    d_hi = cv2.resize(d_vis.astype(np.float32), (out_w, out_h), interpolation=cv2.INTER_CUBIC)
    bg_rgb = np.full((out_h, out_w, 3), (70, 124, 82), dtype=np.float32)

    # Mặt nạ cắt biên đảo sắc nét giống ảnh mẫu (giữ trọn các đảo bước chân phân tán quanh biên sân)
    t_cut = 0.075
    norm_in = np.clip((d_hi - t_cut) / (1.0 - t_cut), 0.0, 1.0)
    heat_rgb = (bwf_cmap(norm_in)[:, :, :3] * 255.0).astype(np.float32)
    alpha = np.clip((d_hi - (t_cut - 0.010)) / 0.020, 0.0, 1.0) * 0.90
    comp_rgb = np.clip(bg_rgb * (1.0 - alpha[:, :, None]) + heat_rgb * alpha[:, :, None], 0, 255).astype(np.uint8)
    comp_bgr = cv2.cvtColor(comp_rgb, cv2.COLOR_RGB2BGR)

    # Vẽ hệ vạch sơn trắng chuẩn BWF sắc nét đè lên trên Heatmap (đúng tỉ lệ cm -> px)
    sx, sy = out_w / BWF_W, out_h / BWF_L
    def P(wx: float, wy: float) -> Tuple[int, int]:
        return (int(round(wx * sx)), int(round(wy * sy)))

    lw = 6
    white = (248, 250, 248)
    # 2 biên đơn dọc (X=46, X=564)
    cv2.line(comp_bgr, P(SINGLES_L, 0), P(SINGLES_L, BWF_L), white, lw, cv2.LINE_AA)
    cv2.line(comp_bgr, P(SINGLES_R, 0), P(SINGLES_R, BWF_L), white, lw, cv2.LINE_AA)
    # Vạch giao cầu ngắn (Y=198)
    cv2.line(comp_bgr, P(0, SHORT_Y), P(BWF_W, SHORT_Y), white, lw, cv2.LINE_AA)
    # Vạch giao cầu dài đôi (Y=594)
    cv2.line(comp_bgr, P(0, LONG_DBL_Y), P(BWF_W, LONG_DBL_Y), white, lw, cv2.LINE_AA)
    # Đường trục giữa (X=305, chỉ từ vạch giao cầu ngắn Y=198 đến biên cuối Y=670)
    cv2.line(comp_bgr, P(CENTER_X, SHORT_Y), P(CENTER_X, BWF_L), white, lw, cv2.LINE_AA)
    # Viền biên ngoài (biên đôi trái/phải & biên cuối)
    cv2.line(comp_bgr, P(2, 0), P(2, BWF_L), white, 4, cv2.LINE_AA)
    cv2.line(comp_bgr, P(BWF_W - 2, 0), P(BWF_W - 2, BWF_L), white, 4, cv2.LINE_AA)
    cv2.line(comp_bgr, P(0, BWF_L - 2), P(BWF_W, BWF_L - 2), white, 4, cv2.LINE_AA)

    p_clean = os.path.join(out_dir, "fig0_full_match_heatmap.png")
    cv2.imwrite(p_clean, comp_bgr)

    # Xuất thêm bản Báo cáo (có tiêu đề, kích thước BWF và thang màu Colorbar chuẩn cho Người 4)
    fig, ax = plt.subplots(figsize=(6.8, 7.6), dpi=300)
    fig.patch.set_facecolor("white")
    ax.imshow(cv2.cvtColor(comp_bgr, cv2.COLOR_BGR2RGB), extent=[0, BWF_W, BWF_L, 0], origin="upper")
    ax.set_xticks([0, SINGLES_L, CENTER_X, SINGLES_R, BWF_W])
    ax.set_xticklabels(["0", "0.46", "3.05", "5.64", "6.10"], fontsize=8.5)
    ax.set_xlabel("Chiều rộng sân chuẩn BWF (m)", fontsize=9.5, fontweight="bold")
    ax.set_yticks([0, SHORT_Y, LONG_DBL_Y, BWF_L])
    ax.set_yticklabels(["0.00m (Lưới)", "1.98m (Ngắn)", "5.94m (Dài đôi)", "6.70m (Biên cuối)"], fontsize=8.5)
    ax.set_title("Heatmap Tổng Cả Trận (10 Phút) · Spatio-Temporal KDE BWF 2D", fontsize=11.5, fontweight="bold", pad=10)
    sm = plt.cm.ScalarMappable(cmap=bwf_cmap, norm=plt.Normalize(vmin=0.0, vmax=1.0))
    sm.set_array([])
    cb = fig.colorbar(sm, ax=ax, fraction=0.044, pad=0.03)
    cb.set_label("Mật độ tập trung bước chân chuẩn hóa (Thấp → Cao)", fontsize=8.5)
    fig.tight_layout()
    p_report = os.path.join(out_dir, "fig0_full_match_heatmap_report.png")
    fig.savefig(p_report, dpi=300, facecolor="white")
    plt.close(fig)
    return p_clean, p_report


def export_report_bundle(
    res: AnalyticsResult,
    track: Dict[str, np.ndarray],
    out_dir: str,
    court_mode: str = "doubles",
    zone_scheme: str = "bwf",
    sigma_cm: float = 42.0,
) -> Dict[str, str]:
    """Xuất trọn bộ Heatmap tổng cả trận + 4 biểu đồ PNG 300 DPI + CSV + JSON cho Người 4 viết báo cáo."""
    os.makedirs(out_dir, exist_ok=True)
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Segoe UI", "Arial"]
    plt.rcParams["axes.unicode_minus"] = False
    paths: Dict[str, str] = {}

    p_clean, p_rep = export_full_match_bwf_heatmap(track, out_dir)
    paths["fig0_full_match_clean"] = p_clean
    paths["fig0_full_match_report"] = p_rep

    # -------------------------------------------------------------------------
    # FIG 1: 3 LỚP SPATIO-TEMPORAL KDE HEATMAP (1) Mật độ 10p | (2) Velocity | (3) Time-Decay 60s
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 6.2), dpi=300)
    fig.patch.set_facecolor("white")
    extent = [0, BWF_W, BWF_L, 0]

    lbl_den = [f"{res.zone_pct_phases[3, z]:.1f}%" for z in range(6)]
    lbl_vel = [f"{res.zone_avg_vel[z]:.2f} m/s" for z in range(6)]

    # Panel 1: Cumulative Density 10m
    _draw_bwf_court_ax(axes[0], court_mode, zone_scheme, lbl_den)
    im0 = axes[0].imshow(np.power(res.density_norm, 0.78), extent=extent, origin="upper", cmap=CMAP_DEN, vmin=0, vmax=1, interpolation="bilinear", zorder=3)
    axes[0].contour(np.linspace(0, BWF_W, GRID_W), np.linspace(0, BWF_L, GRID_H), res.density_norm, levels=[0.30, 0.55, 0.80], colors="white", linewidths=0.7, alpha=0.55, zorder=4)
    axes[0].set_title("(1) Mật độ tích lũy 10 phút\n(Gaussian KDE · σ = {:.0f} cm)".format(sigma_cm), fontsize=10.5, fontweight="bold", pad=8)
    cb0 = fig.colorbar(im0, ax=axes[0], fraction=0.042, pad=0.03)
    cb0.set_label("Mật độ chuẩn hóa", fontsize=8)

    # Panel 2: Velocity Map (m/s)
    _draw_bwf_court_ax(axes[1], court_mode, zone_scheme, lbl_vel)
    vel_masked = np.ma.masked_where(res.velocity_ms < 0, res.velocity_ms)
    im1 = axes[1].imshow(vel_masked, extent=extent, origin="upper", cmap=CMAP_VEL, vmin=0.0, vmax=5.5, interpolation="bilinear", zorder=3)
    axes[1].set_title("(2) Velocity Map (m/s)\n(Vận tốc TB {:.2f} · Max {:.2f} m/s)".format(res.avg_vel_ms, res.max_vel_ms), fontsize=10.5, fontweight="bold", pad=8)
    cb1 = fig.colorbar(im1, ax=axes[1], fraction=0.042, pad=0.03)
    cb1.set_label("Vận tốc cục bộ (m/s)", fontsize=8)

    # Panel 3: Time-Decay 60s
    _draw_bwf_court_ax(axes[2], court_mode, zone_scheme, None)
    im2 = axes[2].imshow(np.power(res.decay60_norm, 0.78), extent=extent, origin="upper", cmap=CMAP_DEC, vmin=0, vmax=1, interpolation="bilinear", zorder=3)
    # Vẽ quỹ đạo 20 giây cuối
    t_mask = (track["t"] <= res.duration_sec) & (track["t"] >= max(0.0, res.duration_sec - 20.0))
    if np.sum(t_mask) >= 2:
        axes[2].plot(track["x"][t_mask], track["y"][t_mask], color="white", lw=1.3, alpha=0.85, zorder=7)
        axes[2].scatter([track["x"][t_mask][-1]], [track["y"][t_mask][-1]], color="#38bdf8", edgecolors="white", s=45, zorder=9)
    t0_w = max(0, int(round(res.duration_sec - 60)))
    t1_w = int(round(res.duration_sec))
    axes[2].set_title(f"(3) Time-Decay 60s\n(Cửa sổ {t0_w//60:02d}:{t0_w%60:02d} → {t1_w//60:02d}:{t1_w%60:02d})", fontsize=10.5, fontweight="bold", pad=8)
    cb2 = fig.colorbar(im2, ax=axes[2], fraction=0.042, pad=0.03)
    cb2.set_label("Trọng số hoạt động 60s", fontsize=8)

    fig.suptitle(
        f"Sân Cầu Lông 2D BWF ({'Đôi 6.10×6.70m' if court_mode == 'doubles' else 'Đơn 5.18×6.70m'}) · Spatio-Temporal KDE Heatmap 3 Lớp  |  Quãng đường: {res.total_dist_m:.0f} m",
        fontsize=12.5, fontweight="bold", y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p1 = os.path.join(out_dir, "fig1_kde_3layers.png")
    fig.savefig(p1, dpi=300, facecolor="white")
    plt.close(fig)
    paths["fig1_kde_3layers"] = p1

    # -------------------------------------------------------------------------
    # FIG 2: SO SÁNH NÂNG CẤP ĐẾM Ô (+1) vs SPATIO-TEMPORAL KDE GAUSSIAN
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 5.8), dpi=300)
    fig.patch.set_facecolor("white")
    _draw_bwf_court_ax(axes[0], court_mode, zone_scheme, None)
    axes[0].imshow(np.power(res.discrete_bin_norm, 0.78), extent=extent, origin="upper", cmap=CMAP_DEN, vmin=0, vmax=1, interpolation="nearest", zorder=3)
    axes[0].set_title("Phương pháp cũ: Đếm ô rời rạc (+1)\n(Lưới 20×20 cm — đứt bậc răng cưa biên ô)", fontsize=10.5, fontweight="bold")

    _draw_bwf_court_ax(axes[1], court_mode, zone_scheme, lbl_den)
    axes[1].imshow(np.power(res.density_norm, 0.78), extent=extent, origin="upper", cmap=CMAP_DEN, vmin=0, vmax=1, interpolation="bilinear", zorder=3)
    axes[1].contour(np.linspace(0, BWF_W, GRID_W), np.linspace(0, BWF_L, GRID_H), res.density_norm, levels=[0.30, 0.55, 0.80], colors="white", linewidths=0.8, alpha=0.6, zorder=4)
    axes[1].set_title(f"Nâng cấp: Spatio-Temporal KDE Gaussian\n(Làm mượt liên tục σ = {sigma_cm:.0f} cm + đồng mức)", fontsize=10.5, fontweight="bold")

    fig.suptitle("So sánh Trực quan: Đếm Ô (+1) vs Spatio-Temporal KDE Làm Mượt Gaussian", fontsize=12, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p2 = os.path.join(out_dir, "fig2_grid_vs_kde.png")
    fig.savefig(p2, dpi=300, facecolor="white")
    plt.close(fig)
    paths["fig2_grid_vs_kde"] = p2

    # -------------------------------------------------------------------------
    # FIG 3: THỐNG KÊ % THỜI GIAN Ở 6 Ô THEO TỪNG MỐC PHÚT (1-3, 4-7, 8-10)
    # -------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10.5, 5.4), dpi=300)
    fig.patch.set_facecolor("white")
    x_pos = np.arange(6)
    bar_w = 0.25
    phase_cfg = [
        (0, "Phút 1–3 (00:00–03:00)", "#0284c7"),
        (1, "Phút 4–7 (03:00–07:00)", "#f59e0b"),
        (2, "Phút 8–10 (07:00–10:00)", "#e11d48"),
    ]
    for idx_p, (ph, lbl, col) in enumerate(phase_cfg):
        vals = res.zone_pct_phases[ph]
        bars = ax.bar(x_pos + (idx_p - 1) * bar_w, vals, width=bar_w * 0.92, label=lbl, color=col, edgecolor="white", linewidth=0.8)
        for b, v in zip(bars, vals):
            if v >= 1.0:
                ax.text(b.get_x() + b.get_width() * 0.5, v + 0.6, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#1e293b")

    ax.set_xticks(x_pos)
    ax.set_xticklabels([f"{zm['code']}\n{zm['name']}" for zm in ZONES_META], fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Tỉ lệ thời gian hiện diện (%)", fontsize=10, fontweight="bold")
    ax.set_ylim(0, max(35.0, float(res.zone_pct_phases[:3].max()) * 1.18))
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.set_axisbelow(True)
    ax.legend(frameon=True, facecolor="#f8fafc", fontsize=9)
    ax.set_title("Thống kê % Thời gian ở 6 Ô Chiến Thuật theo 3 Mốc Phút (1–3 · 4–7 · 8–10)", fontsize=12, fontweight="bold", pad=12)
    fig.tight_layout()
    p3 = os.path.join(out_dir, "fig3_6zones_by_phase.png")
    fig.savefig(p3, dpi=300, facecolor="white")
    plt.close(fig)
    paths["fig3_6zones_by_phase"] = p3

    # -------------------------------------------------------------------------
    # FIG 4: DIỄN BIẾN DỊCH CHUYỂN CHIẾN THUẬT & VẬN TỐC TB THEO TỪNG PHÚT (1->10)
    # -------------------------------------------------------------------------
    fig, ax1 = plt.subplots(figsize=(10.5, 4.8), dpi=300)
    fig.patch.set_facecolor("white")
    mins = np.arange(1, 11)
    ok_m = res.minute_has_data

    # Tô nền phân pha 1-3, 4-7, 8-10
    ax1.axvspan(0.5, 3.5, color="#e0f2fe", alpha=0.45, label="_nolegend_")
    ax1.axvspan(3.5, 7.5, color="#fef3c7", alpha=0.45, label="_nolegend_")
    ax1.axvspan(7.5, 10.5, color="#ffe4e6", alpha=0.45, label="_nolegend_")

    l1 = ax1.plot(mins[ok_m], res.minute_rows_pct[ok_m, 0], "-o", color="#0284c7", lw=2.3, ms=5.5, label="% Lưới (Z1+Z2)")
    l2 = ax1.plot(mins[ok_m], res.minute_rows_pct[ok_m, 1], "-s", color="#059669", lw=2.3, ms=5.5, label="% Giữa sân (Z3+Z4)")
    l3 = ax1.plot(mins[ok_m], res.minute_rows_pct[ok_m, 2], "-^", color="#e11d48", lw=2.3, ms=5.5, label="% Cuối sân (Z5+Z6)")
    ax1.set_xlabel("Mốc thời gian trận đấu (Phút)", fontsize=10, fontweight="bold")
    ax1.set_ylabel("Tỉ lệ thời gian theo tầng sân (%)", fontsize=10, fontweight="bold")
    ax1.set_xticks(mins)
    ax1.set_xticklabels([f"Phút {m}" for m in mins], fontsize=8.8)
    ax1.set_ylim(0, 85)
    ax1.grid(axis="y", linestyle="--", alpha=0.45)

    ax2 = ax1.twinx()
    l4 = ax2.plot(mins[ok_m], res.minute_avg_vel[ok_m], "--D", color="#d97706", lw=2.0, ms=5.0, label="Vận tốc TB (m/s)")
    ax2.set_ylabel("Vận tốc trung bình (m/s)", fontsize=10, fontweight="bold", color="#b45309")
    ax2.set_ylim(0, max(4.2, float(res.minute_avg_vel.max()) * 1.25))
    ax2.tick_params(axis="y", labelcolor="#b45309")

    lines = l1 + l2 + l3 + l4
    ax1.legend(lines, [l.get_label() for l in lines], loc="upper right", frameon=True, facecolor="white", fontsize=8.5, ncol=2)
    ax1.set_title("Diễn biến Dịch chuyển Chiến thuật (Lưới / Giữa / Cuối) & Vận tốc Chạy qua 10 Phút", fontsize=11.8, fontweight="bold", pad=10)
    fig.tight_layout()
    p4 = os.path.join(out_dir, "fig4_minute_evolution.png")
    fig.savefig(p4, dpi=300, facecolor="white")
    plt.close(fig)
    paths["fig4_minute_evolution"] = p4

    # -------------------------------------------------------------------------
    # CSV & JSON BẢNG SỐ LIỆU CHUẨN CHO NGƯỜI 4
    # -------------------------------------------------------------------------
    p_csv = os.path.join(out_dir, "report_stats_6zones.csv")
    with open(p_csv, "w", encoding="utf-8-sig", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["O_Chien_Thuat", "Ten_O", "Phut_1_3_pct", "Phut_4_7_pct", "Phut_8_10_pct", "Tong_10p_pct", "Van_Toc_TB_ms"])
        for z, zm in enumerate(ZONES_META):
            wr.writerow([
                zm["code"], zm["name"],
                f"{res.zone_pct_phases[0, z]:.2f}",
                f"{res.zone_pct_phases[1, z]:.2f}",
                f"{res.zone_pct_phases[2, z]:.2f}",
                f"{res.zone_pct_phases[3, z]:.2f}",
                f"{res.zone_avg_vel[z]:.3f}",
            ])
        wr.writerow([])
        wr.writerow(["Phut", "Luoi_pct", "Giua_pct", "Cuoi_pct", "Van_Toc_TB_ms"])
        for m in range(10):
            if res.minute_has_data[m]:
                wr.writerow([m + 1, f"{res.minute_rows_pct[m,0]:.2f}", f"{res.minute_rows_pct[m,1]:.2f}", f"{res.minute_rows_pct[m,2]:.2f}", f"{res.minute_avg_vel[m]:.3f}"])
    paths["csv"] = p_csv

    p_json = os.path.join(out_dir, "report_summary.json")
    summary = {
        "project": "Du_An_2_BWF_SpatioTemporal_KDE",
        "court_mode": court_mode,
        "zone_scheme": zone_scheme,
        "gaussian_sigma_cm": sigma_cm,
        "duration_sec": round(res.duration_sec, 2),
        "samples": res.n_samples,
        "total_distance_m": round(res.total_dist_m, 2),
        "avg_velocity_ms": round(res.avg_vel_ms, 3),
        "max_velocity_ms": round(res.max_vel_ms, 3),
        "zones_6_by_phase_pct": [
            {
                "code": zm["code"], "name": zm["name"],
                "min_1_3": round(float(res.zone_pct_phases[0, z]), 2),
                "min_4_7": round(float(res.zone_pct_phases[1, z]), 2),
                "min_8_10": round(float(res.zone_pct_phases[2, z]), 2),
                "total_10m": round(float(res.zone_pct_phases[3, z]), 2),
                "avg_velocity_ms": round(float(res.zone_avg_vel[z]), 3),
            }
            for z, zm in enumerate(ZONES_META)
        ],
    }
    with open(p_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    paths["json"] = p_json
    return paths


# =============================================================================
# 5. CHẾ ĐỘ XEM REAL-TIME 3 LỚP KDE BẰNG OPENCV (--realtime)
# =============================================================================
def _render_cv_panel(grid_val: np.ndarray, title: str, cmap_code: int, zone_scheme: str, masked: bool = False) -> np.ndarray:
    pw, ph = 320, 380
    canvas = np.full((ph, pw, 3), (24, 18, 14), dtype=np.uint8)
    ox, oy, cw, ch = 22, 42, 276, 304
    cv2.rectangle(canvas, (ox, oy), (ox + cw, oy + ch), (60, 118, 22), -1)

    norm_u8 = np.clip(grid_val * 255.0, 0, 255).astype(np.uint8)
    heat = cv2.applyColorMap(norm_u8, cmap_code)
    heat_r = cv2.resize(heat, (cw, ch), interpolation=cv2.INTER_LINEAR)
    alpha = cv2.resize(np.clip(grid_val, 0.0, 1.0).astype(np.float32), (cw, ch), interpolation=cv2.INTER_LINEAR)
    if masked:
        alpha = np.where(alpha > 0.01, 0.78, 0.0).astype(np.float32)
    else:
        alpha = np.clip(np.power(alpha, 0.65) * 0.90, 0.0, 0.90)
    roi = canvas[oy:oy + ch, ox:ox + cw].astype(np.float32)
    canvas[oy:oy + ch, ox:ox + cw] = np.clip(roi * (1.0 - alpha[:, :, None]) + heat_r.astype(np.float32) * alpha[:, :, None], 0, 255).astype(np.uint8)

    def W2P(wx: float, wy: float) -> Tuple[int, int]:
        return (int(round(ox + (wx / BWF_W) * cw)), int(round(oy + (wy / BWF_L) * ch)))

    # Vạch chuẩn BWF
    cv2.rectangle(canvas, W2P(0, 0), W2P(BWF_W, BWF_L), (245, 250, 248), 2, cv2.LINE_AA)
    cv2.line(canvas, W2P(SINGLES_L, 0), W2P(SINGLES_L, BWF_L), (245, 250, 248), 1, cv2.LINE_AA)
    cv2.line(canvas, W2P(SINGLES_R, 0), W2P(SINGLES_R, BWF_L), (245, 250, 248), 1, cv2.LINE_AA)
    cv2.line(canvas, W2P(0, SHORT_Y), W2P(BWF_W, SHORT_Y), (245, 250, 248), 1, cv2.LINE_AA)
    cv2.line(canvas, W2P(0, LONG_DBL_Y), W2P(BWF_W, LONG_DBL_Y), (245, 250, 248), 1, cv2.LINE_AA)
    cv2.line(canvas, W2P(CENTER_X, SHORT_Y), W2P(CENTER_X, BWF_L), (245, 250, 248), 1, cv2.LINE_AA)
    cv2.line(canvas, (ox - 6, oy), (ox + cw + 6, oy), (248, 189, 56), 3, cv2.LINE_AA)

    _, s1, s2, _ = get_zone_splits(zone_scheme)
    cv2.line(canvas, W2P(CENTER_X, 0), W2P(CENTER_X, BWF_L), (230, 220, 140), 1, cv2.LINE_AA)
    cv2.line(canvas, W2P(0, s2), W2P(BWF_W, s2), (230, 220, 140), 1, cv2.LINE_AA)
    cv2.putText(canvas, title, (14, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (240, 245, 250), 1, cv2.LINE_AA)
    return canvas


def run_realtime_viewer(track: Dict[str, np.ndarray], args):
    win = "Du an 2: Spatio-Temporal KDE 3 Lop Real-Time (Space: Tam dung | s: Xuat PNG | r: Chay lai | q: Thoat)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    t_cur = 10.0
    t_max = float(track["t"][-1])
    paused = False
    while True:
        res = compute_spatio_temporal_kde(track, t_now=t_cur, sigma_cm=args.sigma, zone_scheme=args.zones)
        p1 = _render_cv_panel(res.density_norm, f"(1) Density KDE ({int(t_cur)//60:02d}:{int(t_cur)%60:02d})", cv2.COLORMAP_TURBO, args.zones)
        vel_n = np.where(res.velocity_ms >= 0, np.clip(res.velocity_ms / 5.5, 0.0, 1.0), 0.0)
        p2 = _render_cv_panel(vel_n, f"(2) Velocity Map (TB {res.avg_vel_ms:.2f} m/s)", cv2.COLORMAP_PLASMA, args.zones, masked=True)
        p3 = _render_cv_panel(res.decay60_norm, "(3) Time-Decay 60s (Dich chuyen)", cv2.COLORMAP_INFERNO, args.zones)
        combined = np.hstack([p1, p2, p3])
        cv2.imshow(win, combined)
        key = cv2.waitKey(30) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord(" "):
            paused = not paused
        elif key == ord("r"):
            t_cur = 5.0
        elif key == ord("s"):
            full_res = compute_spatio_temporal_kde(track, t_now=t_cur, sigma_cm=args.sigma, zone_scheme=args.zones)
            paths = export_report_bundle(full_res, track, args.out_dir, court_mode=args.mode, zone_scheme=args.zones, sigma_cm=args.sigma)
            print(f"[Da xuat Heatmap tai {int(t_cur)//60:02d}:{int(t_cur)%60:02d}] -> {os.path.abspath(args.out_dir)}")
        if not paused:
            t_cur += 2.0
            if t_cur > t_max:
                t_cur = 5.0
    cv2.destroyAllWindows()


def print_summary_table(res: AnalyticsResult):
    print("=" * 78)
    print("THONG KE % THOI GIAN TAI 6 O CHIEN THUAT THEO MOC PHUT (1-3 | 4-7 | 8-10)")
    print("=" * 78)
    print(f"{'O chien thuật':<20} | {'Phut 1-3':>9} | {'Phut 4-7':>9} | {'Phut 8-10':>9} | {'Tong 10p':>9} | {'TB (m/s)':>8}")
    print("-" * 78)
    for z, zm in enumerate(ZONES_META):
        print(
            f"{zm['code'] + ' - ' + zm['name']:<20} | "
            f"{res.zone_pct_phases[0, z]:8.1f}% | "
            f"{res.zone_pct_phases[1, z]:8.1f}% | "
            f"{res.zone_pct_phases[2, z]:8.1f}% | "
            f"{res.zone_pct_phases[3, z]:8.1f}% | "
            f"{res.zone_avg_vel[z]:8.2f}"
        )
    print("-" * 78)
    print(f"Tong quang duong: {res.total_dist_m:.1f} m | Van toc TB: {res.avg_vel_ms:.2f} m/s | But toc Max: {res.max_vel_ms:.2f} m/s")
    print("=" * 78)


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    default_out = os.path.join(script_dir, "report_exports")

    parser = argparse.ArgumentParser(description="Du an 2: San 2D BWF + Spatio-Temporal KDE Heatmap 3 Lop + Xuat Bieu Do Nguoi 4")
    parser.add_argument("--demo", action="store_true", help="Chay du lieu mo phong tran dau 10 phut (3 pha chien thuat)")
    parser.add_argument("--track", type=str, default=DEFAULT_TRACK_PATH or None, help="Duong dan file quy dao CSV/JSON (t,x_cm,y_cm) hoac (t,u,v)")
    parser.add_argument("--homography", type=str, default=DEFAULT_HOMOGRAPHY_PATH or None, help="Duong dan homography.json xuat tu Du an 1 (dung khi track la pixel u,v)")
    parser.add_argument("--mode", choices=["doubles", "singles"], default=DEFAULT_COURT_MODE, help="Chuan san 2D: doubles (6.10x6.70m) | singles (5.18x6.70m)")
    parser.add_argument("--zones", choices=["bwf", "equal"], default=DEFAULT_ZONE_SCHEME, help="Cach chia 6 o: bwf (0-1.98-4.60-6.70m) | equal (3x2 deu)")
    parser.add_argument("--sigma", type=float, default=DEFAULT_SIGMA_CM, help="Ban kinh Gaussian KDE sigma (cm), mac dinh 42 cm")
    parser.add_argument("--out-dir", type=str, default=default_out, help="Thu muc xuat anh bieu do 300 DPI + CSV + JSON cho Nguoi 4")
    parser.add_argument("--realtime", action="store_true", default=DEFAULT_SHOW_REALTIME, help="Mo cua so OpenCV xem 3 lop KDE chay Real-Time")
    parser.add_argument("--show", action="store_true", help="Tu dong mo cua so xem truoc anh Heatmap tong & 3 lop sau khi xuat")
    args = parser.parse_args()

    if args.track and not args.demo:
        H = load_homography_json(args.homography) if args.homography else None
        track = load_track_file(args.track, H)
    else:
        track = generate_demo_10min_match(seed=202604)

    if args.realtime:
        run_realtime_viewer(track, args)
        return

    res = compute_spatio_temporal_kde(track, sigma_cm=args.sigma, zone_scheme=args.zones)
    print_summary_table(res)
    paths = export_report_bundle(res, track, args.out_dir, court_mode=args.mode, zone_scheme=args.zones, sigma_cm=args.sigma)
    print("\nDa xuat bo bieu do & so lieu cho Nguoi 4:")
    for k, p in paths.items():
        print(f"  - {k:<22}: {os.path.abspath(p)}")
    if args.show:
        im0 = cv2.imread(paths["fig0_full_match_clean"])
        im1 = cv2.imread(paths["fig1_kde_3layers"])
        if im0 is not None:
            cv2.namedWindow("Heatmap Tong Ca Tran (BWF)", cv2.WINDOW_NORMAL)
            cv2.resizeWindow("Heatmap Tong Ca Tran (BWF)", 540, 595)
            cv2.imshow("Heatmap Tong Ca Tran (BWF)", im0)
        if im1 is not None:
            cv2.namedWindow("3 Lop Spatio-Temporal KDE Heatmap", cv2.WINDOW_NORMAL)
            cv2.resizeWindow("3 Lop Spatio-Temporal KDE Heatmap", 1200, 480)
            cv2.imshow("3 Lop Spatio-Temporal KDE Heatmap", im1)
        print("\nDang hien cua so xem truoc Heatmap — nhan phim bat ky tren cua so anh de dong.")
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
