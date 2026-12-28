#!/usr/bin/env python3
"""
Badminton Activity Heatmap — Giao diện Desktop tổng hợp đầy đủ (v0.7.0 + Navy UI)
Tích hợp trực tiếp toàn bộ 4 mô-đun của nhóm:
  [1] Auto / Click 4 góc sân & Homography BWF 610x670 cm (court_auto_calib.py)
  [2] MobileNet-SSD + Focal Loss + TinyUNet v2 bắt 2 chân (HybridMobileNetFeetAdapter)
  [3] SingleHalfCourtTracker + Airborne Gate + World Model (single_half_tracker.py)
  [4] Live Spatio-Temporal KDE Heatmap: Mật độ (log) / Vận tốc Nadaraya-Watson (m/s)

Chuẩn độ phân giải:
  - Input video được chuẩn hóa về 720p (1280x720) giữ nguyên tỉ lệ khung hình.
  - Video xuất ra ("Xuất Video 720p") luôn đúng chuẩn 1280x720 (Trái 864x720 + Phải 416x720),
    chạy trên tracker & buffer độc lập nên không làm hỏng phiên đang xem.

Chạy từ thư mục gốc repo:
  python app.py
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import filedialog, messagebox

from player_foot_tracking.config import TrackingConfig
from player_foot_tracking.core.adapters import MobileNetSSDAdapter
from player_foot_tracking.core.court_auto_calib import (
    CourtSceneVerifier,
    DynamicCourtHomographyTracker,
    auto_calibrate_video_homography,
)
from player_foot_tracking.core.feet_estimator import FeetEstimator
from player_foot_tracking.core.single_half_tracker import (
    HALF_COURT_H_CM,
    HALF_COURT_W_CM,
    SingleHalfCourtTracker,
    refine_full_history,
)
from player_foot_tracking.run_mobilenet_tracker import (
    HybridMobileNetFeetAdapter,
    _default_near_half_H,
)

try:
    from player_foot_tracking.core.world_model import (
        PhysicsBWFWorldModel,
        TinyMLPWorldModel,
        VisualKinematicWorldModel,
    )
except Exception:
    PhysicsBWFWorldModel = None  # type: ignore
    TinyMLPWorldModel = None  # type: ignore
    VisualKinematicWorldModel = None  # type: ignore

import heatmap_engine as hm_eng
# Dùng thẳng hằng số chuẩn BWF & kích thước lưới từ heatmap_engine.py
GRID_W = hm_eng.GRID_W
GRID_H = hm_eng.GRID_H
# ---------------------------------------------------------------------------
# Đường dẫn tương đối chuẩn GitHub Repo
# ---------------------------------------------------------------------------
APP_DIR = Path(__file__).resolve().parent
WEIGHTS_SSD = APP_DIR / "weights" / "mobilenet_ssd_focal_best.pth"
WEIGHTS_FEET = APP_DIR / "weights" / "feet_mini_unet_v2.pth"
WEIGHTS_WM = APP_DIR / "weights" / "world_model_mlp.pth"

# Chuẩn độ phân giải xử lý & xuất video (720p)
OUT_720P_W = 1280
OUT_720P_H = 720

# Kích thước bản đồ sân 2D BWF (610 x 670 cm)
COURT_PX_W = 420
COURT_PX_H = int(round(COURT_PX_W * (HALF_COURT_H_CM / HALF_COURT_W_CM)))  # ~461 px
COURT_PAD = 22
GRID_W = 122  # 5 cm / ô
GRID_H = 134
VEL_DISPLAY_MAX_MS = 5.5  # Khớp thang Velocity Map trong heatmap_engine.py

# Bảng màu đồng bộ theo giao diện HTML (Dark Slate + Sky Blue + Emerald)
BG_DARK = "#060b14"        # Nền tổng thể tối sâu
BG_CHROME = "#0b1220"      # Thanh topbar / thanh đáy
BG_PANEL = "#0f172a"       # Nền panel chính
BG_CARD = "#162032"        # Nền thẻ thông số / nút phụ
BG_CARD_HOVER = "#1e2c45"  # Hover nút phụ
SHADOW = "#02050b"
BORDER = "#1e293b"         # Viền mảnh tinh tế giống bản HTML
BORDER_GLOW = "#334155"    # Viền thẻ / điểm nhấn nhẹ
TEXT_MAIN = "#f8fafc"      # Chữ trắng sáng
TEXT_MUTED = "#94a3b8"     # Chữ phụ xám xanh

ACCENT = "#0284c7"         # Xanh Sky đậm (nút chính)
ACCENT_HOVER = "#0369a1"
CYAN = "#38bdf8"           # Xanh Sky sáng (badge, viền nổi, World Model)
GREEN = "#10b981"          # Xanh Emerald (Lưu ảnh, ON GROUND)
GREEN_HOVER = "#059669"
AMBER = "#f59e0b"          # Vàng (Dừng, AIRBORNE)
AMBER_HOVER = "#d97706"
RED = "#ef4444"            # Đỏ (Hủy, NO COURT)
RED_HOVER = "#dc2626"

FONT_UI = "Georgia"
FONT_MONO = "Menlo"
FONT_SIZE_OFFSET = 2  # Tăng đồng loạt +2 cỡ cho toàn bộ giao diện Georgia

def ui_font(size: int, weight: str = "normal"):
    return (FONT_UI, size + FONT_SIZE_OFFSET, weight)

BWF_WORLD_CORNERS = np.array(
    [
        [0.0, 0.0],
        [HALF_COURT_W_CM, 0.0],
        [HALF_COURT_W_CM, HALF_COURT_H_CM],
        [0.0, HALF_COURT_H_CM],
    ],
    dtype=np.float32,
)


def compute_letterbox_meta(orig_w: int, orig_h: int, target_w: int, target_h: int) -> Tuple[float, int, int, int, int]:
    """Trả về (scale, nw, nh, ox, oy) đồng nhất giữa resize và biến đổi ma trận H."""
    scale = min(target_w / float(orig_w), target_h / float(orig_h))
    nw = max(1, int(round(orig_w * scale)))
    nh = max(1, int(round(orig_h * scale)))
    ox = (target_w - nw) // 2
    oy = (target_h - nh) // 2
    return scale, nw, nh, ox, oy


def fit_bgr_letterbox(bgr: np.ndarray, target_w: int, target_h: int, bg_bgr=(24, 10, 4)) -> np.ndarray:
    """Co giãn ảnh giữ nguyên tỉ lệ khung hình vào đúng (target_w, target_h)."""
    h, w = bgr.shape[:2]
    if w == target_w and h == target_h:
        return bgr
    scale, nw, nh, ox, oy = compute_letterbox_meta(w, h, target_w, target_h)
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(bgr, (nw, nh), interpolation=interp)
    canvas = np.full((target_h, target_w, 3), bg_bgr, dtype=np.uint8)
    canvas[oy : oy + nh, ox : ox + nw] = resized
    return canvas


def imwrite_unicode(path: str | Path, img_bgr: np.ndarray) -> bool:
    """Lưu ảnh hỗ trợ đường dẫn tiếng Việt / Unicode trên cả macOS lẫn Windows."""
    p = Path(path)
    ext = p.suffix.lower() or ".png"
    ok, buf = cv2.imencode(ext, img_bgr)
    if not ok:
        return False
    p.write_bytes(buf.tobytes())
    return True


def is_valid_homography(H: Optional[np.ndarray]) -> bool:
    if H is None or H.shape != (3, 3):
        return False
    if not np.all(np.isfinite(H)):
        return False
    return abs(float(np.linalg.det(H))) > 1e-12


def draw_bwf_half_court(width: int = COURT_PX_W, height: int = COURT_PX_H) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """Vẽ sơ đồ nửa sân cầu lông 2D chuẩn BWF (610 x 670 cm), trả về (ảnh BGR, rect)."""
    canvas = np.full((height + 2 * COURT_PAD, width + 2 * COURT_PAD, 3), (38, 22, 10), dtype=np.uint8)
    ox, oy = COURT_PAD, COURT_PAD
    cw, ch = width, height

    # Nền thảm xanh BWF
    cv2.rectangle(canvas, (ox - 10, oy - 10), (ox + cw + 10, oy + ch + 10), (68, 114, 48), -1)
    cv2.rectangle(canvas, (ox, oy), (ox + cw, oy + ch), (80, 134, 58), -1)

    _draw_bwf_lines_on(canvas, (ox, oy, cw, ch))
    return canvas, (ox, oy, cw, ch)


def _draw_bwf_lines_on(img: np.ndarray, rect: Tuple[int, int, int, int]) -> None:
    ox, oy, cw, ch = rect

    def cm2px(x_cm: float, y_cm: float) -> Tuple[int, int]:
        return (
            ox + int(round((x_cm / HALF_COURT_W_CM) * cw)),
            oy + int(round((y_cm / HALF_COURT_H_CM) * ch)),
        )

    white = (242, 246, 248)
    cv2.rectangle(img, cm2px(0, 0), cm2px(HALF_COURT_W_CM, HALF_COURT_H_CM), white, 2, cv2.LINE_AA)
    cv2.line(img, (ox - 8, oy), (ox + cw + 8, oy), (120, 225, 255), 4, cv2.LINE_AA)
    cv2.line(img, cm2px(46.0, 0), cm2px(46.0, HALF_COURT_H_CM), white, 1, cv2.LINE_AA)
    cv2.line(img, cm2px(564.0, 0), cm2px(564.0, HALF_COURT_H_CM), white, 1, cv2.LINE_AA)
    cv2.line(img, cm2px(0, 198.0), cm2px(HALF_COURT_W_CM, 198.0), white, 2, cv2.LINE_AA)
    cv2.line(img, cm2px(0, 594.0), cm2px(HALF_COURT_W_CM, 594.0), white, 2, cv2.LINE_AA)
    cv2.line(img, cm2px(305.0, 198.0), cm2px(305.0, HALF_COURT_H_CM), white, 2, cv2.LINE_AA)


def draw_rounded_rect(
    canvas: tk.Canvas, x1: float, y1: float, x2: float, y2: float, radius: float = 14, **kwargs
) -> int:
    r = min(radius, max(0, (x2 - x1) / 2.0), max(0, (y2 - y1) / 2.0))
    pts = [
        x1 + r, y1, x2 - r, y1, x2, y1, x2, y1 + r,
        x2, y2 - r, x2, y2, x2 - r, y2, x1 + r, y2,
        x1, y2, x1, y2 - r, x1, y1 + r, x1, y1,
    ]
    return canvas.create_polygon(pts, smooth=True, **kwargs)


class RoundedFrame(tk.Canvas):
    """Panel bo tròn góc có bóng đổ mềm và viền sáng bóng kính."""

    def __init__(
        self,
        master: tk.Misc,
        bg_outer: str = BG_DARK,
        bg_fill: str = BG_PANEL,
        border_color: str = BORDER,
        border_width: int = 1,
        radius: int = 14,
        pad: int = 6,
        shadow: bool = True,
        gloss: bool = True,
        **kwargs,
    ) -> None:
        super().__init__(master, bg=bg_outer, highlightthickness=0, bd=0, **kwargs)
        self.bg_fill = bg_fill
        self.border_color = border_color
        self.border_width = border_width
        self.radius = radius
        self.pad = pad
        self.shadow = shadow
        self.gloss = gloss
        self.inner = tk.Frame(self, bg=bg_fill)
        self._win_id = self.create_window(pad, pad, anchor="nw", window=self.inner)
        self.bind("<Configure>", self._on_resize)

    def _on_resize(self, event) -> None:
        w, h = event.width, event.height
        if w <= 4 or h <= 4:
            return
        self.delete("rounded_bg")
        inset = max(1, self.border_width)
        sh = 3 if self.shadow else 0
        if self.shadow:
            draw_rounded_rect(
                self, inset + 1, inset + sh, w - inset, h - inset,
                radius=self.radius, fill=SHADOW, outline="", tags="rounded_bg",
            )
        draw_rounded_rect(
            self, inset, inset, w - inset - 1, h - inset - sh,
            radius=self.radius, fill=self.bg_fill, outline=self.border_color,
            width=self.border_width, tags="rounded_bg",
        )
        if self.gloss:
            gp = max(self.radius, 12)
            if w - 2 * gp > 8:
                self.create_line(
                    gp, inset + 1, w - gp - 1, inset + 1,
                    fill=BORDER_GLOW, width=1, tags="rounded_bg",
                )
        self.tag_lower("rounded_bg")
        iw = max(1, w - self.pad * 2)
        ih = max(1, h - self.pad * 2 - sh)
        self.coords(self._win_id, self.pad, self.pad)
        self.itemconfigure(self._win_id, width=iw, height=ih)

class AppButton(tk.Label):
    """Nút phẳng tùy biến màu nền hoàn toàn (fix lỗi tk.Button luôn bị trắng trên macOS)."""

    def __init__(
        self,
        master: tk.Misc,
        text: str = "",
        command=None,
        bg: str = BG_CARD,
        fg: str = TEXT_MAIN,
        activebackground: Optional[str] = None,
        activeforeground: Optional[str] = None,
        font=(FONT_UI, 11, "bold"),
        padx: int = 12,
        pady: int = 6,
        width: int = 0,
        cursor: str = "hand2",
        border_color: str = BORDER_GLOW,
        relief=tk.FLAT,
        **_kwargs,
    ) -> None:
        self._cmd = command
        self._bg_normal = bg
        self._fg_normal = fg
        self._bg_hover = activebackground or self._auto_hover(bg)
        self._fg_hover = activeforeground or fg

        super().__init__(
            master,
            text=text,
            bg=bg,
            fg=fg,
            font=font,
            padx=padx,
            pady=pady,
            width=width,
            cursor=cursor,
            relief=tk.FLAT,
            highlightthickness=1,
            highlightbackground=border_color if bg in (BG_CARD, BG_PANEL, BORDER) else bg,
        )
        self.bind("<Enter>", self._on_enter)
        self.bind("<Leave>", self._on_leave)
        self.bind("<Button-1>", self._on_click)

    @staticmethod
    def _auto_hover(hex_color: str) -> str:
        presets = {
            ACCENT: ACCENT_HOVER,
            GREEN: GREEN_HOVER,
            AMBER: AMBER_HOVER,
            RED: RED_HOVER,
            BG_CARD: BG_CARD_HOVER,
        }
        return presets.get(hex_color, BORDER_GLOW)

    def _on_enter(self, _e=None) -> None:
        super().config(bg=self._bg_hover, fg=self._fg_hover)

    def _on_leave(self, _e=None) -> None:
        super().config(bg=self._bg_normal, fg=self._fg_normal)

    def _on_click(self, _e=None) -> None:
        if callable(self._cmd):
            self._cmd()

    def config(self, cnf=None, **kw):
        if "bg" in kw:
            self._bg_normal = kw["bg"]
            self._bg_hover = kw.get("activebackground", self._auto_hover(kw["bg"]))
            kw.setdefault("highlightbackground", BORDER_GLOW if kw["bg"] in (BG_CARD, BG_PANEL, BORDER) else kw["bg"])
        if "fg" in kw:
            self._fg_normal = kw["fg"]
        if "command" in kw:
            self._cmd = kw.pop("command")
        kw.pop("activebackground", None)
        kw.pop("activeforeground", None)
        kw.pop("relief", None)
        return super().config(cnf, **kw)

    configure = config

def bgr_to_photo(bgr: np.ndarray, max_w: int, max_h: int) -> ImageTk.PhotoImage:
    h, w = bgr.shape[:2]
    max_w = max(16, max_w)
    max_h = max(16, max_h)
    scale = min(max_w / float(w), max_h / float(h))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    rgb = cv2.cvtColor(cv2.resize(bgr, (nw, nh), interpolation=interp), cv2.COLOR_BGR2RGB)
    return ImageTk.PhotoImage(Image.fromarray(rgb))


def format_mmss(seconds: float) -> str:
    sec = max(0, int(seconds))
    return f"{sec // 60:02d}:{sec % 60:02d}"


def build_wireframe_px(H_inv: np.ndarray) -> List[Tuple[Tuple[int, int], Tuple[int, int]]]:
    bwf_lines_cm = [
        ((-100.0, 0.0), (HALF_COURT_W_CM + 100.0, 0.0)),
        ((0.0, 0.0), (0.0, HALF_COURT_H_CM)),
        ((HALF_COURT_W_CM, 0.0), (HALF_COURT_W_CM, HALF_COURT_H_CM)),
        ((0.0, HALF_COURT_H_CM), (HALF_COURT_W_CM, HALF_COURT_H_CM)),
        ((46.0, 0.0), (46.0, HALF_COURT_H_CM)),
        ((564.0, 0.0), (564.0, HALF_COURT_H_CM)),
        ((0.0, 198.0), (HALF_COURT_W_CM, 198.0)),
        ((0.0, 594.0), (HALF_COURT_W_CM, 594.0)),
        ((305.0, 198.0), (305.0, HALF_COURT_H_CM)),
    ]
    out = []
    for p1, p2 in bwf_lines_cm:
        pts = cv2.perspectiveTransform(np.array([[p1, p2]], dtype=np.float64), H_inv)[0]
        if not np.all(np.isfinite(pts)):
            continue
        if np.max(np.abs(pts)) > 20000.0:
            continue
        out.append((tuple(np.round(pts[0]).astype(int)), tuple(np.round(pts[1]).astype(int))))
    return out


def make_heatmap_state() -> Dict[str, Any]:
    return {
        "density": np.zeros((GRID_H, GRID_W), dtype=np.float32),
        "vel_sum": np.zeros((GRID_H, GRID_W), dtype=np.float32),
        "vel_cnt": np.zeros((GRID_H, GRID_W), dtype=np.float32),
        "last_court_xy": None,
        "last_court_time": None,
        "trail_2d": [],
        "total_dist_m": 0.0,
        "last_speed_ms": 0.0,
        "last_status": "NO TARGET",
        "last_xy_m": (0.0, 0.0),
    }


def reset_tracker_full(tracker: Optional[SingleHalfCourtTracker]) -> None:
    """Reset triệt để tracker kể cả last_timestamp và cờ Airborne của PlayerKinematicsTracker."""
    if tracker is None:
        return
    tracker.reset_state()
    kin = getattr(tracker, "kinematics", None)
    if kin is not None:
        kin.last_timestamp = None
        kin.occluded_since = None
        kin.is_jumping = False
        kin.takeoff_point = None
        kin.takeoff_time = None
        kin.takeoff_foot_y_img = None
        kin.takeoff_bbox_h = None
        kin.prev_air_foot_y_img = None
        kin._air_flat_frames = 0
        if hasattr(kin, "history"):
            kin.history.clear()
        if hasattr(kin, "kf"):
            kin.kf.x = None


def load_hybrid_pipeline() -> Tuple[Optional[HybridMobileNetFeetAdapter], str]:
    """Nạp MobileNet-SSD + Focal kết hợp TinyUNet v2 bắt 2 cổ chân."""
    if not WEIGHTS_SSD.exists():
        return None, f"Không tìm thấy {WEIGHTS_SSD.name}"

    try:
        ssd = MobileNetSSDAdapter(weights_path=str(WEIGHTS_SSD), score_thresh=0.40, device="cpu")
        feet_est = None
        note = "MobileNet-SSD + Focal"
        if WEIGHTS_FEET.exists():
            ckpt = torch.load(str(WEIGHTS_FEET), map_location="cpu")
            base_ch = ckpt.get("base_ch", 16) if isinstance(ckpt, dict) else 16
            f_cfg = TrackingConfig(feet_base_ch=base_ch)
            feet_est = FeetEstimator(weights_path=str(WEIGHTS_FEET), device="cpu", config=f_cfg)
            note = "MobileNet-SSD + Focal • TinyUNet v2 (2 chân)"
        if WEIGHTS_WM.exists():
            note += " • MLP World Model"
        return HybridMobileNetFeetAdapter(ssd, feet_est), note
    except Exception as exc:
        return None, f"Lỗi nạp model: {exc}"


class CourtCornerDialog(tk.Toplevel):
    """Hộp thoại click tay 4 góc sân (TL -> TR -> BR -> BL), hỗ trợ chuột phải hoàn tác."""

    CORNER_NAMES = ["1. Chân lưới trái (TL)", "2. Chân lưới phải (TR)", "3. Cuối sân phải (BR)", "4. Cuối sân trái (BL)"]

    def __init__(self, master: tk.Misc, frame_bgr: np.ndarray, initial_pts: Optional[np.ndarray] = None):
        super().__init__(master)
        self.title("Click 4 góc nửa sân gần (BWF 610 × 670 cm)")
        self.configure(bg=BG_DARK)
        self.grab_set()
        self.resizable(False, False)

        self.frame_bgr = frame_bgr.copy()
        self.orig_h, self.orig_w = frame_bgr.shape[:2]
        disp_scale = min(920.0 / self.orig_w, 540.0 / self.orig_h, 1.0)
        self.disp_w = max(1, int(round(self.orig_w * disp_scale)))
        self.disp_h = max(1, int(round(self.orig_h * disp_scale)))
        self.scale_x = self.disp_w / float(self.orig_w)
        self.scale_y = self.disp_h / float(self.orig_h)

        self.points: List[Tuple[float, float]] = []
        self.result_pts: Optional[np.ndarray] = None
        if initial_pts is not None and len(initial_pts) == 4 and np.all(np.isfinite(initial_pts)):
            self.points = [
                (
                    float(np.clip(x, 0.0, self.orig_w - 1)),
                    float(np.clip(y, 0.0, self.orig_h - 1)),
                )
                for x, y in initial_pts
            ]

        self.lbl_hint = tk.Label(
            self, text=self._hint_text(), bg=BG_DARK, fg=TEXT_MAIN, font=(FONT_UI, 13, "bold"), pady=10
        )
        self.lbl_hint.pack()

        self.canvas = tk.Canvas(
            self, width=self.disp_w, height=self.disp_h, bg="#030814", highlightthickness=1, highlightbackground=BORDER
        )
        self.canvas.pack(padx=16, pady=(0, 12))
        self.canvas.bind("<Button-1>", self._on_click)
        self.canvas.bind("<Button-2>", lambda _e: self._undo())
        self.canvas.bind("<Button-3>", lambda _e: self._undo())

        row = tk.Frame(self, bg=BG_DARK)
        row.pack(pady=(0, 14))
        self._btn(row, "Hoàn tác", self._undo, BG_CARD).pack(side=tk.LEFT, padx=6)
        self._btn(row, "Xóa hết", self._clear, BG_CARD).pack(side=tk.LEFT, padx=6)
        self._btn(row, "Xác nhận 4 góc", self._confirm, GREEN).pack(side=tk.LEFT, padx=10)
        self._btn(row, "Hủy", self.destroy, BORDER).pack(side=tk.LEFT, padx=6)

        self._photo: Optional[ImageTk.PhotoImage] = None
        self._render()

    def _btn(self, parent, text, cmd, color):
        return AppButton(
            parent, text=text, command=cmd, bg=color, fg=TEXT_MAIN,
            activebackground=ACCENT_HOVER, activeforeground=TEXT_MAIN,
            relief=tk.FLAT, padx=14, pady=6, font=(FONT_UI, 12, "bold"), cursor="hand2",
        )

    def _hint_text(self) -> str:
        n = len(self.points)
        if n < 4:
            return f"Click chọn: {self.CORNER_NAMES[n]} ({n}/4) • Chuột phải để hoàn tác"
        return "Đã đủ 4 góc — nhấn 'Xác nhận 4 góc' để tính Homography!"

    def _on_click(self, event) -> None:
        if len(self.points) >= 4:
            return
        ox = float(np.clip(event.x / self.scale_x, 0.0, self.orig_w - 1))
        oy = float(np.clip(event.y / self.scale_y, 0.0, self.orig_h - 1))
        self.points.append((ox, oy))
        self._render()

    def _undo(self) -> None:
        if self.points:
            self.points.pop()
            self._render()

    def _clear(self) -> None:
        self.points.clear()
        self._render()

    def _confirm(self) -> None:
        if len(self.points) != 4:
            messagebox.showwarning("Thiếu điểm", "Vui lòng chọn đủ 4 góc sân (TL → TR → BR → BL).", parent=self)
            return
        pts_f = np.array(self.points, dtype=np.float32)
        pts_i = np.round(pts_f).astype(np.int32)
        area = cv2.contourArea(pts_f)
        if area < 500.0 or not cv2.isContourConvex(pts_i):
            messagebox.showwarning(
                "Tứ giác không hợp lệ",
                "4 góc phải tạo thành tứ giác lồi theo thứ tự TL → TR → BR → BL (không tự cắt chéo).",
                parent=self,
            )
            return
        self.result_pts = pts_f
        self.destroy()

    def _render(self) -> None:
        vis = self.frame_bgr.copy()
        if len(self.points) >= 2:
            pts_np = np.array([[int(round(x)), int(round(y))] for x, y in self.points], dtype=np.int32)
            cv2.polylines(vis, [pts_np], isClosed=(len(self.points) == 4), color=(248, 189, 56), thickness=3, lineType=cv2.LINE_AA)
        for idx, (x, y) in enumerate(self.points):
            ix, iy = int(round(x)), int(round(y))
            cv2.circle(vis, (ix, iy), 9, (129, 185, 16), -1)
            cv2.circle(vis, (ix, iy), 11, (255, 255, 255), 2)
            cv2.putText(vis, str(idx + 1), (ix + 12, iy - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        self.lbl_hint.config(text=self._hint_text())
        rgb = cv2.cvtColor(cv2.resize(vis, (self.disp_w, self.disp_h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        self._photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=self._photo)


class BadmintonHeatmapApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Badminton Activity Heatmap — HCM-UTE")
        self.geometry("1280x760")
        self.minsize(1024, 640)
        self.configure(bg=BG_DARK)

        self.hybrid_adapter, self.model_note = load_hybrid_pipeline()

        # Trạng thái video
        self.video_path: Optional[str] = None
        self.cap: Optional[cv2.VideoCapture] = None
        self.total_frames: int = 0
        self.video_fps: float = 30.0
        self.frame_idx: int = 0
        self.first_frame: Optional[np.ndarray] = None
        self.current_frame: Optional[np.ndarray] = None
        self.is_playing: bool = False
        self.after_job: Optional[str] = None
        self._calib_job: Optional[str] = None
        self._scrubbing: bool = False
        self._export_cancel: bool = False

        # Hiệu chỉnh sân & Tracker
        self.H: Optional[np.ndarray] = None
        self.H_inv: Optional[np.ndarray] = None
        self.wireframe_px: List[Tuple[Tuple[int, int], Tuple[int, int]]] = []
        self.scene_verifier: Optional[CourtSceneVerifier] = None
        self.tracker: Optional[SingleHalfCourtTracker] = None

        # Bộ đệm Heatmap BWF (Mật độ | Vận tốc m/s)
        self.base_court, self.court_rect = draw_bwf_half_court()
        self.heatmap_mode = tk.StringVar(value="density")
        self.hm = make_heatmap_state()
        self.last_rec: Optional[Dict[str, Any]] = None
        self.last_feet_pair: Any = None
        self.last_is_court: bool = True
        self.last_fps_ema: float = 0.0
        self.last_heatmap_vis: np.ndarray = self.base_court.copy()
        self._live_smooth_bbox: Optional[np.ndarray] = None
        self._live_bbox_miss: int = 0
        self._live_trail_img: List[Tuple[int, int, str]] = []

        self._video_photo: Optional[ImageTk.PhotoImage] = None
        self._heatmap_photo: Optional[ImageTk.PhotoImage] = None

        self.screen_upload = self._build_upload_screen()
        self.screen_main = self._build_main_screen()
        self.screen_upload.pack(fill=tk.BOTH, expand=True)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # ------------------------------------------------------------------
    # MÀN HÌNH 1: Ô LỚN CHỌN VIDEO
    # ------------------------------------------------------------------
    def _build_upload_screen(self) -> tk.Frame:
        root = tk.Frame(self, bg=BG_DARK)
        container = tk.Frame(root, bg=BG_DARK)
        container.place(relx=0.5, rely=0.5, anchor=tk.CENTER)

        tk.Label(
            container, text="BADMINTON HEATMAP ANALYTICS",
            bg=BG_DARK, fg=TEXT_MAIN, font=(FONT_UI, 26, "bold"),
        ).pack(pady=(0, 6))
        tk.Label(
            container, text="Phân tích vùng hoạt động vận động viên cầu lông • Chuẩn 720p • HCM-UTE",
            bg=BG_DARK, fg=TEXT_MUTED, font=(FONT_UI, 13),
        ).pack(pady=(0, 28))

        drop_outer = RoundedFrame(
            container, bg_outer=BG_DARK, bg_fill=BG_PANEL,
            border_color=ACCENT, border_width=2, radius=20, pad=12,
            width=580, height=290, shadow=True, gloss=True, cursor="hand2",
        )
        drop_outer.pack()
        drop_card = drop_outer.inner
        inner = tk.Frame(drop_card, bg=BG_PANEL, cursor="hand2")
        inner.place(relx=0.5, rely=0.5, anchor=tk.CENTER)

        icon_lbl = tk.Label(inner, text="＋", bg=BG_PANEL, fg=ACCENT, font=(FONT_UI, 56, "bold"), cursor="hand2")
        icon_lbl.pack()
        title_lbl = tk.Label(inner, text="Bấm vào đây để thêm video", bg=BG_PANEL, fg=TEXT_MAIN, font=(FONT_UI, 18, "bold"), cursor="hand2")
        title_lbl.pack(pady=(6, 6))
        sub_lbl = tk.Label(
            inner, text="Hỗ trợ .MP4, .AVI, .MOV • Tự động chuẩn hóa Input/Output 720p (1280×720)",
            bg=BG_PANEL, fg=TEXT_MUTED, font=(FONT_UI, 12), cursor="hand2",
        )
        sub_lbl.pack(pady=(0, 14))

        AppButton(
            inner, text="Chọn file từ máy", command=self._choose_video,
            bg=ACCENT, fg=TEXT_MAIN, activebackground=ACCENT_HOVER, activeforeground=TEXT_MAIN,
            relief=tk.FLAT, padx=22, pady=9, font=(FONT_UI, 12, "bold"), cursor="hand2",
        ).pack()

        for w in (drop_outer, drop_card, inner, icon_lbl, title_lbl, sub_lbl):
            w.bind("<Button-1>", lambda _e: self._choose_video())

        tk.Label(
            container,
            text=f"Pipeline: {self.model_note}",
            bg=BG_DARK,
            fg=GREEN if self.hybrid_adapter is not None else RED,
            font=(FONT_UI, 11, "bold"),
        ).pack(pady=(22, 0))

        return root

    # ------------------------------------------------------------------
    # MÀN HÌNH 2: TRÁI (NHỎ) | GIỮA (VIDEO) | PHẢI (HEATMAP) | ĐÁY (ĐIỀU KHIỂN)
    # ------------------------------------------------------------------
    def _build_main_screen(self) -> tk.Frame:
        root = tk.Frame(self, bg=BG_DARK)
        tk.Frame(root, bg=ACCENT, height=2).pack(fill=tk.X)

        topbar = tk.Frame(root, bg=BG_CHROME, height=54, highlightbackground=BORDER, highlightthickness=1)
        topbar.pack(fill=tk.X)
        topbar.pack_propagate(False)

        AppButton(
            topbar, text="← Đổi video", command=self._back_to_upload,
            bg=BG_CARD, fg=TEXT_MAIN, activebackground=BORDER, activeforeground=TEXT_MAIN,
            relief=tk.FLAT, padx=12, pady=5, font=(FONT_UI, 11, "bold"), cursor="hand2",
        ).pack(side=tk.LEFT, padx=12, pady=10)

        self.lbl_video_name = tk.Label(
            topbar, text="BADMINTON HEATMAP ANALYTICS", bg=BG_CHROME, fg=TEXT_MAIN, font=(FONT_UI, 13, "bold"),
        )
        self.lbl_video_name.pack(side=tk.LEFT, padx=10)

        AppButton(
            topbar, text="Xuất Video 720p", command=self._export_video_720p,
            bg=ACCENT, fg=TEXT_MAIN, activebackground=ACCENT_HOVER, activeforeground=TEXT_MAIN,
            relief=tk.FLAT, padx=14, pady=5, font=(FONT_UI, 11, "bold"), cursor="hand2",
        ).pack(side=tk.RIGHT, padx=(6, 12), pady=10)

        AppButton(
            topbar, text="Lưu ảnh Heatmap", command=self._save_heatmap_image,
            bg=GREEN, fg=TEXT_MAIN, activebackground="#059669", activeforeground=TEXT_MAIN,
            relief=tk.FLAT, padx=14, pady=5, font=(FONT_UI, 11, "bold"), cursor="hand2",
        ).pack(side=tk.RIGHT, padx=4, pady=10)

        content = tk.Frame(root, bg=BG_DARK)
        content.pack(fill=tk.BOTH, expand=True, padx=12, pady=12)
        content.grid_rowconfigure(0, weight=1)
        content.grid_columnconfigure(0, weight=0, minsize=204)
        content.grid_columnconfigure(1, weight=58)
        content.grid_columnconfigure(2, weight=42)

        # --- CỘT TRÁI NHỎ: TRẠNG THÁI ---
        left_outer = RoundedFrame(content, bg_outer=BG_DARK, bg_fill=BG_PANEL, border_color=BORDER, radius=14, pad=4, width=204)
        left_outer.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        left_panel = left_outer.inner

        tk.Label(left_panel, text="TRẠNG THÁI", bg=BG_PANEL, fg=TEXT_MUTED, font=(FONT_UI, 10, "bold")).pack(anchor="w", padx=12, pady=(10, 4))

        self.val_fps = self._stat_card(left_panel, "FPS xử lý", "0.0")
        self.val_speed = self._stat_card(left_panel, "Vận tốc", "0.0 m/s")
        self.val_phase = self._stat_card(left_panel, "Pha chuyển động", "● NO TARGET", value_color=TEXT_MUTED)
        self.val_xy = self._stat_card(left_panel, "Tọa độ sân (X, Y)", "0.00m, 0.00m")
        self.val_dist = self._stat_card(left_panel, "Quãng đường", "0.0 m")

        btn_zone = tk.Frame(left_panel, bg=BG_PANEL)
        btn_zone.pack(side=tk.BOTTOM, fill=tk.X, padx=10, pady=10)

        AppButton(
            btn_zone, text="Auto 4 góc sân", command=self._run_auto_calibration,
            bg=ACCENT, fg=TEXT_MAIN, activebackground=ACCENT_HOVER, activeforeground=TEXT_MAIN,
            relief=tk.FLAT, pady=7, font=(FONT_UI, 11, "bold"), cursor="hand2",
        ).pack(fill=tk.X, pady=(0, 6))

        AppButton(
            btn_zone, text="Click tay 4 góc", command=self._open_calibration_dialog,
            bg=BG_CARD, fg=TEXT_MAIN, activebackground=BORDER, activeforeground=TEXT_MAIN,
            relief=tk.FLAT, pady=7, font=(FONT_UI, 11, "bold"), cursor="hand2",
        ).pack(fill=tk.X, pady=(0, 6))

        AppButton(
            btn_zone, text="Xóa Heatmap", command=self._on_clear_heatmap,
            bg=BG_CARD, fg=TEXT_MUTED, activebackground=BORDER, activeforeground=TEXT_MAIN,
            relief=tk.FLAT, pady=6, font=(FONT_UI, 10, "bold"), cursor="hand2",
        ).pack(fill=tk.X)

        # --- CỘT GIỮA: VIDEO DETECT NGƯỜI ---
        mid_outer = RoundedFrame(content, bg_outer=BG_DARK, bg_fill=BG_PANEL, border_color=BORDER, radius=14, pad=6)
        mid_outer.grid(row=0, column=1, sticky="nsew", padx=(0, 10))
        mid_panel = mid_outer.inner

        hdr_mid = tk.Frame(mid_panel, bg=BG_PANEL)
        hdr_mid.pack(fill=tk.X, padx=12, pady=(8, 4))
        tk.Label(hdr_mid, text="VIDEO DETECT NGƯỜI (720p)", bg=BG_PANEL, fg=TEXT_MUTED, font=(FONT_UI, 10, "bold")).pack(side=tk.LEFT)
        self.lbl_calib_badge = tk.Label(hdr_mid, text="MẶC ĐỊNH", bg=BG_CARD, fg=CYAN, font=(FONT_UI, 9, "bold"), padx=8, pady=2)
        self.lbl_calib_badge.pack(side=tk.RIGHT)

        self.video_label = tk.Label(mid_panel, bg="#030814")
        self.video_label.pack(fill=tk.BOTH, expand=True, padx=8, pady=(0, 8))

        # --- CỘT PHẢI: HEATMAP SÂN 2D ---
        right_outer = RoundedFrame(content, bg_outer=BG_DARK, bg_fill=BG_PANEL, border_color=BORDER, radius=14, pad=6)
        right_outer.grid(row=0, column=2, sticky="nsew")
        right_panel = right_outer.inner

        hdr_right = tk.Frame(right_panel, bg=BG_PANEL)
        hdr_right.pack(fill=tk.X, padx=12, pady=(8, 4))
        tk.Label(hdr_right, text="HEATMAP SÂN 2D (BWF)", bg=BG_PANEL, fg=TEXT_MUTED, font=(FONT_UI, 10, "bold")).pack(side=tk.LEFT)
        self.lbl_mode_badge = tk.Label(hdr_right, text="MẬT ĐỘ", bg=ACCENT, fg=TEXT_MAIN, font=(FONT_UI, 9, "bold"), padx=8, pady=2)
        self.lbl_mode_badge.pack(side=tk.RIGHT)

        self.heatmap_label = tk.Label(right_panel, bg="#030814")
        self.heatmap_label.pack(fill=tk.BOTH, expand=True, padx=8, pady=(0, 8))

        # --- THANH ĐÁY ---
        bottom = tk.Frame(root, bg=BG_CHROME, height=64, highlightbackground=BORDER, highlightthickness=1)
        bottom.pack(fill=tk.X, side=tk.BOTTOM)
        bottom.pack_propagate(False)

        self.btn_play = AppButton(
            bottom, text="▶ Chạy", command=self._toggle_play,
            bg=ACCENT, fg=TEXT_MAIN, activebackground=ACCENT_HOVER, activeforeground=TEXT_MAIN,
            relief=tk.FLAT, width=9, pady=7, font=(FONT_UI, 11, "bold"), cursor="hand2",
        )
        self.btn_play.pack(side=tk.LEFT, padx=(14, 10), pady=13)

        mode_box = tk.Frame(bottom, bg=BG_CARD, padx=3, pady=3)
        mode_box.pack(side=tk.LEFT, padx=(0, 14), pady=12)

        self.btn_mode_density = AppButton(
            mode_box, text="Mật độ", command=lambda: self._set_mode("density"),
            relief=tk.FLAT, padx=12, pady=5, font=(FONT_UI, 11, "bold"), cursor="hand2",
        )
        self.btn_mode_density.pack(side=tk.LEFT)

        self.btn_mode_velocity = AppButton(
            mode_box, text="Vận tốc", command=lambda: self._set_mode("velocity"),
            relief=tk.FLAT, padx=12, pady=5, font=(FONT_UI, 11, "bold"), cursor="hand2",
        )
        self.btn_mode_velocity.pack(side=tk.LEFT, padx=(2, 0))
        self._refresh_mode_buttons()

        self.lbl_time = tk.Label(bottom, text="00:00 / 00:00", bg=BG_CHROME, fg=TEXT_MUTED, font=(FONT_MONO, 11), width=14)
        self.lbl_time.pack(side=tk.RIGHT, padx=(6, 14))

        self.time_slider = tk.Scale(
            bottom, from_=0, to=100, orient=tk.HORIZONTAL, showvalue=False,
            bg=BG_CHROME, fg=TEXT_MAIN, troughcolor=BG_CARD, activebackground=ACCENT,
            highlightthickness=0, bd=0, sliderlength=18, command=self._on_slider_move,
        )
        self.time_slider.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 8))
        self.time_slider.bind("<ButtonPress-1>", lambda _e: setattr(self, "_scrubbing", True))
        self.time_slider.bind("<ButtonRelease-1>", self._on_slider_release)

        return root

    def _stat_card(self, parent: tk.Frame, label: str, initial: str, value_color: str = TEXT_MAIN) -> tk.Label:
        outer = RoundedFrame(
            parent, bg_outer=BG_PANEL, bg_fill=BG_CARD, border_color=BORDER_GLOW,
            radius=10, pad=8, height=74, shadow=True, gloss=True,
        )
        outer.pack(fill=tk.X, padx=10, pady=4)
        card = outer.inner
        tk.Label(card, text=label, bg=BG_CARD, fg=TEXT_MUTED, font=(FONT_UI, 10)).pack(anchor="w")
        val = tk.Label(card, text=initial, bg=BG_CARD, fg=value_color, font=(FONT_UI, 12, "bold"))
        val.pack(anchor="w", pady=(3, 0))
        return val

    # ------------------------------------------------------------------
    # TẠO TRACKER & QUẢN LÝ HỦY CALLBACK
    # ------------------------------------------------------------------
    def _create_tracker(self, H: np.ndarray, enable_airborne_gate: bool = True) -> Optional[SingleHalfCourtTracker]:
        if self.hybrid_adapter is None:
            return None
        wm = None
        if VisualKinematicWorldModel is not None and PhysicsBWFWorldModel is not None:
            base_xy = (HALF_COURT_W_CM * 0.5, HALF_COURT_H_CM * 0.5)
            kin_model = PhysicsBWFWorldModel(base_xy=base_xy)
            if WEIGHTS_WM.exists() and TinyMLPWorldModel is not None:
                try:
                    kin_model = TinyMLPWorldModel(weights_path=str(WEIGHTS_WM), device="cpu")
                except Exception as exc:
                    print(f"[WorldModel] Fallback PhysicsBWFWorldModel ({exc})")
            wm = VisualKinematicWorldModel(kinematic_model=kin_model)
        return SingleHalfCourtTracker(
            detector=self.hybrid_adapter,
            H_img_to_2d_cm=H,
            world_model=wm,
            roi_y_top_cm=-15.0,
            enable_airborne_gate=enable_airborne_gate,
        )

    def _cancel_calib_job(self) -> None:
        if self._calib_job is not None:
            try:
                self.after_cancel(self._calib_job)
            except Exception:
                pass
            self._calib_job = None

    # ------------------------------------------------------------------
    # MỞ VIDEO, AUTO 4 GÓC & CLICK TAY 4 GÓC (CHUẨN HÓA VỀ 720p)
    # ------------------------------------------------------------------
    def _choose_video(self) -> None:
        path = filedialog.askopenfilename(
            title="Chọn video cầu lông",
            filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv"), ("All files", "*.*")],
        )
        if path:
            self._load_video(path)

    def _read_720p_frame(self, cap: cv2.VideoCapture) -> Tuple[bool, Optional[np.ndarray]]:
        ok, frame = cap.read()
        if not ok or frame is None:
            return False, None
        return True, fit_bgr_letterbox(frame, OUT_720P_W, OUT_720P_H)

    def _read_720p_frame_at(self, video_path: str, frame_index: int) -> Optional[np.ndarray]:
        tmp = cv2.VideoCapture(video_path)
        if not tmp.isOpened():
            return None
        try:
            tmp.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(frame_index)))
            ok, fr = tmp.read()
            if not ok or fr is None:
                return None
            return fit_bgr_letterbox(fr, OUT_720P_W, OUT_720P_H)
        finally:
            tmp.release()

    def _load_video(self, path: str) -> None:
        self._cancel_calib_job()
        self._stop_playback()
        if self.cap is not None:
            self.cap.release()
            self.cap = None

        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            messagebox.showerror("Lỗi", f"Không thể mở video:\n{path}")
            return

        ok, frame0 = self._read_720p_frame(cap)
        if not ok or frame0 is None:
            cap.release()
            messagebox.showerror("Lỗi", "Video không có khung hình hợp lệ.")
            return

        self.cap = cap
        self.video_path = path
        self.total_frames = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        self.video_fps = fps if fps > 1.0 else 30.0
        self.first_frame = frame0.copy()
        self.current_frame = frame0.copy()
        self.frame_idx = 0
        self.last_fps_ema = 0.0

        self.lbl_video_name.config(text=f"{Path(path).name} (720p)")
        self.time_slider.config(from_=0, to=max(1, self.total_frames - 1))
        self.time_slider.set(0)
        self._update_time_label()

        self.screen_upload.pack_forget()
        self.screen_main.pack(fill=tk.BOTH, expand=True)
        self.update_idletasks()

        if self.hybrid_adapter is None:
            messagebox.showwarning("Thiếu mô hình", f"Chưa nạp được detector:\n{self.model_note}")

        self._apply_homography(_default_near_half_H(OUT_720P_W, OUT_720P_H), "MẶC ĐỊNH", frame0)
        self._refresh_current_views()
        self._calib_job = self.after(150, self._run_auto_calibration)

    def _apply_homography(self, H: np.ndarray, badge_text: str, ref_frame: Optional[np.ndarray]) -> None:
        H_arr = np.asarray(H, dtype=np.float64)
        if not is_valid_homography(H_arr):
            messagebox.showerror("Lỗi Homography", "Ma trận Homography suy biến hoặc không hợp lệ.")
            return
        if abs(H_arr[2, 2]) > 1e-10:
            H_arr = H_arr / H_arr[2, 2]
        self.H = H_arr
        self.H_inv = np.linalg.inv(self.H)
        self.wireframe_px = build_wireframe_px(self.H_inv)
        self.lbl_calib_badge.config(text=badge_text)
        if ref_frame is not None:
            try:
                self.scene_verifier = CourtSceneVerifier(
                    ref_frame, self.H, court_w=HALF_COURT_W_CM, court_h=HALF_COURT_H_CM
                )
            except Exception as exc:
                print(f"[SceneVerifier] Disabled ({exc})")
                self.scene_verifier = None
        self.tracker = self._create_tracker(self.H)
        self._reset_heatmap_buffers()

    def _run_auto_calibration(self) -> None:
        self._calib_job = None
        if self.video_path is None or self.first_frame is None or self.cap is None:
            return
        was_playing = self.is_playing
        self._stop_playback()
        self.lbl_calib_badge.config(text="ĐANG AUTO...")
        self.update_idletasks()

        try:
            H_auto, sc, f_best = auto_calibrate_video_homography(
                self.video_path, n_samples=28, min_score=0.35
            )
            if H_auto is not None and is_valid_homography(H_auto):
                orig_w = int(round(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
                orig_h = int(round(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
                if orig_w > 0 and orig_h > 0 and (orig_w != OUT_720P_W or orig_h != OUT_720P_H):
                    _, nw, nh, ox, oy = compute_letterbox_meta(orig_w, orig_h, OUT_720P_W, OUT_720P_H)
                    sx = nw / float(orig_w)
                    sy = nh / float(orig_h)
                    M_inv = np.array(
                        [[1.0 / sx, 0.0, -ox / sx], [0.0, 1.0 / sy, -oy / sy], [0.0, 0.0, 1.0]],
                        dtype=np.float64,
                    )
                    H_auto = H_auto @ M_inv
                ref_frame = self._read_720p_frame_at(self.video_path, f_best) if f_best >= 0 else None
                self._apply_homography(
                    H_auto,
                    f"AUTO ({sc:.2f})",
                    ref_frame if ref_frame is not None else self.first_frame,
                )
            else:
                self._apply_homography(_default_near_half_H(OUT_720P_W, OUT_720P_H), "MẶC ĐỊNH", self.first_frame)
        except Exception as exc:
            print(f"[AutoCalib] Thất bại: {exc}")
            self._apply_homography(_default_near_half_H(OUT_720P_W, OUT_720P_H), "MẶC ĐỊNH", self.first_frame)

        self._refresh_current_views()
        if was_playing:
            self._start_playback()

    def _open_calibration_dialog(self) -> None:
        base_frame = self.current_frame if self.current_frame is not None else self.first_frame
        if base_frame is None or self.H_inv is None:
            return
        was_playing = self.is_playing
        self._stop_playback()

        init_img = cv2.perspectiveTransform(
            BWF_WORLD_CORNERS.reshape(-1, 1, 2).astype(np.float64), self.H_inv
        ).reshape(-1, 2)
        dlg = CourtCornerDialog(self, base_frame, initial_pts=init_img)
        self.wait_window(dlg)
        if dlg.result_pts is not None:
            H_manual, _ = cv2.findHomography(dlg.result_pts, BWF_WORLD_CORNERS)
            if is_valid_homography(H_manual):
                self._apply_homography(H_manual, "CLICK TAY", base_frame)
            else:
                messagebox.showerror("Lỗi", "Không thể tính Homography từ 4 điểm đã chọn.")
        self._refresh_current_views()
        if was_playing:
            self._start_playback()

    def _back_to_upload(self) -> None:
        self._cancel_calib_job()
        self._stop_playback()
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.screen_main.pack_forget()
        self.screen_upload.pack(fill=tk.BOTH, expand=True)

    # ------------------------------------------------------------------
    # XỬ LÝ FRAME (PIPELINE DÙNG CHUNG CHO LIVE & EXPORT ĐỘC LẬP)
    # ------------------------------------------------------------------
    def _reset_heatmap_buffers(self) -> None:
        self.hm = make_heatmap_state()
        self.last_rec = None
        self.last_feet_pair = None
        self.last_is_court = True
        self.last_heatmap_vis = self.base_court.copy()
        self._live_smooth_bbox = None
        self._live_bbox_miss = 0
        self._live_trail_img.clear()
        self._update_stat_labels()

    def _on_clear_heatmap(self) -> None:
        self._reset_heatmap_buffers()
        reset_tracker_full(self.tracker)
        self._refresh_current_views()

    def _update_heatmap_buf(self, hm: Dict[str, Any], court_xy_cm: Tuple[float, float], ts_sec: float) -> None:
        x_cm, y_cm = court_xy_cm
        if not (-40.0 <= x_cm <= HALF_COURT_W_CM + 40.0 and -40.0 <= y_cm <= HALF_COURT_H_CM + 40.0):
            return
        gx = int(np.clip(round((x_cm / HALF_COURT_W_CM) * (GRID_W - 1)), 0, GRID_W - 1))
        gy = int(np.clip(round((y_cm / HALF_COURT_H_CM) * (GRID_H - 1)), 0, GRID_H - 1))

        prev_xy = hm["last_court_xy"]
        prev_t = hm["last_court_time"]
        dt_w = 1.0 / max(1.0, self.video_fps)
        speed_ms = 0.0
        has_valid_dt = False
        if prev_xy is not None and prev_t is not None:
            dt = ts_sec - prev_t
            if 0.0 < dt < 0.5:
                dist_m = math.hypot(x_cm - prev_xy[0], y_cm - prev_xy[1]) / 100.0
                if dist_m < 2.0:  # Tránh nhiễu teleport cục bộ
                    speed_ms = float(np.clip(dist_m / dt, 0.0, 9.0))
                    hm["total_dist_m"] += dist_m
                    dt_w = dt
                    has_valid_dt = True

        hm["density"][gy, gx] += float(dt_w)
        if has_valid_dt:
            hm["vel_sum"][gy, gx] += float(speed_ms * dt_w)
            hm["vel_cnt"][gy, gx] += float(dt_w)
            hm["last_speed_ms"] = speed_ms
        else:
            hm["last_speed_ms"] = 0.0

        hm["last_xy_m"] = (x_cm / 100.0, y_cm / 100.0)
        hm["last_court_xy"] = (x_cm, y_cm)
        hm["last_court_time"] = ts_sec

        ox, oy, cw, ch = self.court_rect
        px = int(np.clip(ox + (x_cm / HALF_COURT_W_CM) * cw, ox, ox + cw))
        py = int(np.clip(oy + (y_cm / HALF_COURT_H_CM) * ch, oy, oy + ch))
        hm["trail_2d"].append((px, py))
        if len(hm["trail_2d"]) > 35:
            hm["trail_2d"].pop(0)

    def _run_pipeline_step(
        self,
        frame_720p: np.ndarray,
        f_idx: int,
        tracker: Optional[SingleHalfCourtTracker],
        hm: Dict[str, Any],
    ) -> Tuple[Optional[Dict[str, Any]], Any, bool]:
        ts = f_idx / max(1.0, self.video_fps)
        rec = None
        feet_pair = None

        if self.scene_verifier is not None:
            try:
                is_court, _ = self.scene_verifier.is_court_frame(frame_720p)
            except Exception:
                is_court = True
        else:
            is_court = True

        if not is_court:
            reset_tracker_full(tracker)
            hm["last_court_xy"] = None
            hm["last_court_time"] = None
            hm["trail_2d"].clear()
            hm["last_speed_ms"] = 0.0
            hm["last_status"] = "NO COURT"
            return None, None, False

        if tracker is not None and self.hybrid_adapter is not None:
            rec = tracker.process_frame(frame_720p, frame_idx=f_idx, timestamp=ts)
            if rec.get("bbox") is not None:
                feet_pair = self.hybrid_adapter.last_feet.get(rec["bbox"])

            cxy = rec.get("court_xy")
            if cxy is not None and all(np.isfinite(cxy)):
                self._update_heatmap_buf(hm, (float(cxy[0]), float(cxy[1])), ts)
                if rec.get("is_jumping"):
                    hm["last_status"] = "AIRBORNE"
                elif rec.get("is_predicted_by_world_model"):
                    hm["last_status"] = "WORLD MODEL"
                else:
                    hm["last_status"] = "ON GROUND"
            else:
                hm["last_court_xy"] = None
                hm["last_court_time"] = None
                hm["last_speed_ms"] = 0.0
                hm["last_status"] = "NO TARGET"
        else:
            hm["last_status"] = "NO MODEL"

        return rec, feet_pair, True

    def _draw_overlay(
        self,
        vis: np.ndarray,
        rec: Optional[Dict[str, Any]],
        feet_pair: Any,
        is_court: bool = True,
        override_bbox: Optional[Tuple[float, float, float, float]] = None,
        wireframe_override: Optional[List[Tuple[Tuple[int, int], Tuple[int, int]]]] = None,
        trail_img: Optional[List[Tuple[int, int, str]]] = None,
    ) -> np.ndarray:
        if not is_court:
            cv2.rectangle(vis, (16, 16), (430, 58), (24, 18, 60), -1)
            cv2.putText(
                vis, "NO COURT — TAM DUNG TRACKING", (28, 45),
                cv2.FONT_HERSHEY_SIMPLEX, 0.72, (90, 90, 255), 2, cv2.LINE_AA,
            )
            return vis

        wf = wireframe_override if wireframe_override is not None else self.wireframe_px
        for p1, p2 in wf:
            cv2.line(vis, p1, p2, (200, 178, 56), 2, cv2.LINE_AA)

        # Vẽ vệt quỹ đạo bàn chân trên video (giống run_demo.py)
        if trail_img and len(trail_img) >= 2:
            for k in range(1, len(trail_img)):
                px0, py0, _ = trail_img[k - 1]
                px1, py1, m1 = trail_img[k]
                tcol = (248, 189, 56) if m1 == "wm" else ((255, 0, 255) if m1 == "jump" else (0, 215, 255))
                cv2.line(vis, (px0, py0), (px1, py1), tcol, 2, cv2.LINE_AA)

        if rec is None:
            return vis

        is_jump = bool(rec.get("is_jumping"))
        is_wm = bool(rec.get("is_predicted_by_world_model"))
        if is_wm:
            color = (248, 189, 56)  # CYAN
            src_txt = "FLOW TRACK" if rec.get("source") == "world_model_visual" else "WORLD MODEL"
            label = src_txt
        elif is_jump:
            color = (255, 0, 255)   # TÍM (Magenta) khớp run_demo.py
            label = "AIRBORNE"
        else:
            color = (129, 185, 16)  # GREEN
            label = f"player {rec.get('score', 0.0):.2f}"

        bbox = override_bbox if override_bbox is not None else rec.get("bbox")
        if bbox is not None and all(np.isfinite(bbox)):
            x1, y1, x2, y2 = [int(round(v)) for v in bbox]
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 3)
            cv2.putText(vis, label, (x1, max(24, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)

        if feet_pair is not None:
            for pt in feet_pair:
                if pt is not None and all(np.isfinite(pt[:2])):
                    cv2.circle(vis, (int(round(pt[0])), int(round(pt[1]))), 5, (255, 220, 40), -1)

        # Vẽ chấm chân từ tọa độ court_xy ĐÃ LỌC (chiếu ngược qua H_inv, giống run_demo.py)
        # Chỉ fallback về foot_img thô nếu chưa có điểm chiếu nào.
        dot_pt: Optional[Tuple[int, int]] = None
        if trail_img:
            dot_pt = (trail_img[-1][0], trail_img[-1][1])
        else:
            fpt = rec.get("foot_img")
            if fpt is not None and all(np.isfinite(fpt)):
                dot_pt = (int(round(fpt[0])), int(round(fpt[1])))
        if dot_pt is not None:
            dot_c = (248, 189, 56) if is_wm else ((255, 0, 255) if is_jump else (0, 0, 255))
            cv2.circle(vis, dot_pt, 7, dot_c, -1)
            cv2.circle(vis, dot_pt, 9, (255, 255, 255), 2)
        return vis

    def _render_heatmap_from(self, hm: Dict[str, Any], mode: str) -> np.ndarray:
        canvas = self.base_court.copy()
        ox, oy, cw, ch = self.court_rect

        sig_cells = 5.0

        if mode == "density":
            raw = hm["density"]
            if float(raw.max()) > 1e-6:
                smooth = hm_eng.gaussian_smooth_2d(raw, sig_cells)
                smax = float(smooth.max())
                if smax > 1e-6:
                    # 1. Thang màu tuyến tính (hoặc log rất nhẹ) để KHÔNG bị lên đỏ nhanh
                    norm_f = np.clip(smooth / smax, 0.0, 1.0).astype(np.float32)
                    norm_big = np.clip(cv2.resize(norm_f, (cw, ch), interpolation=cv2.INTER_CUBIC), 0.0, 1.0)

                    # Thay dòng norm_u8 cũ trong nhánh mode == "density":
                    norm_u8 = np.clip((0.10 + 0.78 * norm_big) * 255.0, 0, 255).astype(np.uint8)
                    colored = cv2.applyColorMap(norm_u8, cv2.COLORMAP_TURBO)

                    # 2. Tăng nhẹ độ tươi (saturation) trong HSV mà không đổi sắc độ (không lệch sang đỏ)
                    hsv = cv2.cvtColor(colored, cv2.COLOR_BGR2HSV).astype(np.float32)
                    hsv[..., 1] = np.clip(hsv[..., 1] * 1.25, 0, 255)
                    colored = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

                    # 3. Alpha cao hơn hẳn để màu hiện rõ, không bị nhạt/bệt với nền sân
                    alpha = np.clip((norm_big ** 0.35) * 0.90, 0.0, 0.90)[..., None]
                    dst = canvas[oy : oy + ch, ox : ox + cw].astype(np.float32)
                    canvas[oy : oy + ch, ox : ox + cw] = np.clip(
                        dst * (1.0 - alpha) + colored.astype(np.float32) * alpha, 0, 255
                    ).astype(np.uint8)
        else:
            if float(hm["vel_cnt"].max()) > 1e-6:
                num_sm = hm_eng.gaussian_smooth_2d(hm["vel_sum"], sig_cells)
                den_sm = hm_eng.gaussian_smooth_2d(hm["vel_cnt"], sig_cells)
                dmax = float(den_sm.max())
                if dmax > 1e-6:
                    vel_map = np.zeros_like(num_sm, dtype=np.float32)
                    sup = den_sm > 1e-6
                    vel_map[sup] = np.clip(
                        num_sm[sup] / np.maximum(den_sm[sup], 1e-6), 0.0, VEL_DISPLAY_MAX_MS
                    )
                    vel_big = np.clip(cv2.resize(vel_map, (cw, ch), interpolation=cv2.INTER_CUBIC), 0.0, VEL_DISPLAY_MAX_MS)

                    den_norm = np.clip(den_sm / dmax, 0.0, 1.0).astype(np.float32)
                    den_big = np.clip(cv2.resize(den_norm, (cw, ch), interpolation=cv2.INTER_CUBIC), 0.0, 1.0)

                    norm_u8 = np.clip((vel_big / VEL_DISPLAY_MAX_MS) * 255.0, 0, 255).astype(np.uint8)
                    colored = cv2.applyColorMap(norm_u8, cv2.COLORMAP_PLASMA)

                    hsv = cv2.cvtColor(colored, cv2.COLOR_BGR2HSV).astype(np.float32)
                    hsv[..., 1] = np.clip(hsv[..., 1] * 1.25, 0, 255)
                    colored = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

                    alpha = np.clip((den_big ** 0.35) * 0.90, 0.0, 0.90)[..., None]
                    dst = canvas[oy : oy + ch, ox : ox + cw].astype(np.float32)
                    canvas[oy : oy + ch, ox : ox + cw] = np.clip(
                        dst * (1.0 - alpha) + colored.astype(np.float32) * alpha, 0, 255
                    ).astype(np.uint8)

        _draw_bwf_lines_on(canvas, self.court_rect)

        trail = hm["trail_2d"]
        if len(trail) >= 2:
            cv2.polylines(canvas, [np.array(trail, dtype=np.int32)], False, (255, 255, 255), 2, cv2.LINE_AA)

        if hm["last_court_xy"] is not None:
            xm, ym = hm["last_court_xy"]
            px = int(np.clip(ox + (xm / HALF_COURT_W_CM) * cw, ox, ox + cw))
            py = int(np.clip(oy + (ym / HALF_COURT_H_CM) * ch, oy, oy + ch))
            cv2.circle(canvas, (px, py), 8, (255, 255, 255), -1)
            if hm["last_status"] == "AIRBORNE":
                dot_c = (255, 0, 255)  # Tím (Magenta) khớp run_demo.py
            elif hm["last_status"] == "WORLD MODEL":
                dot_c = (248, 189, 56)
            else:
                dot_c = (40, 60, 255)
            cv2.circle(canvas, (px, py), 6, dot_c, -1)

        return canvas

    def _refresh_current_views(self) -> None:
        if self.current_frame is None:
            return
        draw_box = (
            tuple(float(v) for v in self._live_smooth_bbox)
            if (self._live_smooth_bbox is not None and self._live_bbox_miss <= 3)
            else None
        )
        vis = self._draw_overlay(
            self.current_frame.copy(),
            self.last_rec,
            self.last_feet_pair,
            self.last_is_court,
            override_bbox=draw_box,
            trail_img=self._live_trail_img,
        )
        heat = self._render_heatmap_from(self.hm, self.heatmap_mode.get())
        self.last_heatmap_vis = heat
        self._render_views(vis, heat)

    def _step_frame(self) -> None:
        if not self.is_playing or self.cap is None:
            return
        t0 = time.perf_counter()
        ok, frame = self._read_720p_frame(self.cap)
        if not ok or frame is None:
            self._stop_playback()
            return

        self.frame_idx = min(self.total_frames - 1, self.frame_idx + 1)
        self.current_frame = frame
        rec, feet_pair, is_court = self._run_pipeline_step(frame, self.frame_idx, self.tracker, self.hm)
        self.last_rec = rec
        self.last_feet_pair = feet_pair
        self.last_is_court = is_court

        # Làm mượt bbox & vệt quỹ đạo bàn chân ngay khi phát live (giống run_demo.py)
        if not is_court:
            self._live_smooth_bbox = None
            self._live_bbox_miss = 99
            self._live_trail_img.clear()
        else:
            if rec is not None and rec.get("bbox") is not None and all(np.isfinite(rec["bbox"])):
                cur_b = np.asarray(rec["bbox"], dtype=np.float64)
                if self._live_smooth_bbox is None or self._live_bbox_miss > 4:
                    self._live_smooth_bbox = cur_b
                else:
                    disp = float(np.max(np.abs(cur_b - self._live_smooth_bbox)))
                    alpha = 0.25 if disp < 6.0 else (0.85 if disp > 20.0 else 0.25 + (disp - 6.0) / 14.0 * 0.60)
                    self._live_smooth_bbox = alpha * cur_b + (1.0 - alpha) * self._live_smooth_bbox
                self._live_bbox_miss = 0
            else:
                self._live_bbox_miss += 1

            if rec is not None and rec.get("court_xy") is not None and self.H_inv is not None:
                cxy = rec["court_xy"]
                if all(np.isfinite(cxy)):
                    p_img = cv2.perspectiveTransform(
                        np.array([[[float(cxy[0]), float(cxy[1])]]], dtype=np.float64), self.H_inv
                    )[0, 0]
                    if np.all(np.isfinite(p_img)):
                        mode = (
                            "wm" if rec.get("is_predicted_by_world_model")
                            else ("jump" if rec.get("is_jumping") else "det")
                        )
                        self._live_trail_img.append((int(round(p_img[0])), int(round(p_img[1])), mode))
                        if len(self._live_trail_img) > 40:
                            self._live_trail_img.pop(0)

        draw_box = (
            tuple(float(v) for v in self._live_smooth_bbox)
            if (self._live_smooth_bbox is not None and self._live_bbox_miss <= 3)
            else None
        )
        vis = self._draw_overlay(
            frame.copy(),
            rec,
            feet_pair,
            is_court,
            override_bbox=draw_box,
            trail_img=self._live_trail_img,
        )
        heat = self._render_heatmap_from(self.hm, self.heatmap_mode.get())
        self.last_heatmap_vis = heat
        self._render_views(vis, heat)

        inst_fps = 1.0 / max(1e-4, time.perf_counter() - t0)
        self.last_fps_ema = inst_fps if self.last_fps_ema <= 0 else (0.8 * self.last_fps_ema + 0.2 * inst_fps)
        self._update_stat_labels()

        if not self._scrubbing:
            self.time_slider.set(self.frame_idx)
            self._update_time_label()

        elapsed_ms = int((time.perf_counter() - t0) * 1000.0)
        target_ms = max(1, int(1000.0 / max(1.0, self.video_fps)))
        self.after_job = self.after(max(1, target_ms - elapsed_ms), self._step_frame)

    def _update_stat_labels(self) -> None:
        if not hasattr(self, "val_fps"):
            return
        st = self.hm["last_status"]
        self.val_fps.config(text=f"{self.last_fps_ema:.1f}")
        self.val_speed.config(text=f"{self.hm['last_speed_ms']:.2f} m/s")
        color_map = {
            "ON GROUND": GREEN,
            "AIRBORNE": "#d946ef",
            "WORLD MODEL": CYAN,
            "NO COURT": RED,
            "NO TARGET": TEXT_MUTED,
            "NO MODEL": RED,
        }
        self.val_phase.config(text=f"● {st}", fg=color_map.get(st, TEXT_MAIN))
        xm, ym = self.hm["last_xy_m"]
        self.val_xy.config(text=f"{xm:.2f}m, {ym:.2f}m")
        self.val_dist.config(text=f"{self.hm['total_dist_m']:.1f} m")

    def _render_views(self, video_bgr: np.ndarray, heatmap_bgr: np.ndarray) -> None:
        vw = max(240, self.video_label.winfo_width() - 6)
        vh = max(200, self.video_label.winfo_height() - 6)
        hw = max(200, self.heatmap_label.winfo_width() - 6)
        hh = max(200, self.heatmap_label.winfo_height() - 6)
        self._video_photo = bgr_to_photo(video_bgr, vw, vh)
        self.video_label.config(image=self._video_photo)
        self._heatmap_photo = bgr_to_photo(heatmap_bgr, hw, hh)
        self.heatmap_label.config(image=self._heatmap_photo)

    # ------------------------------------------------------------------
    # XUẤT VIDEO ĐÚNG CHUẨN 720p (1280 x 720) — ĐỘC LẬP, CÓ NÚT HỦY
    # ------------------------------------------------------------------
    def _export_video_720p(self) -> None:
        if self.video_path is None or self.H is None:
            messagebox.showwarning("Chưa có video", "Vui lòng chọn video trước khi xuất.")
            return
        if self.hybrid_adapter is None:
            messagebox.showwarning("Thiếu mô hình", "Không tìm thấy weights MobileNet-SSD để xuất video tracking.")
            return

        out_path = filedialog.asksaveasfilename(
            title="Xuất Video Demo chuẩn 720p (1280×720)",
            defaultextension=".mp4",
            initialfile="badminton_heatmap_720p.mp4",
            filetypes=[("MP4 video", "*.mp4")],
        )
        if not out_path:
            return

        was_playing = self.is_playing
        self._stop_playback()
        self._export_cancel = False

        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            messagebox.showerror("Lỗi", "Không thể mở lại file video để xuất.")
            return

        fps = float(cap.get(cv2.CAP_PROP_FPS))
        fps = fps if fps > 1.0 else 30.0
        total = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))

        left_w, right_w = 864, OUT_720P_W - 864  # Đúng chuẩn 1280 x 720
        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (OUT_720P_W, OUT_720P_H))
        if not writer.isOpened():
            cap.release()
            messagebox.showerror("Lỗi codec", "Không thể khởi tạo file MP4 đầu ra.")
            return

        # 2-PASS chuẩn run_demo.py:
        #   Pass 1: enable_airborne_gate=False (+ DynamicCourtHomographyTracker nếu không click tay)
        #   Refine: refine_full_history() -> Parabolic Airborne Gate + Occlusion Bridge + Savitzky-Golay
        #   Pass 2: smooth_bbox + điểm tím (255, 0, 255) + heatmap mượt
        use_dynamic = self.lbl_calib_badge.cget("text") != "CLICK TAY"
        dyn_court = DynamicCourtHomographyTracker() if use_dynamic else None
        exp_tracker = self._create_tracker(self.H, enable_airborne_gate=False)
        exp_hm = make_heatmap_state()
        mode = self.heatmap_mode.get()

        prog = tk.Toplevel(self)
        prog.title("Đang xuất video 720p (2-Pass)...")
        prog.configure(bg=BG_DARK)
        prog.geometry("410x145")
        prog.grab_set()
        prog.protocol("WM_DELETE_WINDOW", lambda: setattr(self, "_export_cancel", True))

        lbl_p = tk.Label(prog, text=f"Pass 1/2 Tracking: 0 / {total} frame", bg=BG_DARK, fg=TEXT_MAIN, font=(FONT_UI, 12, "bold"))
        lbl_p.pack(pady=(24, 12))
        AppButton(
            prog, text="Hủy xuất", command=lambda: setattr(self, "_export_cancel", True),
            bg=RED, fg=TEXT_MAIN, relief=tk.FLAT, padx=16, pady=6, font=(FONT_UI, 11, "bold"), cursor="hand2",
        ).pack()

        history: List[Dict[str, Any]] = []
        feet_per_frame: List[Any] = []
        wf_per_frame: List[Optional[List[Tuple[Tuple[int, int], Tuple[int, int]]]]] = []
        H_inv_per_frame: List[Optional[np.ndarray]] = []
        idx = 0
        try:
            # --- PASS 1: Thu thập tracking thô (chưa bật online gate) ---
            while not self._export_cancel:
                ok, frame = self._read_720p_frame(cap)
                if not ok or frame is None:
                    break
                cur_is_court = True
                cur_wf = self.wireframe_px
                cur_H_inv = self.H_inv
                if dyn_court is not None:
                    H_dyn, cur_is_court, _ = dyn_court.update(frame)
                    if cur_is_court and H_dyn is not None and is_valid_homography(H_dyn):
                        if exp_tracker is not None:
                            exp_tracker.update_homography(H_dyn, recompute_roi=True)
                        cur_H_inv = np.linalg.inv(H_dyn)
                        cur_wf = build_wireframe_px(cur_H_inv)
                    else:
                        cur_is_court = False
                        cur_H_inv = None
                elif self.scene_verifier is not None:
                    try:
                        cur_is_court, _ = self.scene_verifier.is_court_frame(frame)
                    except Exception:
                        cur_is_court = True

                if not cur_is_court:
                    reset_tracker_full(exp_tracker)
                    history.append({
                        "frame_idx": idx,
                        "timestamp": idx / fps,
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
                    })
                    feet_per_frame.append(None)
                    wf_per_frame.append(None)
                    H_inv_per_frame.append(None)
                else:
                    rec = exp_tracker.process_frame(frame, frame_idx=idx, timestamp=idx / fps)
                    rec["is_no_court"] = False
                    history.append(rec)
                    feet_per_frame.append(
                        self.hybrid_adapter.last_feet.get(rec["bbox"]) if rec.get("bbox") is not None else None
                    )
                    wf_per_frame.append(cur_wf)
                    H_inv_per_frame.append(cur_H_inv)

                idx += 1
                if idx % 10 == 0 or idx == total:
                    lbl_p.config(text=f"Pass 1/2 Tracking: {idx} / {total} frame")
                    prog.update()

            # --- REFINE: Parabolic Airborne Gate + Occlusion Bridge + Savitzky-Golay ---
            if not self._export_cancel and history:
                lbl_p.config(text="Đang lọc Parabolic Airborne Gate & làm mượt...")
                prog.update()
                history = refine_full_history(history)

            # --- PASS 2: Render video 1280x720 với smooth_bbox & điểm tím ---
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            smooth_bbox = None
            bbox_miss = 0
            exp_trail_img: List[Tuple[int, int, str]] = []
            rendered = 0
            for i, rec in enumerate(history):
                if self._export_cancel:
                    break
                ok, frame = self._read_720p_frame(cap)
                if not ok or frame is None:
                    break

                is_court = not bool(rec.get("is_no_court", False))
                ts = i / fps
                if not is_court:
                    smooth_bbox = None
                    bbox_miss = 99
                    exp_trail_img.clear()
                    exp_hm["last_court_xy"] = None
                    exp_hm["last_court_time"] = None
                    exp_hm["trail_2d"].clear()
                    exp_hm["last_speed_ms"] = 0.0
                    exp_hm["last_status"] = "NO COURT"
                else:
                    cxy = rec.get("court_xy")
                    if cxy is not None and all(np.isfinite(cxy)):
                        self._update_heatmap_buf(exp_hm, (float(cxy[0]), float(cxy[1])), ts)
                        if rec.get("is_jumping"):
                            exp_hm["last_status"] = "AIRBORNE"
                        elif rec.get("is_predicted_by_world_model"):
                            exp_hm["last_status"] = "WORLD MODEL"
                        else:
                            exp_hm["last_status"] = "ON GROUND"
                        cur_H_inv = H_inv_per_frame[i] if H_inv_per_frame[i] is not None else self.H_inv
                        if cur_H_inv is not None:
                            p_img = cv2.perspectiveTransform(
                                np.array([[[float(cxy[0]), float(cxy[1])]]], dtype=np.float64), cur_H_inv
                            )[0, 0]
                            if np.all(np.isfinite(p_img)):
                                mode_t = (
                                    "wm" if rec.get("is_predicted_by_world_model")
                                    else ("jump" if rec.get("is_jumping") else "det")
                                )
                                exp_trail_img.append((int(round(p_img[0])), int(round(p_img[1])), mode_t))
                                if len(exp_trail_img) > 40:
                                    exp_trail_img.pop(0)
                    else:
                        exp_hm["last_court_xy"] = None
                        exp_hm["last_court_time"] = None
                        exp_hm["last_speed_ms"] = 0.0
                        exp_hm["last_status"] = "NO TARGET"

                # Adaptive bbox smoothing giống render_split_demo.py
                if rec.get("bbox") is not None and all(np.isfinite(rec["bbox"])):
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

                draw_box = tuple(float(v) for v in smooth_bbox) if (smooth_bbox is not None and bbox_miss <= 3) else None
                vis = self._draw_overlay(
                    frame.copy(),
                    rec if is_court else None,
                    feet_per_frame[i],
                    is_court=is_court,
                    override_bbox=draw_box,
                    wireframe_override=wf_per_frame[i],
                    trail_img=exp_trail_img,
                )
                heat = self._render_heatmap_from(exp_hm, mode)

                left_pane = fit_bgr_letterbox(vis, left_w, OUT_720P_H, bg_bgr=(24, 10, 4))
                right_pane = fit_bgr_letterbox(heat, right_w, OUT_720P_H, bg_bgr=(30, 18, 8))

                mode_lbl = "DENSITY KDE (LOG)" if mode == "density" else "VELOCITY KDE (m/s)"
                cv2.putText(right_pane, f"BWF 2D HEATMAP | {mode_lbl}", (18, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 240, 210), 2, cv2.LINE_AA)
                xm, ym = exp_hm["last_xy_m"]
                cv2.putText(
                    right_pane,
                    f"Time: {format_mmss(ts)}  |  Dist: {exp_hm['total_dist_m']:.1f} m",
                    (18, OUT_720P_H - 64), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (235, 245, 255), 1, cv2.LINE_AA,
                )
                cv2.putText(
                    right_pane,
                    f"Speed: {exp_hm['last_speed_ms']:.2f} m/s  |  ({xm:.2f}, {ym:.2f}) m",
                    (18, OUT_720P_H - 36), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (160, 235, 190), 1, cv2.LINE_AA,
                )
                state_col = (255, 0, 255) if exp_hm["last_status"] == "AIRBORNE" else (120, 200, 255)
                cv2.putText(
                    right_pane,
                    f"State: {exp_hm['last_status']}",
                    (18, OUT_720P_H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.50, state_col, 1, cv2.LINE_AA,
                )

                writer.write(np.hstack([left_pane, right_pane]))
                rendered += 1
                if rendered % 15 == 0 or rendered == len(history):
                    lbl_p.config(text=f"Pass 2/2 Xuất 720p: {rendered} / {len(history)} frame")
                    prog.update()
            idx = rendered
        finally:
            cap.release()
            writer.release()
            try:
                prog.destroy()
            except Exception:
                pass

        if self._export_cancel:
            messagebox.showinfo("Đã hủy", f"Đã dừng xuất sau {idx} frame.\nFile tạm: {out_path}")
        else:
            messagebox.showinfo("Hoàn tất", f"Đã xuất video chuẩn 1280×720 (720p):\n{out_path}")

        if was_playing and not self._export_cancel:
            self._start_playback()

    # ------------------------------------------------------------------
    # ĐIỀU KHIỂN PLAY / PAUSE / MODE / TUA / LƯU ẢNH
    # ------------------------------------------------------------------
    def _toggle_play(self) -> None:
        if self.cap is None:
            return
        if self.is_playing:
            self._stop_playback()
        else:
            self._start_playback()

    def _start_playback(self) -> None:
        if self.cap is None or self.is_playing:
            return
        # Nếu đang ở cuối video thì tự quay về đầu và reset tracker + heatmap
        if self.frame_idx >= self.total_frames - 1:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self.frame_idx = 0
            reset_tracker_full(self.tracker)
            self._reset_heatmap_buffers()
            ok, frame0 = self._read_720p_frame(self.cap)
            if ok and frame0 is not None:
                self.current_frame = frame0
            self.time_slider.set(0)
            self._update_time_label()
        self.is_playing = True
        self.btn_play.config(text="⏸ Dừng", bg=AMBER)
        self._step_frame()

    def _stop_playback(self) -> None:
        self.is_playing = False
        if self.after_job is not None:
            try:
                self.after_cancel(self.after_job)
            except Exception:
                pass
            self.after_job = None
        if hasattr(self, "btn_play"):
            self.btn_play.config(text="▶ Chạy", bg=ACCENT)

    def _set_mode(self, mode: str) -> None:
        self.heatmap_mode.set(mode)
        self._refresh_mode_buttons()
        self._refresh_current_views()

    def _refresh_mode_buttons(self) -> None:
        is_density = self.heatmap_mode.get() == "density"
        self.btn_mode_density.config(
            bg=ACCENT if is_density else BG_CARD,
            fg=TEXT_MAIN if is_density else TEXT_MUTED,
        )
        self.btn_mode_velocity.config(
            bg=ACCENT if not is_density else BG_CARD,
            fg=TEXT_MAIN if not is_density else TEXT_MUTED,
        )
        self.lbl_mode_badge.config(
            text="MẬT ĐỘ" if is_density else "VẬN TỐC (m/s)",
            bg=ACCENT if is_density else AMBER,
            fg=TEXT_MAIN if is_density else "#0b1220",
        )

    def _on_slider_move(self, _v: str) -> None:
        if self._scrubbing and self.cap is not None:
            t = int(self.time_slider.get())
            self.lbl_time.config(text=f"{format_mmss(t / self.video_fps)} / {format_mmss(self.total_frames / self.video_fps)}")

    def _on_slider_release(self, _e) -> None:
        self._scrubbing = False
        if self.cap is None:
            return
        target = int(np.clip(self.time_slider.get(), 0, max(0, self.total_frames - 1)))
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, target)
        ok, frame = self._read_720p_frame(self.cap)
        if ok and frame is not None:
            self.frame_idx = target
            self.current_frame = frame
            # Reset tracker & trạng thái nối quỹ đạo để tránh nhảy vận tốc khi tua
            reset_tracker_full(self.tracker)
            self.hm["last_court_xy"] = None
            self.hm["last_court_time"] = None
            self.hm["trail_2d"].clear()
            self.hm["last_speed_ms"] = 0.0
            self.hm["last_status"] = "NO TARGET"
            self.last_rec = None
            self.last_feet_pair = None
            self.last_is_court = True
            self._live_smooth_bbox = None
            self._live_bbox_miss = 0
            self._live_trail_img.clear()
            self._update_stat_labels()
            self._refresh_current_views()
            self._update_time_label()

    def _update_time_label(self) -> None:
        cur = self.frame_idx / max(1.0, self.video_fps)
        tot = self.total_frames / max(1.0, self.video_fps)
        self.lbl_time.config(text=f"{format_mmss(cur)} / {format_mmss(tot)}")

    def _save_heatmap_image(self) -> None:
        out_path = filedialog.asksaveasfilename(
            title="Lưu ảnh Heatmap 2D",
            defaultextension=".png",
            initialfile=f"heatmap_{self.heatmap_mode.get()}.png",
            filetypes=[("PNG image", "*.png"), ("JPEG image", "*.jpg")],
        )
        if not out_path:
            return
        if imwrite_unicode(out_path, self.last_heatmap_vis):
            messagebox.showinfo("Đã lưu", f"Đã xuất ảnh heatmap tại:\n{out_path}")
        else:
            messagebox.showerror("Lỗi lưu ảnh", f"Không thể ghi file:\n{out_path}")

    def _on_close(self) -> None:
        self._cancel_calib_job()
        self._stop_playback()
        self._export_cancel = True
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.destroy()


if __name__ == "__main__":
    app = BadmintonHeatmapApp()
    app.mainloop()
