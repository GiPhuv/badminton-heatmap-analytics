#!/usr/bin/env python3
"""
Task 2 (Bước 3) - Baseline Truyền Thống không dùng Deep Learning (baseline_motion.py)
Kết hợp:
  1. MOG2 Background Subtraction (tách vật thể chuyển động khỏi nền sân tĩnh)
  2. Dense Optical Flow Farneback (lọc nhiễu ánh sáng/bóng đổ, giữ chuyển động thật của VĐV)

Đầu ra:
  - Lớp MotionBaselineDetector với hàm chuẩn predict(frame) để evaluate.py gọi trực tiếp
  - Video minh họa (baseline_demo.mp4) + 3 ảnh mẫu cho báo cáo
  - File thống kê baseline_metrics.json (FPS trung bình, Detection Rate %)

Cách chạy:
  python baseline_motion.py --video match.mp4 --output baseline_out --max-frames 600
"""

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


class MotionBaselineDetector:
    """Bộ phát hiện VĐV & điểm chân truyền thống: MOG2 + Optical Flow Farneback."""

    def __init__(
        self,
        roi_polygon: Optional[np.ndarray] = None,
        near_court_y_ratio: float = 0.42,
        min_area: int = 900,
        max_area: int = 80000,
        flow_thresh: float = 1.2,
        max_players: int = 1,
        flow_scale: float = 0.5,
    ) -> None:
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=300, varThreshold=36, detectShadows=True
        )
        self.roi_polygon = roi_polygon
        self.near_court_y_ratio = near_court_y_ratio
        self.min_area = min_area
        self.max_area = max_area
        self.flow_thresh = flow_thresh
        self.max_players = max_players
        self.flow_scale = flow_scale

        self.prev_gray_small: Optional[np.ndarray] = None
        self.kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self.kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))

    def _build_roi_mask(self, h: int, w: int) -> np.ndarray:
        mask = np.zeros((h, w), dtype=np.uint8)
        if self.roi_polygon is not None and len(self.roi_polygon) >= 3:
            pts = np.asarray(self.roi_polygon, dtype=np.int32).reshape((-1, 1, 2))
            cv2.fillPoly(mask, [pts], 255)
        else:
            # Mặc định tập trung vào nửa sân gần camera (1 bên sân đang xét)
            y0 = int(h * self.near_court_y_ratio)
            x0, x1 = int(w * 0.12), int(w * 0.88)
            mask[y0:h, x0:x1] = 255
        return mask

    def predict(self, frame: np.ndarray) -> List[Dict]:
        """
        Dự đoán vị trí VĐV & điểm chân trên 1 frame BGR.
        Trả về list dict:
          {"bbox": [x1, y1, x2, y2], "foot_point": (fx, fy), "score": float}
        """
        h, w = frame.shape[:2]

        # 1. Tách nền bằng MOG2 (loại bóng đổ giá trị 127, chỉ giữ foreground == 255)
        fg_raw = self.bg_subtractor.apply(frame)
        fg_mask = np.where(fg_raw == 255, 255, 0).astype(np.uint8)

        # 2. Tính Dense Optical Flow Farneback ở kích thước thu nhỏ để đạt tốc độ cao
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        sw = max(64, int(w * self.flow_scale))
        sh = max(64, int(h * self.flow_scale))
        gray_small = cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA)

        flow_mask_full = np.full((h, w), 255, dtype=np.uint8)
        flow_mag_full: Optional[np.ndarray] = None

        if self.prev_gray_small is not None and self.prev_gray_small.shape == gray_small.shape:
            flow = cv2.calcOpticalFlowFarneback(
                self.prev_gray_small,
                gray_small,
                None,
                pyr_scale=0.5,
                levels=2,
                winsize=13,
                iterations=2,
                poly_n=5,
                poly_sigma=1.1,
                flags=0,
            )
            mag, _ = cv2.cartToPolar(flow[..., 0], flow[..., 1])
            flow_bin_small = (mag >= self.flow_thresh).astype(np.uint8) * 255
            flow_mask_full = cv2.resize(flow_bin_small, (w, h), interpolation=cv2.INTER_NEAREST)
            flow_mag_full = cv2.resize(mag, (w, h), interpolation=cv2.INTER_LINEAR)

        self.prev_gray_small = gray_small

        # 3. Kết hợp MOG2 + Optical Flow + ROI nửa sân
        # Dùng phép giao (AND) với dilation của flow để giữ người di chuyển và lọc nhiễu đèn/sân
        flow_dilated = cv2.dilate(flow_mask_full, self.kernel_close, iterations=1)
        combined = cv2.bitwise_and(fg_mask, flow_dilated)

        roi_mask = self._build_roi_mask(h, w)
        combined = cv2.bitwise_and(combined, roi_mask)

        # Khử nhiễu chấm nhỏ & nối liền thân người
        combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, self.kernel_open)
        combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, self.kernel_close)

        # 4. Tìm contour đạt ngưỡng diện tích & tỉ lệ hình dáng người
        contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections: List[Tuple[float, Dict]] = []

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < self.min_area or area > self.max_area:
                continue

            x, y, bw, bh = cv2.boundingRect(cnt)
            aspect = bh / float(max(bw, 1))
            if aspect < 0.7 or aspect > 5.0:
                continue

            # Tính điểm tin cậy dựa trên cường độ chuyển động + diện tích
            mean_flow = 1.0
            if flow_mag_full is not None:
                patch = flow_mag_full[y : y + bh, x : x + bw]
                if patch.size > 0:
                    mean_flow = float(np.mean(patch))

            score = float(min(0.99, 0.35 + 0.15 * mean_flow + 0.5 * min(1.0, area / 12000.0)))
            foot_x = float(x + bw / 2.0)
            foot_y = float(y + bh)

            detections.append(
                (
                    area * (1.0 + mean_flow),
                    {
                        "bbox": [float(x), float(y), float(x + bw), float(y + bh)],
                        "foot_point": (foot_x, foot_y),
                        "score": round(score, 3),
                    },
                )
            )

        detections.sort(key=lambda item: item[0], reverse=True)
        return [d[1] for d in detections[: self.max_players]]


def draw_detections(frame: np.ndarray, detections: List[Dict], fps_val: float) -> np.ndarray:
    vis = frame.copy()
    for det in detections:
        x1, y1, x2, y2 = [int(v) for v in det["bbox"]]
        fx, fy = [int(v) for v in det["foot_point"]]
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 215, 255), 2)
        cv2.circle(vis, (fx, fy), 6, (0, 0, 255), -1)
        cv2.putText(
            vis,
            f"Motion {det['score']:.2f}",
            (x1, max(18, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 215, 255),
            2,
        )
    cv2.putText(
        vis,
        f"Baseline (MOG2 + Farneback) | FPS: {fps_val:.1f}",
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (50, 255, 50),
        2,
    )
    return vis


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Chạy Baseline truyền thống (MOG2 + Optical Flow Farneback) trên video cầu lông."
    )
    parser.add_argument("--video", required=True, help="Đường dẫn video cầu lông (.mp4)")
    parser.add_argument("--output", default="baseline_out", help="Thư mục lưu kết quả & video demo")
    parser.add_argument("--max-frames", type=int, default=600, help="Số frame chạy thử (0 = chạy hết video)")
    parser.add_argument("--max-players", type=int, default=1, help="Số VĐV cần bắt ở nửa sân gần (mặc định 1)")
    parser.add_argument("--near-y", type=float, default=0.42, help="Ngưỡng tỉ lệ Y bắt đầu nửa sân gần (mặc định 0.42)")
    args = parser.parse_args()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise FileNotFoundError(f"Không mở được video: {args.video}")

    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    demo_path = out_dir / "baseline_demo.mp4"
    writer = cv2.VideoWriter(str(demo_path), cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (w, h))

    detector = MotionBaselineDetector(
        near_court_y_ratio=args.near_y,
        max_players=args.max_players,
    )

    frame_count = 0
    detected_frames = 0
    total_infer_time = 0.0
    saved_samples = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if args.max_frames > 0 and frame_count >= args.max_frames:
            break

        t0 = time.perf_counter()
        dets = detector.predict(frame)
        dt = time.perf_counter() - t0

        # Bỏ qua 15 frame đầu để MOG2 khởi tạo nền sân ổn định
        if frame_count >= 15:
            total_infer_time += dt
            if len(dets) > 0:
                detected_frames += 1

        inst_fps = 1.0 / max(dt, 1e-6)
        vis = draw_detections(frame, dets, inst_fps)
        writer.write(vis)

        # Lưu 3 ảnh mẫu đẹp để đưa vào báo cáo
        if len(dets) > 0 and frame_count in (60, 180, 360) and saved_samples < 3:
            cv2.imwrite(str(out_dir / f"baseline_sample_{frame_count}.jpg"), vis)
            saved_samples += 1

        frame_count += 1

    cap.release()
    writer.release()

    eval_frames = max(1, frame_count - 15)
    avg_fps = eval_frames / max(total_infer_time, 1e-6)
    det_rate = (detected_frames / eval_frames) * 100.0

    metrics = {
        "model": "Baseline (MOG2 + Farneback)",
        "video": args.video,
        "frames_evaluated": eval_frames,
        "avg_fps": round(avg_fps, 2),
        "detection_rate_pct": round(det_rate, 2),
    }
    (out_dir / "baseline_metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("=== KẾT QUẢ BASELINE TRUYỀN THỐNG (MOG2 + FARNEBACK) ===")
    print(f"Frames đã đánh giá : {eval_frames}")
    print(f"Tốc độ trung bình  : {avg_fps:.2f} FPS (CPU)")
    print(f"Detection Rate     : {det_rate:.2f}%")
    print(f"Video minh họa     : {demo_path.resolve()}")
    print(f"File chỉ số JSON   : {(out_dir / 'baseline_metrics.json').resolve()}")


if __name__ == "__main__":
    main()