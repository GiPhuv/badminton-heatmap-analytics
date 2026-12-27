#!/usr/bin/env python3
"""
Task 2 (Bước 5) - Framework Benchmark chung (evaluate.py)
Chấm điểm chung cho cả Người 2 (Baseline MOG2+Farneback, MobileNet-SSD+Focal Loss)
và Người 3A - Gia Phúc (bất kỳ model nào có hàm predict(frame) hoặc weights YOLO .pt).

3 chỉ số chấm điểm chuẩn trên tập Test (3 phút cuối video):
  1. FPS (tốc độ xử lý khung hình/giây)
  2. mAP@0.5 & Detection Rate (%)
  3. Foot-Ground Error (cm) — sai số vị trí bàn chân thực tế trên mặt sân 2D qua ma trận Homography H

Đầu ra tự động cho báo cáo & slide:
  - eval_out/benchmark_table.csv
  - eval_out/benchmark_table.md
  - eval_out/benchmark_chart.png (biểu đồ cột 3 chỉ số so sánh các model)
  - eval_out/training_loss_curve.png (nếu truyền --history training_history.json)

Cách chạy mẫu:
  python evaluate.py --test-dir dataset_frames/test --mobilenet-weights mobilenet_out/mobilenet_ssd_focal_best.pth
  (Nếu đã có ma trận H từ Huỳnh Phước Thành):
  python evaluate.py --test-dir dataset_frames/test --homography H.npy --mobilenet-weights mobilenet_out/mobilenet_ssd_focal_best.pth --yolo-weights sota_best.pt
"""

import argparse
import csv
import importlib
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# Kích thước chuẩn 1 nửa sân cầu lông (mét): đánh đơn 5.18 x 6.70, đánh đôi 6.10 x 6.70
COURT_W_SINGLES = 5.18
COURT_W_DOUBLES = 6.10
COURT_H_HALF = 6.70


def load_or_build_homography(
    h_path: Optional[str],
    corners_str: Optional[str],
    img_w: int,
    img_h: int,
    doubles: bool = False,
) -> Tuple[np.ndarray, str]:
    """
    Nạp ma trận Homography H (3x3) từ file .npy/.json của Người 1 (Thành),
    hoặc tính trực tiếp từ 4 góc sân (TL;TR;BR;BL), hoặc dùng hình thang mặc định để test.
    """
    court_w = COURT_W_DOUBLES if doubles else COURT_W_SINGLES
    dst_pts = np.array(
        [[0.0, 0.0], [court_w, 0.0], [court_w, COURT_H_HALF], [0.0, COURT_H_HALF]],
        dtype=np.float32,
    )

    if h_path:
        p = Path(h_path)
        if not p.exists():
            raise FileNotFoundError(f"Không tìm thấy file ma trận Homography: {h_path}")
        if p.suffix.lower() == ".npy":
            H = np.load(str(p)).astype(np.float64)
        else:
            data = json.loads(p.read_text(encoding="utf-8"))
            H = np.array(data["H"] if isinstance(data, dict) and "H" in data else data, dtype=np.float64)
        return H, f"Loaded from {p.name}"

    if corners_str:
        # Format: "x1,y1;x2,y2;x3,y3;x4,y4" (TL -> TR -> BR -> BL)
        pts = []
        for pair in corners_str.split(";"):
            x_s, y_s = pair.strip().split(",")
            pts.append([float(x_s), float(y_s)])
        src_pts = np.array(pts, dtype=np.float32)
        H, _ = cv2.findHomography(src_pts, dst_pts)
        return H, "Computed from --court-corners"

    # Fallback: hình thang ước lượng nửa sân gần để chạy benchmark ngay khi chưa có H.npy từ Thành
    src_pts = np.array(
        [
            [img_w * 0.25, img_h * 0.45],
            [img_w * 0.75, img_h * 0.45],
            [img_w * 0.90, img_h * 0.95],
            [img_w * 0.10, img_h * 0.95],
        ],
        dtype=np.float32,
    )
    H, _ = cv2.findHomography(src_pts, dst_pts)
    return H, "Default near-court trapezoid (thay bằng --homography H.npy từ Thành khi có)"


def project_point_2d(pt: Tuple[float, float], H: np.ndarray) -> np.ndarray:
    """Chiếu 1 điểm pixel (x, y) sang tọa độ thực (mét) trên sân 2D bằng ma trận H."""
    vec = np.array([[[float(pt[0]), float(pt[1])]]], dtype=np.float64)
    out = cv2.perspectiveTransform(vec, H)[0, 0]
    return out


def compute_iou(box_a: List[float], box_b: List[float]) -> float:
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    return inter / max(area_a + area_b - inter, 1e-6)


def load_gt_for_image(label_path: Path, img_w: int, img_h: int) -> Tuple[List[List[float]], List[Tuple[float, float]]]:
    """Đọc nhãn ground-truth (player + foot_contact) từ file .txt chuẩn YOLO."""
    player_boxes: List[List[float]] = []
    foot_points: List[Tuple[float, float]] = []
    if not label_path.exists():
        return player_boxes, foot_points

    raw_feet: List[List[float]] = []
    for raw in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = raw.strip().split()
        if len(parts) < 5:
            continue
        cls_id = int(float(parts[0]))
        coords = [float(v) for v in parts[1:]]
        if len(coords) == 4:
            xc, yc, bw, bh = coords
            x1, y1 = (xc - bw / 2.0) * img_w, (yc - bh / 2.0) * img_h
            x2, y2 = (xc + bw / 2.0) * img_w, (yc + bh / 2.0) * img_h
        else:
            xs, ys = coords[0::2], coords[1::2]
            x1, y1, x2, y2 = min(xs) * img_w, min(ys) * img_h, max(xs) * img_w, max(ys) * img_h

        if cls_id == 0:
            player_boxes.append([x1, y1, x2, y2])
        elif cls_id == 1:
            raw_feet.append([x1, y1, x2, y2])

    # Ghép điểm chân GT cho từng player (ưu tiên box foot_contact nếu có, không thì đáy giữa player)
    for pb in player_boxes:
        px1, py1, px2, py2 = pb
        fx, fy = (px1 + px2) / 2.0, py2
        for fb in raw_feet:
            fcx = (fb[0] + fb[2]) / 2.0
            fcy = (fb[1] + fb[3]) / 2.0
            if (px1 - 15 <= fcx <= px2 + 15) and (py1 <= fcy <= py2 + 25):
                fx, fy = fcx, fb[3]
                break
        foot_points.append((fx, fy))

    return player_boxes, foot_points


def compute_ap50(records: List[Tuple[float, int]], total_gt: int) -> float:
    """Tính Average Precision tại IoU=0.50 (mAP@0.5 cho class player)."""
    if total_gt == 0 or not records:
        return 0.0
    records.sort(key=lambda r: r[0], reverse=True)
    tp = np.cumsum([r[1] for r in records]).astype(np.float64)
    fp = np.cumsum([1 - r[1] for r in records]).astype(np.float64)
    recalls = tp / float(total_gt)
    precisions = tp / np.maximum(tp + fp, 1e-6)

    # 11-point / area-under-envelope AP
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1])) * 100.0


class YOLOSOTADetector:
    """Adapter cho model YOLO / RT-DETR (.pt) của Gia Phúc (Người 3A)."""

    def __init__(self, weights_path: str, conf: float = 0.35, max_players: int = 1, near_y: float = 0.40) -> None:
        from ultralytics import YOLO
        self.model = YOLO(weights_path)
        self.conf = conf
        self.max_players = max_players
        self.near_y = near_y

    def predict(self, frame: np.ndarray) -> List[Dict]:
        h, _ = frame.shape[:2]
        res = self.model.predict(frame, conf=self.conf, verbose=False)[0]
        out = []
        if res.boxes is not None:
            for box in res.boxes:
                cls_id = int(box.cls[0].item())
                if cls_id != 0:
                    continue
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                if (y2 / h) < self.near_y:
                    continue
                sc = float(box.conf[0].item())
                out.append(
                    {
                        "bbox": [x1, y1, x2, y2],
                        "foot_point": ((x1 + x2) / 2.0, y2),
                        "score": round(sc, 3),
                    }
                )
        out.sort(key=lambda d: d["score"], reverse=True)
        return out[: self.max_players]


def evaluate_detector(
    name: str,
    detector,
    img_paths: List[Path],
    lbl_dir: Path,
    H: np.ndarray,
    near_y_filter: float = 0.40,
) -> Dict:
    """Chạy 1 detector trên toàn bộ tập Test và tính FPS, Detection Rate, mAP@0.5, Foot-Ground Error (cm)."""
    total_time = 0.0
    frames_with_gt = 0
    frames_detected = 0
    total_gt = 0
    ap_records: List[Tuple[float, int]] = []
    foot_errors_cm: List[float] = []

    for img_path in img_paths:
        frame = cv2.imread(str(img_path))
        if frame is None:
            continue
        h, w = frame.shape[:2]

        gt_boxes, gt_feet = load_gt_for_image(lbl_dir / f"{img_path.stem}.txt", w, h)
        # Chỉ giữ GT nằm ở nửa sân gần đang xét
        near_gt = [
            (b, f) for b, f in zip(gt_boxes, gt_feet) if (b[3] / h) >= near_y_filter
        ]
        gt_boxes_near = [x[0] for x in near_gt]
        gt_feet_near = [x[1] for x in near_gt]

        t0 = time.perf_counter()
        preds = detector.predict(frame)
        total_time += time.perf_counter() - t0

        if gt_boxes_near:
            frames_with_gt += 1
            total_gt += len(gt_boxes_near)
            if len(preds) > 0:
                frames_detected += 1

        matched_gt = set()
        for pred in sorted(preds, key=lambda d: d.get("score", 1.0), reverse=True):
            pbox = pred["bbox"]
            pfoot = pred["foot_point"]
            score = float(pred.get("score", 1.0))

            best_iou = 0.0
            best_idx = -1
            for gi, gbox in enumerate(gt_boxes_near):
                if gi in matched_gt:
                    continue
                iou = compute_iou(pbox, gbox)
                if iou > best_iou:
                    best_iou = iou
                    best_idx = gi

            if best_iou >= 0.50 and best_idx >= 0:
                matched_gt.add(best_idx)
                ap_records.append((score, 1))
                # Tính Foot-Ground Error (cm) trên sân 2D thật
                p2d = project_point_2d(pfoot, H)
                g2d = project_point_2d(gt_feet_near[best_idx], H)
                err_cm = float(np.linalg.norm(p2d - g2d) * 100.0)
                foot_errors_cm.append(err_cm)
            else:
                ap_records.append((score, 0))

    avg_fps = len(img_paths) / max(total_time, 1e-6)
    det_rate = (frames_detected / max(1, frames_with_gt)) * 100.0
    map50 = compute_ap50(ap_records, total_gt)
    mean_err = float(np.mean(foot_errors_cm)) if foot_errors_cm else float("nan")
    med_err = float(np.median(foot_errors_cm)) if foot_errors_cm else float("nan")

    return {
        "Model": name,
        "FPS": round(avg_fps, 2),
        "Detection_Rate_%": round(det_rate, 2),
        "mAP@0.5_%": round(map50, 2),
        "Foot_Error_Mean_cm": round(mean_err, 2) if not np.isnan(mean_err) else None,
        "Foot_Error_Median_cm": round(med_err, 2) if not np.isnan(med_err) else None,
        "Matched_Samples": len(foot_errors_cm),
    }


def save_outputs(results: List[Dict], out_dir: Path, history_path: Optional[str]) -> None:
    """Xuất CSV, bảng Markdown và biểu đồ PNG sẵn sàng đưa vào báo cáo 10 trang."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. CSV
    csv_path = out_dir / "benchmark_table.csv"
    fieldnames = [
        "Model",
        "FPS",
        "Detection_Rate_%",
        "mAP@0.5_%",
        "Foot_Error_Mean_cm",
        "Foot_Error_Median_cm",
        "Matched_Samples",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(results)

    # 2. Markdown Table
    md_lines = [
        "| Model | FPS | Detection Rate (%) | mAP@0.5 (%) | Foot-Ground Error Mean (cm) | Foot-Ground Error Median (cm) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        em = f"{r['Foot_Error_Mean_cm']:.2f}" if r["Foot_Error_Mean_cm"] is not None else "N/A"
        emed = f"{r['Foot_Error_Median_cm']:.2f}" if r["Foot_Error_Median_cm"] is not None else "N/A"
        md_lines.append(
            f"| {r['Model']} | {r['FPS']:.2f} | {r['Detection_Rate_%']:.2f}% | {r['mAP@0.5_%']:.2f}% | {em} | {emed} |"
        )
    md_text = "\n".join(md_lines)
    (out_dir / "benchmark_table.md").write_text(md_text, encoding="utf-8")
    print("\n=== BẢNG BENCHMARK TỔNG HỢP ===\n" + md_text)

    # 3. Biểu đồ 3 chỉ số (FPS, mAP@0.5, Foot-Ground Error cm)
    models = [r["Model"] for r in results]
    fps_vals = [r["FPS"] for r in results]
    map_vals = [r["mAP@0.5_%"] for r in results]
    err_vals = [r["Foot_Error_Mean_cm"] if r["Foot_Error_Mean_cm"] is not None else 0.0 for r in results]

    colors = ["#64748b", "#2563eb", "#16a34a", "#ea580c"][: len(models)]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), dpi=160)

    for ax, vals, title, ylabel in [
        (axes[0], fps_vals, "Tốc độ xử lý (FPS) — Cao hơn tốt hơn", "FPS"),
        (axes[1], map_vals, "Độ chính xác (mAP@0.5) — Cao hơn tốt hơn", "mAP@0.5 (%)"),
        (axes[2], err_vals, "Sai số bàn chân 2D (cm) — Thấp hơn tốt hơn", "Foot-Ground Error (cm)"),
    ]:
        bars = ax.bar(models, vals, color=colors, width=0.55)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_ylabel(ylabel, fontsize=9)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.tick_params(axis="x", labelsize=8, rotation=10)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + max(vals + [1.0]) * 0.02,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )

    plt.tight_layout()
    chart_path = out_dir / "benchmark_chart.png"
    plt.savefig(chart_path, bbox_inches="tight")
    plt.close(fig)
    print(f"\nĐã xuất biểu đồ benchmark: {chart_path.resolve()}")

    # 4. Vẽ biểu đồ Training Loss Curve nếu có training_history.json
    if history_path and Path(history_path).exists():
        hist = json.loads(Path(history_path).read_text(encoding="utf-8"))
        epochs = [h["epoch"] for h in hist]
        tr_l = [h["train_loss"] for h in hist]
        va_l = [h["val_loss"] for h in hist]
        fig2, ax2 = plt.subplots(figsize=(6.5, 4.0), dpi=160)
        ax2.plot(epochs, tr_l, label="Train Loss (Focal + SmoothL1)", marker="o", linewidth=2)
        ax2.plot(epochs, va_l, label="Val Loss", marker="s", linewidth=2)
        ax2.set_title("Quá trình hội tụ MobileNetV3-SSDLite + Focal Loss", fontweight="bold")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("Loss")
        ax2.grid(True, linestyle="--", alpha=0.4)
        ax2.legend()
        plt.tight_layout()
        loss_path = out_dir / "training_loss_curve.png"
        plt.savefig(loss_path, bbox_inches="tight")
        plt.close(fig2)
        print(f"Đã xuất biểu đồ Loss: {loss_path.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Chấm điểm Benchmark chung (FPS, mAP@0.5, Foot-Ground Error cm).")
    parser.add_argument("--test-dir", required=True, help="Thư mục tập Test (chứa ảnh + .txt hoặc images/ + labels/)")
    parser.add_argument("--output", default="eval_out", help="Thư mục lưu bảng & biểu đồ kết quả")
    parser.add_argument("--homography", default=None, help="Đường dẫn ma trận H (.npy hoặc .json) từ Người 1")
    parser.add_argument("--court-corners", default=None, help='4 góc sân pixel "x1,y1;x2,y2;x3,y3;x4,y4" (TL;TR;BR;BL)')
    parser.add_argument("--doubles", action="store_true", help="Bật nếu đo trên sân đôi (6.10m thay vì 5.18m)")
    parser.add_argument("--mobilenet-weights", default=None, help="File mobilenet_ssd_focal_best.pth đã train ở Bước 4")
    parser.add_argument("--yolo-weights", default=None, help="File weights .pt của Gia Phúc (nếu muốn chấm chung)")
    parser.add_argument("--custom-model", default=None, help="Import model tùy chỉnh dạng module:ClassName có hàm predict(frame)")
    parser.add_argument("--history", default=None, help="File training_history.json để vẽ kèm biểu đồ Loss")
    parser.add_argument("--device", default="cpu", help="Thiết bị đo FPS (mặc định cpu cho đúng bài toán chạy nhẹ)")
    args = parser.parse_args()

    test_root = Path(args.test_dir)
    img_dir = test_root / "images" if (test_root / "images").exists() else test_root
    lbl_dir = test_root / "labels" if (test_root / "labels").exists() else test_root
    img_paths = sorted([p for p in img_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    if not img_paths:
        raise FileNotFoundError(f"Không tìm thấy ảnh test trong {img_dir}")

    sample_img = cv2.imread(str(img_paths[0]))
    H, h_note = load_or_build_homography(
        args.homography, args.court_corners, sample_img.shape[1], sample_img.shape[0], args.doubles
    )
    print(f"Tập Test: {len(img_paths)} ảnh | Homography: {h_note}")

    results: List[Dict] = []

    # 1. Baseline Truyền Thống (MOG2 + Farneback)
    from baseline_motion import MotionBaselineDetector
    print("[1] Đang chấm Baseline (MOG2 + Farneback)...")
    results.append(
        evaluate_detector("Baseline (MOG2+Flow)", MotionBaselineDetector(), img_paths, lbl_dir, H)
    )

    # 2. MobileNet-SSD + Focal Loss (Người 2)
    if args.mobilenet_weights:
        from train_mobilenet_ssd import MobileNetSSDFocalDetector
        print("[2] Đang chấm MobileNet-SSD + Focal Loss...")
        mb_det = MobileNetSSDFocalDetector(args.mobilenet_weights, device=args.device)
        results.append(evaluate_detector("MobileNet-SSD+Focal", mb_det, img_paths, lbl_dir, H))

    # 3. Model SOTA của Gia Phúc (nếu có)
    if args.yolo_weights:
        print("[3] Đang chấm SOTA Model (.pt)...")
        yolo_det = YOLOSOTADetector(args.yolo_weights)
        results.append(evaluate_detector("SOTA (Gia Phuc)", yolo_det, img_paths, lbl_dir, H))

    if args.custom_model:
        mod_name, cls_name = args.custom_model.split(":")
        mod = importlib.import_module(mod_name)
        custom_det = getattr(mod, cls_name)()
        results.append(evaluate_detector(cls_name, custom_det, img_paths, lbl_dir, H))

    save_outputs(results, Path(args.output), args.history)


if __name__ == "__main__":
    main()