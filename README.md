# Badminton Player Activity Heatmap Analytics

Hệ thống phân tích bản đồ nhiệt hoạt động của vận động viên cầu lông trên mặt phẳng sân 2D chuẩn **BWF (`610 × 670 cm`)** từ video thi đấu, xây dựng **100% tự huấn luyện từ đầu (`weights=None`)** — không sử dụng các mô hình dựng sẵn như YOLO, MediaPipe, OpenPose hay Detectron2 .

---

## 1. Kiến trúc hệ thống (4 mô-đun tích hợp)

| Mô-đun | File chính / Trọng số | Chức năng |
|---|---|---|
| **1. Hiệu chuẩn 4 góc sân & Homography** | `court_calibration.py`, `player_foot_tracking/core/court_auto_calib.py` | Tự động bắt 4 góc nửa sân gần (hoặc click tay 4 góc), tính ma trận Homography `H (3×3)` sang sân BWF `610 × 670 cm` và tự ngắt cảnh cận mặt (`NO_COURT Auto-Cut`). |
| **2. Phát hiện VĐV & 2 bàn chân** | `weights/mobilenet_ssd_focal_best.pth` (**8.77 MB**)<br>`weights/feet_mini_unet_v2.pth` (**3.10 MB**) | `MobileNet-SSD + Focal Loss` phát hiện VĐV; `TinyUNet v2` bắt tọa độ bàn chân trái/phải `(xL, yL), (xR, yR)` để chiếu đúng điểm chạm sàn thay vì đáy khung bao. |
| **3. Lọc sân, Airborne Gate & World Model** | `player_foot_tracking/core/single_half_tracker.py`<br>`player_foot_tracking/core/world_model.py`<br>`weights/world_model_mlp.pth` (**25.5 KB**) | Thiết kế `Adapter/Wrapper` độc lập mô hình; lọc ROI Polygon + biên BWF + lọc 2 ngưỡng tin cậy; **Airborne Gate** chống trôi về lưới khi bật nhảy đập cầu; **Kalman 2D + World Model** (Optical Flow + TinyMLP v2 + PhysicsBWF + Cubic Hermite Spline) bù mất dấu khi che khuất. |
| **4. Bản đồ nhiệt & Phân tích chiến thuật** | `heatmap_engine.py`, `app.py` | Sinh bản đồ nhiệt KDE (`log1p`), bản đồ vận tốc Nadaraya-Watson (`m/s`), thống kê 6 ô chiến thuật (`Z1–Z6`) và xuất video đối chiếu 720p. |

---

## 2. Cấu trúc thư mục

```text
badminton-heatmap-analytics/
├── app.py                        # Ứng dụng Desktop (Tkinter) chạy trực tiếp 4 mô-đun & xuất video 720p
├── run_demo.py                   # Lệnh chạy nhanh toàn bộ pipeline qua dòng lệnh (CLI)
├── court_calibration.py          # Hiệu chuẩn sân cầu lông BWF & ma trận Homography
├── heatmap_engine.py             # Động cơ sinh KDE Heatmap, Velocity Map & 6 ô chiến thuật
├── baseline_motion.py            # Baseline MOG2 để so sánh
├── evaluate.py                   # Script đánh giá và xuất bảng số liệu đối chứng
├── requirements.txt              # Danh sách thư viện Python cần cài đặt
├── datasets/                     # Datasheet các bộ dữ liệu train + CSV quỹ đạo World Model
│   ├── README.md
│   ├── dataset_summary.json
│   └── world_model_tracks/
├── player_foot_tracking/         # Mã nguồn core: adapters, court_auto_calib, feet_estimator, tracker, world_model
├── weights/                      # Trọng số tự huấn luyện (~11.9 MB tổng cộng)
│   ├── mobilenet_ssd_focal_best.pth
│   ├── feet_mini_unet_v2.pth
│   └── world_model_mlp.pth
├── results/                      # Dữ liệu mẫu, file thống kê 6 ô & các biểu đồ thực nghiệm
└── docs/                         # Tài liệu báo cáo và số liệu Airborne Gate
```

---

## 3. Cài đặt môi trường

Yêu cầu **Python 3.10+** (khuyến nghị tạo môi trường ảo `venv`):

```bash
git clone https://github.com/GiPhuv/badminton-heatmap-analytics.git
cd badminton-heatmap-analytics

python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

---

## 4. Hướng dẫn chạy nhanh

### Cách 1: Mở ứng dụng Desktop trực quan (`app.py`)
```bash
python app.py
```
- Chọn video `.mp4 / .mov / .avi`, bấm **Auto 4 góc sân** (hoặc **Click tay 4 góc**), sau đó xem tracking + bản đồ nhiệt trực tiếp và bấm **Xuất Video 720p** hoặc **Lưu ảnh Heatmap**.

### Cách 2: Chạy bằng dòng lệnh (`run_demo.py`)
```bash
python run_demo.py --video path/to/match.mp4 --max-seconds 115 --out-video demo_output.mp4 --out-csv track_output.csv
```

### Cách 3: Chạy đánh giá đối chứng (`evaluate.py`)
```bash
python evaluate.py
```

---

## 5. Dữ liệu huấn luyện & Kết quả chính

Chi tiết toàn bộ các bộ dữ liệu (`Badminton Player.v4i.coco` 6.975 ảnh 17 keypoints, `badminton-player-foot.v1i.coco-segmentation` 1.597 ảnh, `feet_crops_v2` và quỹ đạo 30 FPS) được mô tả tại [datasets/README.md](./datasets/README.md) — **tải trọn bộ dữ liệu qua [Google Drive](https://drive.google.com/drive/folders/1TPd3guVYCrYlIZenDEz0GJeS67G3oM5j?usp=sharing)**.

- **Chống trôi bật nhảy (Airborne Gate — 5 pha nhảy 3D→2D, 30 FPS):** Giảm **59.4%** sai số trung bình so với chỉ dùng Kalman 2D (`76.32 → 31.02 cm`).
- **Bù mất dấu che khuất (World Model v2 — 3.450 frame thực tế, 30 FPS):**
  - Chế độ Online (`Ensemble: TinyMLP v2 + PhysicsBWF`): ADE **9.8 / 22.1 / 35.0 cm** ở 5 / 10 / 15 frame (vượt cả `TinyMLP v2` và `PhysicsBWF` đơn lẻ).
  - Chế độ Hậu kỳ (`Offline Bridge — Cubic Hermite Spline`): ADE **4.2 / 10.2 / 15.8 cm** (giảm 68%–79% so với giữ nguyên vị trí cũ).
- **Trọng lượng toàn bộ mô hình:** Chỉ **~11.9 MB**, chạy mượt thời gian thực trên cả CPU và GPU.
