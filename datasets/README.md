# Datasets Datasheet — Badminton Heatmap Analytics

Thư mục này lưu trữ **thông số chi tiết (Datasheet)** của toàn bộ các bộ dữ liệu được nhóm sử dụng để huấn luyện **100% từ đầu (`weights=None`)** cho hệ thống phân tích bản đồ nhiệt VĐV cầu lông, kèm dữ liệu quỹ đạo CSV dùng để huấn luyện trực tiếp **World Model**.

> **Tải trọn bộ dữ liệu huấn luyện (Google Drive — bản đầy đủ nhóm đã sử dụng):**  
> https://drive.google.com/drive/folders/1TPd3guVYCrYlIZenDEz0GJeS67G3oM5j?usp=sharing
>
> **Lưu ý về dung lượng GitHub:** Các bộ dữ liệu ảnh gốc có tổng dung lượng hơn **430 MB** (~8.500 ảnh `.jpg`), vượt chuẩn lưu trữ gọn của Git nên không đẩy trực tiếp ảnh thô lên repository. Toàn bộ metadata, phân chia tập `train/valid/test` và cấu trúc nhãn được ghi đầy đủ trong [dataset_summary.json](./dataset_summary.json), còn dữ liệu chuỗi tọa độ CSV gọn nhẹ (~118 KB) được đính kèm sẵn trong `world_model_tracks/`.

---

## 1. Tổng hợp các bộ dữ liệu huấn luyện

| # | Tên bộ dữ liệu | Định dạng nhãn | Quy mô (Train / Val / Test) | Dung lượng gốc | Mô hình sử dụng |
|---|---|---|---|---|---|
| 1 | **Badminton Player.v4i.coco** ([Roboflow](https://universe.roboflow.com/badminton-movement-and-pose-estimation/badminton-player-myqdd)) | COCO BBox + **17 Keypoints** (`left-ankle`, `right-ankle`) | **6.975 ảnh** (5.824 / 753 / 398) · 7.993 nhãn | 387.6 MB | `MobileNet-SSD + Focal`, trích crop cho `TinyUNet v2` |
| 2 | **badminton-player-foot.v1i.coco-segmentation** ([Roboflow](https://universe.roboflow.com/phuc-tran-le-hoang/badminton-player-foot)) | COCO Segmentation (`player`, `foot_contact`, `badminton-player-foot`) | **1.597 ảnh** (1.500 / 32 / 65) · 5.550 nhãn | 39.2 MB | Huấn luyện & đánh giá vùng tiếp đất bàn chân |
| 3 | **feet_crops_v2** | Ảnh cắt vùng người chơi + nhãn 2 kênh bàn chân (L/R) | Trích từ tập COCO Keypoints | 7.5 MB | `TinyUNet v2` (`weights/feet_mini_unet_v2.pth`) |
| 4 | **world_model_tracks** *(có sẵn trong repo)* | CSV tọa độ sân 2D BWF `610 × 670 cm` (30 FPS) | 3 file quỹ đạo thi đấu thực tế | ~0.12 MB | `TinyMLP v2` (`weights/world_model_mlp.pth`) |

---

## 2. Chi tiết từng bộ dữ liệu

### 2.1. `Badminton Player.v4i.coco` (Phát hiện VĐV & Keypoint bàn chân)
- **Nguồn tải chính thức (Roboflow Universe — CC BY 4.0):** https://universe.roboflow.com/badminton-movement-and-pose-estimation/badminton-player-myqdd
- **Mục đích:** Huấn luyện bộ phát hiện người chơi (`MobileNet-SSD + Focal Loss`) và trích xuất nhãn 2 điểm mắt cá chân (`left-ankle`, `right-ankle`) cho mô hình bắt bàn chân `TinyUNet v2`.
- **Các lớp (8 lớp tư thế cầu lông):** `playing`, `BackHand`, `ForeHand`, `Lift`, `NetShot`, `ReadyPosition`, `Service`, `Smash` (khi huấn luyện phát hiện VĐV được gộp về 1 lớp `player`).
- **17 Keypoints chuẩn COCO:** `right-shoulder`, `left-shoulder`, `left-hip`, `right-hip`, `left-elbow`, `left-wrist`, `nose`, `right-elbow`, `right-wrist`, `right-knee`, `right-ankle`, `left-knee`, `left-ankle`, `left-eye`, `left-ear`, `right-eye`, `right-ear`.

### 2.2. `badminton-player-foot.v1i.coco-segmentation` (Phân đoạn vùng tiếp đất)
- **Nguồn tải chính thức (Roboflow Universe):** https://universe.roboflow.com/phuc-tran-le-hoang/badminton-player-foot
- **Mục đích:** Cung cấp thêm mặt nạ vùng người chơi (`player`) và điểm chạm sàn (`foot_contact`) để kiểm chứng độ chính xác phép chiếu điểm chân.
- **Phân chia:** `train`: 1.500 ảnh (5.340 nhãn) · `valid`: 32 ảnh (72 nhãn) · `test`: 65 ảnh (138 nhãn).

### 2.3. `feet_crops_v2` (Tập cắt ảnh người cho `TinyUNet v2`)
- **Mục đích:** Từ khung bao VĐV trong `Badminton Player.v4i.coco`, hệ thống cắt vùng ảnh chứa người chơi và tạo cặp bản đồ nhiệt Gaussian 2 kênh tương ứng với `left-ankle` và `right-ankle` để huấn luyện mạng `TinyUNet v2` (trọng lượng chỉ **3.10 MB**).

### 2.4. `world_model_tracks/` (Dữ liệu quỹ đạo cho `TinyMLP v2` — đính kèm sẵn)
Các file CSV nằm trực tiếp trong `datasets/world_model_tracks/`:
- `track_1225_full_2min.csv` — Quỹ đạo thi đấu đơn 2 phút (30 FPS) trên sân BWF 610 × 670 cm.
- `combined_v2_track.csv` & `track_4_auto.csv` — Quỹ đạo thi đấu bổ sung dùng cho huấn luyện tự giám sát (self-supervised) dự đoán vận tốc bước tiếp theo từ 5 bước lịch sử `(x, y, vx, vy)`.

---

## 3. Cấu trúc thư mục khi tải dữ liệu ảnh gốc về để huấn luyện lại

```text
datasets/
├── README.md
├── dataset_summary.json
├── world_model_tracks/                 # Đã có sẵn trong repo
│   ├── track_1225_full_2min.csv
│   ├── combined_v2_track.csv
│   └── track_4_auto.csv
└── raw/                                # Đặt dữ liệu ảnh tải từ Roboflow/Drive vào đây (gitignored)
    ├── Badminton Player.v4i.coco/
    ├── badminton-player-foot.v1i.coco-segmentation/
    └── feet_crops_v2/
```
