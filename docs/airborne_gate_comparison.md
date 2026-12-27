# Đối chứng Trước vs Sau khi bật Airborne Gate (Gửi Người 4 viết Báo cáo)

## 1. Thí nghiệm chuẩn có Ground Truth (5 pha nhảy đập cầu, độ cao 48–70 cm)
| Chế độ | Sai số TB lúc nhảy (cm) | Trôi tối đa về lưới (cm) | RMSE lúc nhảy (cm) | Sai số TB toàn chuỗi (cm) |
| :--- | :---: | :---: | :---: | :---: |
| Raw Homography (No Filter) | 82.62 | 125.14 | 86.67 | 23.08 |
| Before: Airborne Gate OFF (Kalman) | 47.85 | 82.13 | 53.68 | 26.70 |
| After: Airborne Gate ON (Online) | 46.11 | 79.65 | 51.82 | 26.52 |
| After: Airborne Gate ON (Offline Refine) | 46.11 | 79.65 | 51.82 | 26.52 |

## 2. Kiểm chứng trên video thật `1224 (3).mp4` (900 frames · `MobileNet-SSD + feet_mini_unet_v2`)
| Chế độ | Số frame nhảy phát hiện | Bước trôi ngược tối đa/frame (cm) | P95 bước trôi ngược (cm) |
| :--- | :---: | :---: | :---: |
| OFF | 0 | 8.49 | 5.40 |
| ON_online | 22 | 82.76 | 4.77 |
| ON_offline | 22 | 18.25 | 5.32 |
