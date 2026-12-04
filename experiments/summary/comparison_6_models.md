# TỔNG HỢP KẾT QUẢ THỰC NGHIỆM ĐỐI CHỨNG 6 MÔ HÌNH YOLO — GIAI ĐOẠN 1

- **Thời điểm xuất dữ liệu:** `2026-12-04 22:27:00`
- **Điều kiện đối chứng cố định:** Cùng tập dữ liệu (`7,057` Train / `2,048` Val / `1,020` Test), `imgsz = 640`, `epochs = 50`, `optimizer = AdamW (auto)`, `seed = 0`, `amp = True`, kích thước lô danh định `nbs = 64` trên cùng phần cứng `NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM)`.

---

## Bảng 1. Độ phức tạp kiến trúc và chi phí huấn luyện

| TT | Mô hình | Phân nhóm | Batch | Tham số (M) | GFLOPs | Dung lượng `best.pt` (MB) | Best Epoch | Thời gian huấn luyện (phút) |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | **YOLOv8s** | Chính (GĐ1) | 12 | 11.14 | 28.4 | 21.46 | 48/50 | 101.80 |
| 2 | **YOLOv8n** | Chính (GĐ1) | 16 | 3.14 | 8.6 | 6.19 | 47/50 | 57.52 |
| 3 | **YOLOv11s** | Chính (GĐ1) | 12 | 9.43 | 21.4 | 18.28 | 50/50 | 98.72 |
| 4 | **YOLOv11n** | Chính (GĐ1) | 16 | 2.60 | 6.4 | 5.24 | 48/50 | 60.03 |
| 5 | **YOLOv12n** | Mở rộng (so sánh thêm) | 16 | 2.58 | 7.4 | 5.29 | 50/50 | 86.23 |
| 6 | **YOLOv12s** | Mở rộng (so sánh thêm) | 8 | 9.25 | 23.2 | 18.04 | 50/50 | 154.78 |

## Bảng 2. Đối chiếu độ chính xác trên tập Validation (`2,048` ảnh) và tập Test độc lập (`1,020` ảnh)

| TT | Mô hình | Val mAP@0.5 | Val mAP@0.5:0.95 | Test Precision | Test Recall | Test F1-Score | Test mAP@0.5 | Test mAP@0.5:0.95 | Chênh lệch Test - Val (mAP@0.5:0.95) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **YOLOv8s** | 0.9677 | 0.6928 | 0.9884 | 0.9419 | 0.9646 | **0.9661** | **0.6957** | `+0.0029` |
| 2 | **YOLOv8n** | 0.9639 | 0.6882 | 0.9865 | 0.9450 | 0.9653 | **0.9591** | **0.6890** | `+0.0008` |
| 3 | **YOLOv11s** | 0.9666 | 0.6878 | 0.9848 | 0.9540 | 0.9691 | **0.9684** | **0.6969** | `+0.0090` |
| 4 | **YOLOv11n** | 0.9644 | 0.6886 | 0.9931 | 0.9438 | 0.9678 | **0.9641** | **0.6906** | `+0.0019` |
| 5 | **YOLOv12n** | 0.9658 | 0.6878 | 0.9866 | 0.9512 | 0.9686 | **0.9670** | **0.6946** | `+0.0068` |
| 6 | **YOLOv12s** | 0.9645 | 0.6864 | 0.9884 | 0.9411 | 0.9642 | **0.9670** | **0.6960** | `+0.0096` |

## Bảng 3. Thống kê TP / FP / FN, độ trùng khớp IoU và tốc độ xử lý trên tập Test độc lập (`1,085` biển số)

| TT | Mô hình | Ngưỡng `conf` tối ưu | TP | FP | FN | Mean IoU | Median IoU | Suy luận thuần (ms/ảnh) | Tổng xử lý (ms/ảnh) | FPS (Thuần / Tổng) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **YOLOv8s** | 0.470 | 1026 | 11 | 59 | 0.8561 | 0.8739 | 5.58 | 7.16 | 179.2 / 139.6 |
| 2 | **YOLOv8n** | 0.329 | 1024 | 17 | 61 | 0.8536 | 0.8732 | 2.56 | 4.45 | 390.6 / 224.7 |
| 3 | **YOLOv11s** | 0.316 | 1032 | 13 | 53 | 0.8558 | 0.8736 | 5.45 | 6.88 | 183.4 / 145.4 |
| 4 | **YOLOv11n** | 0.466 | 1023 | 7 | 62 | 0.8546 | 0.8729 | 2.58 | 4.22 | 387.8 / 237.0 |
| 5 | **YOLOv12n** | 0.288 | 1029 | 13 | 56 | 0.8528 | 0.8698 | 3.47 | 6.14 | 288.4 / 163.0 |
| 6 | **YOLOv12s** | 0.387 | 1023 | 11 | 62 | 0.8554 | 0.8717 | 6.91 | 8.32 | 144.6 / 120.2 |

---
*Ghi chú: Dữ liệu gốc phục vụ xử lý bảng biểu lưu tại `experiments/summary/comparison_6_models.csv`; hồ sơ chi tiết của từng mô hình lưu tại `experiments/<model_key>/MODEL_README.md`.*
