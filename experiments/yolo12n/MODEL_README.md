# HỒ SƠ THỰC NGHIỆM MÔ HÌNH YOLOv12n (`yolo12n`)

- **Phân nhóm thực nghiệm:** Mở rộng (so sánh thêm)
- **Trạng thái thực hiện:** Hoàn tất (`50/50` epochs) — Ngày ghi nhận: `2026-12-01`
- **Trọng số khởi tạo (Transfer Learning):** `pretrained/yolo12n.pt`

---

## 1. Thông số Kiến trúc và Cấu hình Huấn luyện

| Hạng mục | Giá trị thực nghiệm |
|---|---|
| Kiến trúc mô hình | `YOLOv12n` (`nc = 1`, lớp `License_Plate`) |
| Tổng số tham số (Parameters) | `2,583,091` (sau khi gộp lớp suy luận *fused*: `2,571,627`) |
| Độ phức tạp tính toán | `7.4 GFLOPs` (ở độ phân giải `640 × 640`) |
| Dung lượng tệp trọng số `best.pt` | `5.29 MB` |
| Cấu hình huấn luyện | `imgsz=640`, `batch=16`, `seed=0`, `amp=True` |
| Thuật toán tối ưu | `AdamW (auto, lr=0.002)` (`close_mosaic=10`, `patience=15`) |
| Chu kỳ đạt đỉnh kiểm định (Best Epoch) | Epoch `50` / `50` |
| Tổng thời gian huấn luyện trên GPU | `5,173.9 giây` (`86.23 phút`) |

## 2. Diễn biến Hội tụ trong Quá trình Huấn luyện

| Epoch | Thời gian tích lũy (s) | Train Box | Train Cls | Train DFL | Val Box | Val Cls | Val DFL | Val Precision | Val Recall | Val mAP@0.5 | Val mAP@0.5:0.95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 201.0 | 1.3151 | 1.0599 | 1.1871 | 1.3353 | 0.9927 | 1.2703 | 0.8540 | 0.8419 | 0.8510 | 0.5258 |
| 10 | 1140.0 | 1.1691 | 0.6129 | 1.1227 | 1.2016 | 0.5618 | 1.1338 | 0.9668 | 0.9035 | 0.9390 | 0.6262 |
| 20 | 2149.5 | 1.1139 | 0.5372 | 1.0791 | 1.1378 | 0.4915 | 1.0825 | 0.9815 | 0.9312 | 0.9587 | 0.6555 |
| 30 | 3148.5 | 1.0780 | 0.4920 | 1.0616 | 1.0832 | 0.4307 | 1.0546 | 0.9826 | 0.9376 | 0.9618 | 0.6760 |
| 40 | 4150.6 | 1.0328 | 0.4504 | 1.0343 | 1.0615 | 0.3985 | 1.0391 | 0.9914 | 0.9405 | 0.9668 | 0.6875 |
| 41 (tắt Mosaic) | 4264.7 | 1.0231 | 0.4016 | 1.0428 | 1.0642 | 0.4063 | 1.0420 | 0.9849 | 0.9449 | 0.9645 | 0.6815 |
| 50 (Best & Final) | 5173.9 | 0.9703 | 0.3620 | 1.0213 | 1.0528 | 0.3884 | 1.0354 | 0.9872 | 0.9485 | 0.9664 | 0.6875 |

---

## 3. Kết quả Đánh giá Định lượng (`best.pt`)

| Tập dữ liệu | Số ảnh | Số đối tượng (GT) | Precision | Recall | F1-Score | mAP@0.5 | mAP@0.5:0.95 | Mean IoU | Suy luận thuần (ms/ảnh) | Tổng xử lý (ms/ảnh) | Tốc độ (FPS thuần / tổng) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Validation** (`valid`) | 2,048 | 2,195 | 0.9864 | 0.9476 | 0.9666 | 0.9658 | 0.6878 | — | 3.48 | 5.07 | 287.7 / 197.3 |
| **Test độc lập** (`test`) | **1,020** | **1,085** | **0.9866** | **0.9512** | **0.9686** | **0.9670** | **0.6946** | **0.8528** | **3.47** | **6.14** | **288.4 / 163.0** |

### Phân tích chi tiết trên Tập Kiểm thử Độc lập (`1,020` ảnh, `1,085` biển số, ngưỡng khớp `IoU >= 0.5`)
- **Tại ngưỡng tin cậy tối ưu F1 (`conf = 0.288`):** Dương tính thật `TP = 1029`, Dương tính giả `FP = 13`, Âm tính giả `FN = 56`. Độ trùng khớp trung bình `Mean IoU = 0.8528` (trung vị `Median IoU = 0.8698`).
- **Tại ngưỡng tin cậy mặc định (`conf = 0.250`):** `TP = 1030`, `FP = 15`, `FN = 55`.
- **Nhận xét khả năng khái quát hóa:** Độ chênh lệch `mAP@0.5:0.95` giữa tập Test và tập Validation đạt `+0.0068`, cho thấy mô hình duy trì độ ổn định trên dữ liệu chưa từng xuất hiện trong quá trình huấn luyện và không bị quá khớp (*overfitting*).

---

## 4. Biểu đồ Hội tụ Huấn luyện (`Training Loss`) và Đường cong Đánh giá (`Test Curves`)

### 4.1. Đồ thị hội tụ hàm mất mát và độ chính xác (`03_training_charts/results.png`)

![YOLOv12n Training & Validation Loss](03_training_charts/results.png)

### 4.2. Các đường cong đánh giá trên tập Test độc lập (`06_test_evaluation/curves/`)

| Precision–Recall (`BoxPR_curve`) | F1–Confidence (`BoxF1_curve`) |
| :---: | :---: |
| ![YOLOv12n BoxPR](06_test_evaluation/curves/BoxPR_curve.png) | ![YOLOv12n BoxF1](06_test_evaluation/curves/BoxF1_curve.png) |

| Precision–Confidence (`BoxP_curve`) | Recall–Confidence (`BoxR_curve`) |
| :---: | :---: |
| ![YOLOv12n BoxP](06_test_evaluation/curves/BoxP_curve.png) | ![YOLOv12n BoxR](06_test_evaluation/curves/BoxR_curve.png) |

### 4.3. Ma trận nhầm lẫn trên tập Test độc lập (`06_test_evaluation/confusion_matrix/`)

| Ma trận nhầm lẫn (`confusion_matrix`) | Ma trận nhầm lẫn chuẩn hóa (`confusion_matrix_normalized`) |
| :---: | :---: |
| ![YOLOv12n Confusion Matrix](06_test_evaluation/confusion_matrix/confusion_matrix.png) | ![YOLOv12n Confusion Matrix Normalized](06_test_evaluation/confusion_matrix/confusion_matrix_normalized.png) |

---

## 5. Danh mục Dữ liệu Minh chứng trong Thư mục Thực nghiệm

- `01_weights/`: Tệp trọng số tốt nhất (`best.pt`) và trọng số chu kỳ cuối (`last.pt`).
- `02_logs_and_config/`: Tệp cấu hình huấn luyện (`args.yaml`), nhật ký số liệu theo từng chu kỳ (`results.csv`) và bản tổng hợp chỉ số định lượng (`metrics_summary.json`).
- `03_training_charts/`: Đồ thị hội tụ hàm mất mát và các độ đo qua 50 chu kỳ (`results.png`), biểu đồ thống kê phân bố nhãn (`labels.jpg`).
- `04_training_batches/`: Ảnh trực quan các lô dữ liệu huấn luyện có áp dụng tăng cường Mosaic và giai đoạn tắt Mosaic (`train_batch*.jpg`).
- `05_val_evaluation/`: Đường cong đánh giá (`curves/`), ma trận nhầm lẫn (`confusion_matrix/`) và ảnh đối chiếu nhãn thực tế với dự đoán (`predictions/`) trên tập Validation.
- `06_test_evaluation/`: Đường cong đánh giá (`curves/`), ma trận nhầm lẫn (`confusion_matrix/`) và ảnh đối chiếu nhãn thực tế với dự đoán (`predictions/`) trên tập Test độc lập.
