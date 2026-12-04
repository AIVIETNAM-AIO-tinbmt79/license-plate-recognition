# HỒ SƠ THỰC NGHIỆM MÔ HÌNH YOLOv8n (`yolo8n`)

- **Phân nhóm thực nghiệm:** Chính (GĐ1)
- **Trạng thái thực hiện:** Hoàn tất (`50/50` epochs) — Ngày ghi nhận: `2026-12-02`
- **Trọng số khởi tạo (Transfer Learning):** `pretrained/yolov8n.pt`

---

## 1. Thông số Kiến trúc và Cấu hình Huấn luyện

| Hạng mục | Giá trị thực nghiệm |
|---|---|
| Kiến trúc mô hình | `YOLOv8n` (`nc = 1`, lớp `License_Plate`) |
| Tổng số tham số (Parameters) | `3,138,003` (sau khi gộp lớp suy luận *fused*: `3,132,707`) |
| Độ phức tạp tính toán | `8.6 GFLOPs` (ở độ phân giải `640 × 640`) |
| Dung lượng tệp trọng số `best.pt` | `6.19 MB` |
| Cấu hình huấn luyện | `imgsz=640`, `batch=16`, `seed=0`, `amp=True` |
| Thuật toán tối ưu | `AdamW (auto)` (`close_mosaic=10`, `patience=15`) |
| Chu kỳ đạt đỉnh kiểm định (Best Epoch) | Epoch `47` / `50` |
| Tổng thời gian huấn luyện trên GPU | `3,451.2 giây` (`57.52 phút`) |

## 2. Diễn biến Hội tụ trong Quá trình Huấn luyện

| Epoch | Thời gian tích lũy (s) | Train Box | Train Cls | Train DFL | Val Box | Val Cls | Val DFL | Val Precision | Val Recall | Val mAP@0.5 | Val mAP@0.5:0.95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 95.0 | 1.2809 | 1.1948 | 1.1730 | 1.2706 | 0.9916 | 1.1888 | 0.9285 | 0.8542 | 0.8950 | 0.5580 |
| 10 | 711.8 | 1.1507 | 0.5894 | 1.0907 | 1.1738 | 0.5536 | 1.1188 | 0.9761 | 0.9104 | 0.9487 | 0.6338 |
| 20 | 1392.8 | 1.0977 | 0.5158 | 1.0576 | 1.1067 | 0.4692 | 1.0684 | 0.9789 | 0.9323 | 0.9598 | 0.6666 |
| 30 | 2084.0 | 1.0575 | 0.4710 | 1.0405 | 1.0867 | 0.4216 | 1.0489 | 0.9769 | 0.9444 | 0.9630 | 0.6815 |
| 40 | 2767.4 | 1.0048 | 0.4283 | 1.0204 | 1.0701 | 0.4006 | 1.0418 | 0.9789 | 0.9493 | 0.9670 | 0.6857 |
| 41 (tắt Mosaic) | 2856.5 | 0.9980 | 0.3867 | 1.0288 | 1.0686 | 0.4046 | 1.0400 | 0.9890 | 0.9412 | 0.9654 | 0.6822 |
| 47 (Best) | 3252.5 | 0.9662 | 0.3645 | 1.0153 | 1.0543 | 0.3900 | 1.0382 | 0.9816 | 0.9461 | 0.9653 | 0.6886 |
| 50 (Final) | 3451.2 | 0.9459 | 0.3484 | 1.0079 | 1.0559 | 0.3847 | 1.0355 | 0.9825 | 0.9465 | 0.9664 | 0.6866 |

---

## 3. Kết quả Đánh giá Định lượng (`best.pt`)

| Tập dữ liệu | Số ảnh | Số đối tượng (GT) | Precision | Recall | F1-Score | mAP@0.5 | mAP@0.5:0.95 | Mean IoU | Suy luận thuần (ms/ảnh) | Tổng xử lý (ms/ảnh) | Tốc độ (FPS thuần / tổng) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Validation** (`valid`) | 2,048 | 2,195 | 0.9815 | 0.9458 | 0.9633 | 0.9639 | 0.6882 | — | 2.36 | 3.85 | 423.9 / 259.8 |
| **Test độc lập** (`test`) | **1,020** | **1,085** | **0.9865** | **0.9450** | **0.9653** | **0.9591** | **0.6890** | **0.8536** | **2.56** | **4.45** | **390.6 / 224.7** |

### Phân tích chi tiết trên Tập Kiểm thử Độc lập (`1,020` ảnh, `1,085` biển số, ngưỡng khớp `IoU >= 0.5`)
- **Tại ngưỡng tin cậy tối ưu F1 (`conf = 0.329`):** Dương tính thật `TP = 1024`, Dương tính giả `FP = 17`, Âm tính giả `FN = 61`. Độ trùng khớp trung bình `Mean IoU = 0.8536` (trung vị `Median IoU = 0.8732`).
- **Tại ngưỡng tin cậy mặc định (`conf = 0.250`):** `TP = 1028`, `FP = 25`, `FN = 57`.
- **Nhận xét khả năng khái quát hóa:** Độ chênh lệch `mAP@0.5:0.95` giữa tập Test và tập Validation đạt `+0.0008`, cho thấy mô hình duy trì độ ổn định trên dữ liệu chưa từng xuất hiện trong quá trình huấn luyện và không bị quá khớp (*overfitting*).

---

## 4. Biểu đồ Hội tụ Huấn luyện (`Training Loss`) và Đường cong Đánh giá (`Test Curves`)

### 4.1. Đồ thị hội tụ hàm mất mát và độ chính xác (`03_training_charts/results.png`)

![YOLOv8n Training & Validation Loss](03_training_charts/results.png)

### 4.2. Các đường cong đánh giá trên tập Test độc lập (`06_test_evaluation/curves/`)

| Precision–Recall (`BoxPR_curve`) | F1–Confidence (`BoxF1_curve`) |
| :---: | :---: |
| ![YOLOv8n BoxPR](06_test_evaluation/curves/BoxPR_curve.png) | ![YOLOv8n BoxF1](06_test_evaluation/curves/BoxF1_curve.png) |

| Precision–Confidence (`BoxP_curve`) | Recall–Confidence (`BoxR_curve`) |
| :---: | :---: |
| ![YOLOv8n BoxP](06_test_evaluation/curves/BoxP_curve.png) | ![YOLOv8n BoxR](06_test_evaluation/curves/BoxR_curve.png) |

### 4.3. Ma trận nhầm lẫn trên tập Test độc lập (`06_test_evaluation/confusion_matrix/`)

| Ma trận nhầm lẫn (`confusion_matrix`) | Ma trận nhầm lẫn chuẩn hóa (`confusion_matrix_normalized`) |
| :---: | :---: |
| ![YOLOv8n Confusion Matrix](06_test_evaluation/confusion_matrix/confusion_matrix.png) | ![YOLOv8n Confusion Matrix Normalized](06_test_evaluation/confusion_matrix/confusion_matrix_normalized.png) |

---

## 5. Danh mục Dữ liệu Minh chứng trong Thư mục Thực nghiệm

- `01_weights/`: Tệp trọng số tốt nhất (`best.pt`) và trọng số chu kỳ cuối (`last.pt`).
- `02_logs_and_config/`: Tệp cấu hình huấn luyện (`args.yaml`), nhật ký số liệu theo từng chu kỳ (`results.csv`) và bản tổng hợp chỉ số định lượng (`metrics_summary.json`).
- `03_training_charts/`: Đồ thị hội tụ hàm mất mát và các độ đo qua 50 chu kỳ (`results.png`), biểu đồ thống kê phân bố nhãn (`labels.jpg`).
- `04_training_batches/`: Ảnh trực quan các lô dữ liệu huấn luyện có áp dụng tăng cường Mosaic và giai đoạn tắt Mosaic (`train_batch*.jpg`).
- `05_val_evaluation/`: Đường cong đánh giá (`curves/`), ma trận nhầm lẫn (`confusion_matrix/`) và ảnh đối chiếu nhãn thực tế với dự đoán (`predictions/`) trên tập Validation.
- `06_test_evaluation/`: Đường cong đánh giá (`curves/`), ma trận nhầm lẫn (`confusion_matrix/`) và ảnh đối chiếu nhãn thực tế với dự đoán (`predictions/`) trên tập Test độc lập.
