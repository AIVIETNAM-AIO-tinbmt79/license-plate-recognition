# HỒ SƠ THỰC NGHIỆM MÔ HÌNH YOLOv11n (`yolo11n`)

- **Phân nhóm thực nghiệm:** Chính (GĐ1)
- **Trạng thái thực hiện:** Hoàn tất (`50/50` epochs) — Ngày ghi nhận: `2026-12-02`
- **Trọng số khởi tạo (Transfer Learning):** `pretrained/yolo11n.pt`

---

## 1. Thông số Kiến trúc và Cấu hình Huấn luyện

| Hạng mục | Giá trị thực nghiệm |
|---|---|
| Kiến trúc mô hình | `YOLOv11n` (`nc = 1`, lớp `License_Plate`) |
| Tổng số tham số (Parameters) | `2,604,883` (sau khi gộp lớp suy luận *fused*: `2,597,051`) |
| Độ phức tạp tính toán | `6.4 GFLOPs` (ở độ phân giải `640 × 640`) |
| Dung lượng tệp trọng số `best.pt` | `5.24 MB` |
| Cấu hình huấn luyện | `imgsz=640`, `batch=16`, `seed=0`, `amp=True` |
| Thuật toán tối ưu | `AdamW (auto)` (`close_mosaic=10`, `patience=15`) |
| Chu kỳ đạt đỉnh kiểm định (Best Epoch) | Epoch `48` / `50` |
| Tổng thời gian huấn luyện trên GPU | `3,601.7 giây` (`60.03 phút`) |

## 2. Diễn biến Hội tụ trong Quá trình Huấn luyện

| Epoch | Thời gian tích lũy (s) | Train Box | Train Cls | Train DFL | Val Box | Val Cls | Val DFL | Val Precision | Val Recall | Val mAP@0.5 | Val mAP@0.5:0.95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 127.1 | 1.2902 | 1.6564 | 1.1580 | 1.2805 | 0.8471 | 1.2088 | 0.9279 | 0.8615 | 0.8966 | 0.5366 |
| 10 | 768.7 | 1.1617 | 0.6048 | 1.0928 | 1.1556 | 0.5727 | 1.1089 | 0.9656 | 0.9209 | 0.9515 | 0.6390 |
| 20 | 1479.4 | 1.1029 | 0.5334 | 1.0593 | 1.1253 | 0.4846 | 1.0719 | 0.9846 | 0.9348 | 0.9565 | 0.6624 |
| 30 | 2191.5 | 1.0677 | 0.4864 | 1.0411 | 1.0829 | 0.4394 | 1.0429 | 0.9810 | 0.9417 | 0.9615 | 0.6787 |
| 40 | 2905.7 | 1.0281 | 0.4456 | 1.0263 | 1.0651 | 0.4027 | 1.0392 | 0.9831 | 0.9444 | 0.9639 | 0.6851 |
| 41 (tắt Mosaic) | 2984.8 | 1.0209 | 0.4029 | 1.0352 | 1.0649 | 0.4094 | 1.0375 | 0.9797 | 0.9463 | 0.9637 | 0.6839 |
| 48 (Best) | 3464.8 | 0.9833 | 0.3753 | 1.0167 | 1.0484 | 0.3944 | 1.0301 | 0.9884 | 0.9440 | 0.9637 | 0.6890 |
| 50 (Final) | 3601.7 | 0.9692 | 0.3661 | 1.0110 | 1.0507 | 0.3946 | 1.0295 | 0.9816 | 0.9472 | 0.9637 | 0.6873 |

---

## 3. Kết quả Đánh giá Định lượng (`best.pt`)

| Tập dữ liệu | Số ảnh | Số đối tượng (GT) | Precision | Recall | F1-Score | mAP@0.5 | mAP@0.5:0.95 | Mean IoU | Suy luận thuần (ms/ảnh) | Tổng xử lý (ms/ảnh) | Tốc độ (FPS thuần / tổng) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Validation** (`valid`) | 2,048 | 2,195 | 0.9866 | 0.9453 | 0.9655 | 0.9644 | 0.6886 | — | 2.50 | 4.04 | 400.1 / 247.7 |
| **Test độc lập** (`test`) | **1,020** | **1,085** | **0.9931** | **0.9438** | **0.9678** | **0.9641** | **0.6906** | **0.8546** | **2.58** | **4.22** | **387.8 / 237.0** |

### Phân tích chi tiết trên Tập Kiểm thử Độc lập (`1,020` ảnh, `1,085` biển số, ngưỡng khớp `IoU >= 0.5`)
- **Tại ngưỡng tin cậy tối ưu F1 (`conf = 0.466`):** Dương tính thật `TP = 1023`, Dương tính giả `FP = 7`, Âm tính giả `FN = 62`. Độ trùng khớp trung bình `Mean IoU = 0.8546` (trung vị `Median IoU = 0.8729`).
- **Tại ngưỡng tin cậy mặc định (`conf = 0.250`):** `TP = 1032`, `FP = 19`, `FN = 53`.
- **Nhận xét khả năng khái quát hóa:** Độ chênh lệch `mAP@0.5:0.95` giữa tập Test và tập Validation đạt `+0.0019`, cho thấy mô hình duy trì độ ổn định trên dữ liệu chưa từng xuất hiện trong quá trình huấn luyện và không bị quá khớp (*overfitting*).

---

## 4. Biểu đồ Hội tụ Huấn luyện (`Training Loss`) và Đường cong Đánh giá (`Test Curves`)

### 4.1. Đồ thị hội tụ hàm mất mát và độ chính xác (`03_training_charts/results.png`)

![YOLOv11n Training & Validation Loss](03_training_charts/results.png)

### 4.2. Các đường cong đánh giá trên tập Test độc lập (`06_test_evaluation/curves/`)

| Precision–Recall (`BoxPR_curve`) | F1–Confidence (`BoxF1_curve`) |
| :---: | :---: |
| ![YOLOv11n BoxPR](06_test_evaluation/curves/BoxPR_curve.png) | ![YOLOv11n BoxF1](06_test_evaluation/curves/BoxF1_curve.png) |

| Precision–Confidence (`BoxP_curve`) | Recall–Confidence (`BoxR_curve`) |
| :---: | :---: |
| ![YOLOv11n BoxP](06_test_evaluation/curves/BoxP_curve.png) | ![YOLOv11n BoxR](06_test_evaluation/curves/BoxR_curve.png) |

### 4.3. Ma trận nhầm lẫn trên tập Test độc lập (`06_test_evaluation/confusion_matrix/`)

| Ma trận nhầm lẫn (`confusion_matrix`) | Ma trận nhầm lẫn chuẩn hóa (`confusion_matrix_normalized`) |
| :---: | :---: |
| ![YOLOv11n Confusion Matrix](06_test_evaluation/confusion_matrix/confusion_matrix.png) | ![YOLOv11n Confusion Matrix Normalized](06_test_evaluation/confusion_matrix/confusion_matrix_normalized.png) |

---

## 5. Danh mục Dữ liệu Minh chứng trong Thư mục Thực nghiệm

- `01_weights/`: Tệp trọng số tốt nhất (`best.pt`) và trọng số chu kỳ cuối (`last.pt`).
- `02_logs_and_config/`: Tệp cấu hình huấn luyện (`args.yaml`), nhật ký số liệu theo từng chu kỳ (`results.csv`) và bản tổng hợp chỉ số định lượng (`metrics_summary.json`).
- `03_training_charts/`: Đồ thị hội tụ hàm mất mát và các độ đo qua 50 chu kỳ (`results.png`), biểu đồ thống kê phân bố nhãn (`labels.jpg`).
- `04_training_batches/`: Ảnh trực quan các lô dữ liệu huấn luyện có áp dụng tăng cường Mosaic và giai đoạn tắt Mosaic (`train_batch*.jpg`).
- `05_val_evaluation/`: Đường cong đánh giá (`curves/`), ma trận nhầm lẫn (`confusion_matrix/`) và ảnh đối chiếu nhãn thực tế với dự đoán (`predictions/`) trên tập Validation.
- `06_test_evaluation/`: Đường cong đánh giá (`curves/`), ma trận nhầm lẫn (`confusion_matrix/`) và ảnh đối chiếu nhãn thực tế với dự đoán (`predictions/`) trên tập Test độc lập.
