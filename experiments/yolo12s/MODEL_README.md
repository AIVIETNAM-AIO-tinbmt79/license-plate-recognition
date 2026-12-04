# HỒ SƠ THỰC NGHIỆM MÔ HÌNH YOLOv12s (`yolo12s`)

- **Phân nhóm thực nghiệm:** Mở rộng (so sánh thêm)
- **Trạng thái thực hiện:** Hoàn tất (`50/50` epochs) — Ngày ghi nhận: `2026-12-02`
- **Trọng số khởi tạo (Transfer Learning):** `pretrained/yolo12s.pt`

---

## 1. Thông số Kiến trúc và Cấu hình Huấn luyện

| Hạng mục | Giá trị thực nghiệm |
|---|---|
| Kiến trúc mô hình | `YOLOv12s` (`nc = 1`, lớp `License_Plate`) |
| Tổng số tham số (Parameters) | `9,253,523` (sau khi gộp lớp suy luận *fused*: `9,231,267`) |
| Độ phức tạp tính toán | `23.2 GFLOPs` (ở độ phân giải `640 × 640`) |
| Dung lượng tệp trọng số `best.pt` | `18.04 MB` |
| Cấu hình huấn luyện | `imgsz=640`, `batch=8`, `seed=0`, `amp=True` |
| Thuật toán tối ưu | `AdamW (auto)` (`close_mosaic=10`, `patience=15`) |
| Chu kỳ đạt đỉnh kiểm định (Best Epoch) | Epoch `50` / `50` |
| Tổng thời gian huấn luyện trên GPU | `9,287.1 giây` (`154.78 phút`) |

## 2. Diễn biến Hội tụ trong Quá trình Huấn luyện

| Epoch | Thời gian tích lũy (s) | Train Box | Train Cls | Train DFL | Val Box | Val Cls | Val DFL | Val Precision | Val Recall | Val mAP@0.5 | Val mAP@0.5:0.95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 257.5 | 1.3550 | 1.1157 | 1.2818 | 1.4169 | 1.0338 | 1.3537 | 0.8905 | 0.8273 | 0.8247 | 0.4752 |
| 10 | 1941.3 | 1.1973 | 0.6320 | 1.1992 | 1.1924 | 0.6026 | 1.1872 | 0.9712 | 0.8899 | 0.9374 | 0.6268 |
| 20 | 3780.9 | 1.1342 | 0.5481 | 1.1583 | 1.1617 | 0.4943 | 1.1417 | 0.9817 | 0.9304 | 0.9587 | 0.6520 |
| 30 | 5606.9 | 1.0943 | 0.4972 | 1.1374 | 1.1069 | 0.4401 | 1.1089 | 0.9814 | 0.9354 | 0.9631 | 0.6719 |
| 40 | 7429.0 | 1.0420 | 0.4518 | 1.1138 | 1.0802 | 0.4110 | 1.0929 | 0.9861 | 0.9402 | 0.9644 | 0.6813 |
| 41 (tắt Mosaic) | 7621.5 | 1.0356 | 0.4054 | 1.1117 | 1.0807 | 0.4173 | 1.0984 | 0.9838 | 0.9389 | 0.9633 | 0.6760 |
| 50 (Best & Final) | 9287.1 | 0.9829 | 0.3671 | 1.0813 | 1.0582 | 0.3968 | 1.0815 | 0.9812 | 0.9498 | 0.9644 | 0.6860 |

---

## 3. Kết quả Đánh giá Định lượng (`best.pt`)

| Tập dữ liệu | Số ảnh | Số đối tượng (GT) | Precision | Recall | F1-Score | mAP@0.5 | mAP@0.5:0.95 | Mean IoU | Suy luận thuần (ms/ảnh) | Tổng xử lý (ms/ảnh) | Tốc độ (FPS thuần / tổng) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Validation** (`valid`) | 2,048 | 2,195 | 0.9808 | 0.9524 | 0.9664 | 0.9645 | 0.6864 | — | 6.87 | 8.24 | 145.5 / 121.4 |
| **Test độc lập** (`test`) | **1,020** | **1,085** | **0.9884** | **0.9411** | **0.9642** | **0.9670** | **0.6960** | **0.8554** | **6.91** | **8.32** | **144.6 / 120.2** |

### Phân tích chi tiết trên Tập Kiểm thử Độc lập (`1,020` ảnh, `1,085` biển số, ngưỡng khớp `IoU >= 0.5`)
- **Tại ngưỡng tin cậy tối ưu F1 (`conf = 0.387`):** Dương tính thật `TP = 1023`, Dương tính giả `FP = 11`, Âm tính giả `FN = 62`. Độ trùng khớp trung bình `Mean IoU = 0.8554` (trung vị `Median IoU = 0.8717`).
- **Tại ngưỡng tin cậy mặc định (`conf = 0.250`):** `TP = 1030`, `FP = 16`, `FN = 55`.
- **Nhận xét khả năng khái quát hóa:** Độ chênh lệch `mAP@0.5:0.95` giữa tập Test và tập Validation đạt `+0.0096`, cho thấy mô hình duy trì độ ổn định trên dữ liệu chưa từng xuất hiện trong quá trình huấn luyện và không bị quá khớp (*overfitting*).

---

## 4. Biểu đồ Hội tụ Huấn luyện (`Training Loss`) và Đường cong Đánh giá (`Test Curves`)

### 4.1. Đồ thị hội tụ hàm mất mát và độ chính xác (`03_training_charts/results.png`)

![YOLOv12s Training & Validation Loss](03_training_charts/results.png)

### 4.2. Các đường cong đánh giá trên tập Test độc lập (`06_test_evaluation/curves/`)

| Precision–Recall (`BoxPR_curve`) | F1–Confidence (`BoxF1_curve`) |
| :---: | :---: |
| ![YOLOv12s BoxPR](06_test_evaluation/curves/BoxPR_curve.png) | ![YOLOv12s BoxF1](06_test_evaluation/curves/BoxF1_curve.png) |

| Precision–Confidence (`BoxP_curve`) | Recall–Confidence (`BoxR_curve`) |
| :---: | :---: |
| ![YOLOv12s BoxP](06_test_evaluation/curves/BoxP_curve.png) | ![YOLOv12s BoxR](06_test_evaluation/curves/BoxR_curve.png) |

### 4.3. Ma trận nhầm lẫn trên tập Test độc lập (`06_test_evaluation/confusion_matrix/`)

| Ma trận nhầm lẫn (`confusion_matrix`) | Ma trận nhầm lẫn chuẩn hóa (`confusion_matrix_normalized`) |
| :---: | :---: |
| ![YOLOv12s Confusion Matrix](06_test_evaluation/confusion_matrix/confusion_matrix.png) | ![YOLOv12s Confusion Matrix Normalized](06_test_evaluation/confusion_matrix/confusion_matrix_normalized.png) |

---

## 5. Danh mục Dữ liệu Minh chứng trong Thư mục Thực nghiệm

- `01_weights/`: Tệp trọng số tốt nhất (`best.pt`) và trọng số chu kỳ cuối (`last.pt`).
- `02_logs_and_config/`: Tệp cấu hình huấn luyện (`args.yaml`), nhật ký số liệu theo từng chu kỳ (`results.csv`) và bản tổng hợp chỉ số định lượng (`metrics_summary.json`).
- `03_training_charts/`: Đồ thị hội tụ hàm mất mát và các độ đo qua 50 chu kỳ (`results.png`), biểu đồ thống kê phân bố nhãn (`labels.jpg`).
- `04_training_batches/`: Ảnh trực quan các lô dữ liệu huấn luyện có áp dụng tăng cường Mosaic và giai đoạn tắt Mosaic (`train_batch*.jpg`).
- `05_val_evaluation/`: Đường cong đánh giá (`curves/`), ma trận nhầm lẫn (`confusion_matrix/`) và ảnh đối chiếu nhãn thực tế với dự đoán (`predictions/`) trên tập Validation.
- `06_test_evaluation/`: Đường cong đánh giá (`curves/`), ma trận nhầm lẫn (`confusion_matrix/`) và ảnh đối chiếu nhãn thực tế với dự đoán (`predictions/`) trên tập Test độc lập.
