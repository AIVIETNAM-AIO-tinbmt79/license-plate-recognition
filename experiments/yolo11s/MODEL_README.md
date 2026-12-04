# HỒ SƠ THỰC NGHIỆM MÔ HÌNH YOLOv11s (`yolo11s`)

- **Phân nhóm thực nghiệm:** Chính (GĐ1)
- **Trạng thái thực hiện:** Hoàn tất (`50/50` epochs) — Ngày ghi nhận: `2026-12-02`
- **Trọng số khởi tạo (Transfer Learning):** `pretrained/yolo11s.pt`

---

## 1. Thông số Kiến trúc và Cấu hình Huấn luyện

| Hạng mục | Giá trị thực nghiệm |
|---|---|
| Kiến trúc mô hình | `YOLOv11s` (`nc = 1`, lớp `License_Plate`) |
| Tổng số tham số (Parameters) | `9,428,179` (sau khi gộp lớp suy luận *fused*: `9,413,187`) |
| Độ phức tạp tính toán | `21.4 GFLOPs` (ở độ phân giải `640 × 640`) |
| Dung lượng tệp trọng số `best.pt` | `18.28 MB` |
| Cấu hình huấn luyện | `imgsz=640`, `batch=12`, `seed=0`, `amp=True` |
| Thuật toán tối ưu | `AdamW (auto)` (`close_mosaic=10`, `patience=15`) |
| Chu kỳ đạt đỉnh kiểm định (Best Epoch) | Epoch `50` / `50` |
| Tổng thời gian huấn luyện trên GPU | `5,923.2 giây` (`98.72 phút`) |

## 2. Diễn biến Hội tụ trong Quá trình Huấn luyện

| Epoch | Thời gian tích lũy (s) | Train Box | Train Cls | Train DFL | Val Box | Val Cls | Val DFL | Val Precision | Val Recall | Val mAP@0.5 | Val mAP@0.5:0.95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 171.9 | 1.3133 | 1.3645 | 1.1928 | 1.3984 | 1.0392 | 1.2824 | 0.9103 | 0.8059 | 0.8660 | 0.5148 |
| 10 | 1229.0 | 1.1732 | 0.6079 | 1.1035 | 1.1787 | 0.5525 | 1.1126 | 0.9655 | 0.9064 | 0.9458 | 0.6325 |
| 20 | 2401.1 | 1.1121 | 0.5268 | 1.0639 | 1.1254 | 0.4908 | 1.0770 | 0.9845 | 0.9250 | 0.9571 | 0.6610 |
| 30 | 3573.7 | 1.0691 | 0.4825 | 1.0492 | 1.0955 | 0.4350 | 1.0590 | 0.9774 | 0.9464 | 0.9656 | 0.6711 |
| 40 | 4747.7 | 1.0195 | 0.4390 | 1.0226 | 1.0728 | 0.3973 | 1.0416 | 0.9775 | 0.9485 | 0.9668 | 0.6854 |
| 41 (tắt Mosaic) | 4874.3 | 1.0233 | 0.4020 | 1.0398 | 1.0718 | 0.4075 | 1.0427 | 0.9788 | 0.9499 | 0.9664 | 0.6821 |
| 50 (Best & Final) | 5923.2 | 0.9721 | 0.3625 | 1.0152 | 1.0582 | 0.3943 | 1.0364 | 0.9867 | 0.9457 | 0.9667 | 0.6888 |

---

## 3. Kết quả Đánh giá Định lượng (`best.pt`)

| Tập dữ liệu | Số ảnh | Số đối tượng (GT) | Precision | Recall | F1-Score | mAP@0.5 | mAP@0.5:0.95 | Mean IoU | Suy luận thuần (ms/ảnh) | Tổng xử lý (ms/ảnh) | Tốc độ (FPS thuần / tổng) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Validation** (`valid`) | 2,048 | 2,195 | 0.9853 | 0.9463 | 0.9654 | 0.9666 | 0.6878 | — | 5.36 | 6.82 | 186.5 / 146.6 |
| **Test độc lập** (`test`) | **1,020** | **1,085** | **0.9848** | **0.9540** | **0.9691** | **0.9684** | **0.6969** | **0.8558** | **5.45** | **6.88** | **183.4 / 145.4** |

### Phân tích chi tiết trên Tập Kiểm thử Độc lập (`1,020` ảnh, `1,085` biển số, ngưỡng khớp `IoU >= 0.5`)
- **Tại ngưỡng tin cậy tối ưu F1 (`conf = 0.316`):** Dương tính thật `TP = 1032`, Dương tính giả `FP = 13`, Âm tính giả `FN = 53`. Độ trùng khớp trung bình `Mean IoU = 0.8558` (trung vị `Median IoU = 0.8736`).
- **Tại ngưỡng tin cậy mặc định (`conf = 0.250`):** `TP = 1034`, `FP = 15`, `FN = 51`.
- **Nhận xét khả năng khái quát hóa:** Độ chênh lệch `mAP@0.5:0.95` giữa tập Test và tập Validation đạt `+0.0090`, cho thấy mô hình duy trì độ ổn định trên dữ liệu chưa từng xuất hiện trong quá trình huấn luyện và không bị quá khớp (*overfitting*).

---

## 4. Biểu đồ Hội tụ Huấn luyện (`Training Loss`) và Đường cong Đánh giá (`Test Curves`)

### 4.1. Đồ thị hội tụ hàm mất mát và độ chính xác (`03_training_charts/results.png`)

![YOLOv11s Training & Validation Loss](03_training_charts/results.png)

### 4.2. Các đường cong đánh giá trên tập Test độc lập (`06_test_evaluation/curves/`)

| Precision–Recall (`BoxPR_curve`) | F1–Confidence (`BoxF1_curve`) |
| :---: | :---: |
| ![YOLOv11s BoxPR](06_test_evaluation/curves/BoxPR_curve.png) | ![YOLOv11s BoxF1](06_test_evaluation/curves/BoxF1_curve.png) |

| Precision–Confidence (`BoxP_curve`) | Recall–Confidence (`BoxR_curve`) |
| :---: | :---: |
| ![YOLOv11s BoxP](06_test_evaluation/curves/BoxP_curve.png) | ![YOLOv11s BoxR](06_test_evaluation/curves/BoxR_curve.png) |

### 4.3. Ma trận nhầm lẫn trên tập Test độc lập (`06_test_evaluation/confusion_matrix/`)

| Ma trận nhầm lẫn (`confusion_matrix`) | Ma trận nhầm lẫn chuẩn hóa (`confusion_matrix_normalized`) |
| :---: | :---: |
| ![YOLOv11s Confusion Matrix](06_test_evaluation/confusion_matrix/confusion_matrix.png) | ![YOLOv11s Confusion Matrix Normalized](06_test_evaluation/confusion_matrix/confusion_matrix_normalized.png) |

---

## 5. Danh mục Dữ liệu Minh chứng trong Thư mục Thực nghiệm

- `01_weights/`: Tệp trọng số tốt nhất (`best.pt`) và trọng số chu kỳ cuối (`last.pt`).
- `02_logs_and_config/`: Tệp cấu hình huấn luyện (`args.yaml`), nhật ký số liệu theo từng chu kỳ (`results.csv`) và bản tổng hợp chỉ số định lượng (`metrics_summary.json`).
- `03_training_charts/`: Đồ thị hội tụ hàm mất mát và các độ đo qua 50 chu kỳ (`results.png`), biểu đồ thống kê phân bố nhãn (`labels.jpg`).
- `04_training_batches/`: Ảnh trực quan các lô dữ liệu huấn luyện có áp dụng tăng cường Mosaic và giai đoạn tắt Mosaic (`train_batch*.jpg`).
- `05_val_evaluation/`: Đường cong đánh giá (`curves/`), ma trận nhầm lẫn (`confusion_matrix/`) và ảnh đối chiếu nhãn thực tế với dự đoán (`predictions/`) trên tập Validation.
- `06_test_evaluation/`: Đường cong đánh giá (`curves/`), ma trận nhầm lẫn (`confusion_matrix/`) và ảnh đối chiếu nhãn thực tế với dự đoán (`predictions/`) trên tập Test độc lập.
