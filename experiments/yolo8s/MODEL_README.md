# HỒ SƠ THỰC NGHIỆM MÔ HÌNH YOLOv8s (`yolo8s`)

- **Phân nhóm thực nghiệm:** Chính (GĐ1)
- **Trạng thái thực hiện:** Hoàn tất (`50/50` epochs) — Ngày ghi nhận: `2026-12-02`
- **Trọng số khởi tạo (Transfer Learning):** `pretrained/yolov8s.pt`

---

## 1. Thông số Kiến trúc và Cấu hình Huấn luyện

| Hạng mục | Giá trị thực nghiệm |
|---|---|
| Kiến trúc mô hình | `YOLOv8s` (`nc = 1`, lớp `License_Plate`) |
| Tổng số tham số (Parameters) | `11,135,987` (sau khi gộp lớp suy luận *fused*: `11,125,971`) |
| Độ phức tạp tính toán | `28.4 GFLOPs` (ở độ phân giải `640 × 640`) |
| Dung lượng tệp trọng số `best.pt` | `21.46 MB` |
| Cấu hình huấn luyện | `imgsz=640`, `batch=12`, `seed=0`, `amp=True` |
| Thuật toán tối ưu | `AdamW (auto)` (`close_mosaic=10`, `patience=15`) |
| Chu kỳ đạt đỉnh kiểm định (Best Epoch) | Epoch `48` / `50` |
| Tổng thời gian huấn luyện trên GPU | `6,107.7 giây` (`101.80 phút`) |

## 2. Diễn biến Hội tụ trong Quá trình Huấn luyện

| Epoch | Thời gian tích lũy (s) | Train Box | Train Cls | Train DFL | Val Box | Val Cls | Val DFL | Val Precision | Val Recall | Val mAP@0.5 | Val mAP@0.5:0.95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 162.6 | 1.2877 | 1.0714 | 1.1699 | 1.4625 | 1.0239 | 1.2946 | 0.8759 | 0.8105 | 0.8647 | 0.5146 |
| 10 | 1276.2 | 1.1629 | 0.5904 | 1.1053 | 1.1747 | 0.5431 | 1.1129 | 0.9698 | 0.9198 | 0.9468 | 0.6374 |
| 20 | 2488.7 | 1.0975 | 0.5107 | 1.0651 | 1.1015 | 0.4492 | 1.0722 | 0.9796 | 0.9385 | 0.9599 | 0.6710 |
| 30 | 3731.4 | 1.0547 | 0.4641 | 1.0493 | 1.0765 | 0.4199 | 1.0513 | 0.9851 | 0.9453 | 0.9666 | 0.6817 |
| 40 | 4911.9 | 0.9987 | 0.4203 | 1.0207 | 1.0616 | 0.3839 | 1.0414 | 0.9794 | 0.9528 | 0.9680 | 0.6909 |
| 41 (tắt Mosaic) | 5044.6 | 0.9967 | 0.3836 | 1.0347 | 1.0632 | 0.3885 | 1.0427 | 0.9827 | 0.9449 | 0.9675 | 0.6883 |
| 48 (Best) | 5873.2 | 0.9527 | 0.3500 | 1.0122 | 1.0501 | 0.3751 | 1.0389 | 0.9900 | 0.9435 | 0.9676 | 0.6922 |
| 50 (Final) | 6107.7 | 0.9375 | 0.3424 | 1.0070 | 1.0515 | 0.3745 | 1.0387 | 0.9915 | 0.9426 | 0.9676 | 0.6905 |

---

## 3. Kết quả Đánh giá Định lượng (`best.pt`)

| Tập dữ liệu | Số ảnh | Số đối tượng (GT) | Precision | Recall | F1-Score | mAP@0.5 | mAP@0.5:0.95 | Mean IoU | Suy luận thuần (ms/ảnh) | Tổng xử lý (ms/ảnh) | Tốc độ (FPS thuần / tổng) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Validation** (`valid`) | 2,048 | 2,195 | 0.9886 | 0.9448 | 0.9662 | 0.9677 | 0.6928 | — | 5.46 | 6.89 | 183.3 / 145.2 |
| **Test độc lập** (`test`) | **1,020** | **1,085** | **0.9884** | **0.9419** | **0.9646** | **0.9661** | **0.6957** | **0.8561** | **5.58** | **7.16** | **179.2 / 139.6** |

### Phân tích chi tiết trên Tập Kiểm thử Độc lập (`1,020` ảnh, `1,085` biển số, ngưỡng khớp `IoU >= 0.5`)
- **Tại ngưỡng tin cậy tối ưu F1 (`conf = 0.470`):** Dương tính thật `TP = 1026`, Dương tính giả `FP = 11`, Âm tính giả `FN = 59`. Độ trùng khớp trung bình `Mean IoU = 0.8561` (trung vị `Median IoU = 0.8739`).
- **Tại ngưỡng tin cậy mặc định (`conf = 0.250`):** `TP = 1032`, `FP = 22`, `FN = 53`.
- **Nhận xét khả năng khái quát hóa:** Độ chênh lệch `mAP@0.5:0.95` giữa tập Test và tập Validation đạt `+0.0029`, cho thấy mô hình duy trì độ ổn định trên dữ liệu chưa từng xuất hiện trong quá trình huấn luyện và không bị quá khớp (*overfitting*).

---

## 4. Biểu đồ Hội tụ Huấn luyện (`Training Loss`) và Đường cong Đánh giá (`Test Curves`)

### 4.1. Đồ thị hội tụ hàm mất mát và độ chính xác (`03_training_charts/results.png`)

![YOLOv8s Training & Validation Loss](03_training_charts/results.png)

### 4.2. Các đường cong đánh giá trên tập Test độc lập (`06_test_evaluation/curves/`)

| Precision–Recall (`BoxPR_curve`) | F1–Confidence (`BoxF1_curve`) |
| :---: | :---: |
| ![YOLOv8s BoxPR](06_test_evaluation/curves/BoxPR_curve.png) | ![YOLOv8s BoxF1](06_test_evaluation/curves/BoxF1_curve.png) |

| Precision–Confidence (`BoxP_curve`) | Recall–Confidence (`BoxR_curve`) |
| :---: | :---: |
| ![YOLOv8s BoxP](06_test_evaluation/curves/BoxP_curve.png) | ![YOLOv8s BoxR](06_test_evaluation/curves/BoxR_curve.png) |

### 4.3. Ma trận nhầm lẫn trên tập Test độc lập (`06_test_evaluation/confusion_matrix/`)

| Ma trận nhầm lẫn (`confusion_matrix`) | Ma trận nhầm lẫn chuẩn hóa (`confusion_matrix_normalized`) |
| :---: | :---: |
| ![YOLOv8s Confusion Matrix](06_test_evaluation/confusion_matrix/confusion_matrix.png) | ![YOLOv8s Confusion Matrix Normalized](06_test_evaluation/confusion_matrix/confusion_matrix_normalized.png) |

---

## 5. Danh mục Dữ liệu Minh chứng trong Thư mục Thực nghiệm

- `01_weights/`: Tệp trọng số tốt nhất (`best.pt`) và trọng số chu kỳ cuối (`last.pt`).
- `02_logs_and_config/`: Tệp cấu hình huấn luyện (`args.yaml`), nhật ký số liệu theo từng chu kỳ (`results.csv`) và bản tổng hợp chỉ số định lượng (`metrics_summary.json`).
- `03_training_charts/`: Đồ thị hội tụ hàm mất mát và các độ đo qua 50 chu kỳ (`results.png`), biểu đồ thống kê phân bố nhãn (`labels.jpg`).
- `04_training_batches/`: Ảnh trực quan các lô dữ liệu huấn luyện có áp dụng tăng cường Mosaic và giai đoạn tắt Mosaic (`train_batch*.jpg`).
- `05_val_evaluation/`: Đường cong đánh giá (`curves/`), ma trận nhầm lẫn (`confusion_matrix/`) và ảnh đối chiếu nhãn thực tế với dự đoán (`predictions/`) trên tập Validation.
- `06_test_evaluation/`: Đường cong đánh giá (`curves/`), ma trận nhầm lẫn (`confusion_matrix/`) và ảnh đối chiếu nhãn thực tế với dự đoán (`predictions/`) trên tập Test độc lập.
