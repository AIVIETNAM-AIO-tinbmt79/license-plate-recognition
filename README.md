# BÁO CÁO THỰC NGHIỆM GIAI ĐOẠN 1: ĐỐI CHỨNG 6 MÔ HÌNH YOLO CHO BÀI TOÁN PHÁT HIỆN BIỂN SỐ XE

- **Học phần:** Xử lý ảnh số
- **Đề tài 25:** Hệ thống nhận dạng biển số xe tự động hai giai đoạn (*Automatic License Plate Recognition — Detection & OCR*)
- **Phạm vi tài liệu:** Hồ sơ dữ liệu, quy trình huấn luyện, kết quả định lượng và phân tích đối chứng 6 mô hình thuộc họ YOLO ở Giai đoạn 1 (*License Plate Detection*):
  - **Nhóm mô hình trọng tâm (4 mô hình):** `YOLOv8s`, `YOLOv8n`, `YOLOv11s`, `YOLOv11n`
  - **Nhóm mô hình mở rộng đối chứng (2 mô hình):** `YOLOv12n`, `YOLOv12s`
- **Trạng thái thực hiện:** Hoàn tất toàn bộ **6/6 mô hình** (`50/50` chu kỳ huấn luyện mỗi mô hình; đánh giá độc lập trên tập kiểm thử `1,020` ảnh)
- **Ngày hoàn tất:** 02/12/2026

---

## 1. Tổ chức Thư mục Dự án

Kho lưu trữ được tổ chức tách biệt giữa dữ liệu gốc, trọng số khởi tạo, mã nguồn thực thi, hồ sơ thực nghiệm từng mô hình và tài liệu báo cáo:

```text
License Plate Recognition YOLO/
│
├── README.md                          # Tổng hợp phương pháp và kết quả thực nghiệm 6 mô hình (tệp này)
├── requirements.txt                   # Danh sách thư viện Python cần cài đặt
├── .gitignore                         # Quy tắc loại trừ môi trường ảo và tệp tạm khi quản lý mã nguồn
├── data.yaml                          # Khai báo đường dẫn tập dữ liệu và nhãn lớp (nc = 1: License_Plate)
├── train.py                           # Mã nguồn huấn luyện, đánh giá tự động và chuẩn hóa lưu trữ kết quả
├── test_video.py                      # Mã nguồn kiểm thử mô hình trực tiếp trên luồng video và camera
│
├── docs/                              # Tài liệu đề cương học thuật và thông tin nguồn dữ liệu
│   ├── SUON_BAO_CAO_DO_AN.md          # Đề cương chi tiết báo cáo đồ án cuối kỳ (8 chương, chuẩn IEEE)
│   ├── README.dataset.txt             # Thông tin mô tả bộ dữ liệu gốc từ Roboflow Universe
│   └── README.roboflow.txt            # Thông số tiền xử lý khi xuất dữ liệu từ Roboflow
│
├── pretrained/                        # Trọng số tiền huấn luyện trên COCO dùng cho học chuyển giao
│   ├── yolov8s.pt, yolov8n.pt
│   ├── yolo11s.pt, yolo11n.pt
│   └── yolo12n.pt, yolo12s.pt
│
├── experiments/                       # Kết quả huấn luyện và tệp minh chứng của cả 6 mô hình
│   ├── summary/
│   │   ├── comparison_6_models.csv    # Bảng dữ liệu định lượng tổng hợp 6 mô hình (định dạng CSV)
│   │   └── comparison_6_models.md     # Bảng đối chiếu tổng hợp định dạng Markdown
│   │
│   ├── yolo8s/                        # Hồ sơ thực nghiệm YOLOv8s
│   ├── yolo8n/                        # Hồ sơ thực nghiệm YOLOv8n
│   ├── yolo11s/                       # Hồ sơ thực nghiệm YOLOv11s
│   ├── yolo11n/                       # Hồ sơ thực nghiệm YOLOv11n
│   ├── yolo12n/                       # Hồ sơ thực nghiệm YOLOv12n
│   └── yolo12s/                       # Hồ sơ thực nghiệm YOLOv12s
│       ├── 01_weights/                #   Trọng số sau huấn luyện: best.pt, last.pt
│       ├── 02_logs_and_config/        #   Cấu hình args.yaml, nhật ký results.csv, metrics_summary.json
│       ├── 03_training_charts/        #   Đồ thị hội tụ results.png, phân bố nhãn labels.jpg
│       ├── 04_training_batches/       #   Ảnh minh họa lô huấn luyện train_batch*.jpg
│       ├── 05_val_evaluation/         #   Đường cong PR/F1, ma trận nhầm lẫn, ảnh dự đoán trên tập Val
│       ├── 06_test_evaluation/        #   Đường cong PR/F1, ma trận nhầm lẫn, ảnh dự đoán trên tập Test
│       └── MODEL_README.md            #   Hồ sơ kết quả chi tiết của từng mô hình
│
├── train/                             # Tập huấn luyện: 7,057 ảnh và 7,057 tệp nhãn
├── valid/                             # Tập kiểm định: 2,048 ảnh và 2,048 tệp nhãn
├── test/                              # Tập kiểm thử độc lập: 1,020 ảnh và 1,020 tệp nhãn
└── .venv/                             # Môi trường thực thi Python 3.12 + PyTorch CUDA 12.6
```

---

## 2. Đặc tả Bộ dữ liệu Thực nghiệm

### 2.1. Nguồn gốc và quy ước gán nhãn
- **Tên bộ dữ liệu:** *License Plate Recognition — Version 11* (`roboflow-universe-projects/license-plate-recognition-rxg4e`).
- **Giấy phép:** Creative Commons Attribution 4.0 (`CC BY 4.0`).
- **Định dạng nhãn:** Chuẩn tọa độ hộp giới hạn YOLO (`class_id x_center y_center width height`), chuẩn hóa về miền `[0, 1]` theo chiều rộng và chiều cao ảnh.
- **Số lượng lớp (`nc`):** `1` lớp duy nhất (`0: License_Plate`), biểu diễn vùng chứa biển số trên các phương tiện cơ giới trong điều kiện giao thông thực tế.

### 2.2. Thống kê phân chia dữ liệu và đặc trưng ảnh đầu vào

Kết quả khảo sát toàn bộ `10,125` tệp ảnh và `10,125` tệp nhãn trong bộ dữ liệu:
- **Định dạng và không gian màu:** `100%` ảnh định dạng JPEG (`.jpg`), không gian màu **RGB** 3 kênh (`8-bit/kênh`), không có tệp hỏng (`0` corrupt).
- **Phân bố độ phân giải (`Width × Height`):** Chiều rộng biến thiên từ `90 px` đến `5,568 px` (trung bình `577 px`); chiều cao biến thiên từ `86 px` đến `4,608 px` (trung bình `407 px`). Độ phân giải xuất hiện nhiều nhất là `472 × 303 px` với `7,393` ảnh (`73.02%`), tiếp theo là `600 × 450 px` (`197` ảnh), `1,024 × 768 px` (`115` ảnh), `416 × 416 px` (`108` ảnh) và `3,024 × 4,032 px` (`>= 91` ảnh).

| Tập dữ liệu | Số lượng ảnh | Tỷ lệ (%) | Số tệp nhãn | Số ảnh nền (không chứa biển số) | Tổng số hộp giới hạn (`License_Plate`) | Trung bình đối tượng / ảnh | Kích thước hộp chuẩn hóa TB (`W × H`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Train** | 7,057 | 69.70% | 7,057 | 5 | 7,357 | 1.04 | `0.1999 × 0.1503` |
| **Validation** | 2,048 | 20.23% | 2,048 | 3 | 2,195 | 1.07 | `0.2017 × 0.1521` |
| **Test độc lập** | 1,020 | 10.07% | 1,020 | 1 | 1,085 | 1.06 | `0.2044 × 0.1572` |
| **Tổng cộng** | **10,125** | **100.00%** | **10,125** | **9** | **10,637** | **1.05** | **`0.2007 × 0.1514`** |

Tỷ lệ phân chia xấp xỉ `70% / 20% / 10%` đảm bảo tập kiểm thử (`1,020` ảnh, `1,085` biển số) hoàn toàn tách biệt với quá trình cập nhật trọng số và lựa chọn mô hình. Tỷ lệ kích thước trung bình của hộp giới hạn chiếm khoảng `20.1%` chiều rộng và `15.1%` chiều cao khung hình, phản ánh sự hiện diện đồng thời của các biển số chụp gần và biển số kích thước nhỏ ở khoảng cách xa.

---

## 3. Môi trường và Thiết kế Thực nghiệm Đối chứng

### 3.1. Cấu hình phần cứng và phần mềm
- **Hệ điều hành:** Windows 11 (`64-bit`, Build `26200`)
- **Vi xử lý & Bộ nhớ:** CPU `12` luồng xử lý logic, RAM `15.7 GB`
- **Bộ xử lý đồ họa (GPU):** `NVIDIA GeForce RTX 4050 Laptop GPU` (`6,140 MiB` VRAM, Driver `610.78`)
- **Nền tảng phần mềm:** `Python 3.12.10`, `PyTorch 2.14.1+cu126` (`CUDA 12.6`), `Ultralytics 8.4.224`, `OpenCV 5.1.0`

### 3.2. Tiền xử lý, tăng cường dữ liệu và tham số huấn luyện cố định
Để đảm bảo tính khách quan khi đối chứng giữa các thế hệ kiến trúc (`YOLOv8`, `YOLOv11`, `YOLOv12`) và giữa hai cấp quy mô tham số (`Small` và `Nano`), cả 6 mô hình được huấn luyện dưới cùng một bộ điều kiện:
- **Tiền xử lý đầu vào:** Nội suy *Letterbox Resize* về kích thước `640 × 640` (bảo toàn tỷ lệ khung hình gốc bằng viền đệm xám, tránh biến dạng tỷ lệ hình học của biển số) và chuẩn hóa giá trị cường độ sáng từ `[0, 255]` về `[0.0, 1.0]`.
- **Tăng cường dữ liệu trực tuyến (*Online Augmentation*):** Biến đổi không gian màu HSV (`hsv_h = 0.015`, `hsv_s = 0.7`, `hsv_v = 0.4`), tịnh tiến (`translate = 0.1`), co giãn tỷ lệ (`scale = 0.5`), lật ngang (`fliplr = 0.5`), tắt lật dọc (`flipud = 0.0` do phương tiện thực tế không lộn ngược), ghép ảnh `mosaic = 1.0` (ngắt ở 10 chu kỳ cuối `close_mosaic = 10` để ổn định tọa độ hộp giới hạn trên ảnh thực) và xóa ngẫu nhiên `erasing = 0.4`.
- **Tham số tối ưu hóa cố định:** `epochs = 50`, `patience = 15`, `optimizer = AdamW (auto)`, `warmup_epochs = 3.0`, độ chính xác hỗn hợp `amp = True` (FP16), hạt giống ngẫu nhiên cố định `seed = 0` (`deterministic = True`), trọng số hàm mất mát `box = 7.5`, `cls = 0.5`, `dfl = 1.5`.
- **Quy ước kích thước lô (*Batch Size*) trên GPU 6 GB VRAM:** Các mô hình Nano (`yolo8n`, `yolo11n`, `yolo12n`) sử dụng `batch = 16`; `yolo8s` và `yolo11s` sử dụng `batch = 12`; `yolo12s` (sử dụng *Area Attention* tiêu tốn bộ nhớ lớn hơn) sử dụng `batch = 8`. Do cơ chế tích lũy đạo hàm tự động theo kích thước lô danh định `nbs = 64` của Ultralytics, quy mô cập nhật trọng số hiệu dụng được giữ tương đương giữa cả 6 mô hình.

---

## 4. Kết quả Thực nghiệm của 6 Mô hình YOLO

> Chi tiết riêng của từng mô hình lưu tại `experiments/<model_key>/MODEL_README.md`. Bảng số liệu tổng hợp dạng bảng tính lưu tại [comparison_6_models.csv](experiments/summary/comparison_6_models.csv) và [comparison_6_models.md](experiments/summary/comparison_6_models.md).

### 4.1. Độ phức tạp mô hình và chi phí huấn luyện

| TT | Mô hình | Phân nhóm | Tham số gốc | Tham số sau gộp lớp (*Fused*) | Độ phức tạp (GFLOPs) | Dung lượng `best.pt` (MB) | Batch | Best Epoch | Thời gian huấn luyện |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | **YOLOv8s** | Chính (GĐ1) | 11,135,987 | 11,125,971 | 28.4 | 21.46 | 12 | 48 / 50 | 6,107.7 s (101.80 phút) |
| 2 | **YOLOv8n** | Chính (GĐ1) | 3,138,003 | 3,132,707 | 8.6 | 6.19 | 16 | 47 / 50 | 3,451.2 s (57.52 phút) |
| 3 | **YOLOv11s** | Chính (GĐ1) | 9,428,179 | 9,413,187 | 21.4 | 18.28 | 12 | 50 / 50 | 5,923.2 s (98.72 phút) |
| 4 | **YOLOv11n** | Chính (GĐ1) | 2,604,883 | 2,597,051 | **6.4** | **5.24** | 16 | 48 / 50 | 3,601.7 s (60.03 phút) |
| 5 | **YOLOv12n** | Mở rộng | **2,583,091** | **2,571,627** | 7.4 | 5.29 | 16 | 50 / 50 | 5,173.9 s (86.23 phút) |
| 6 | **YOLOv12s** | Mở rộng | 9,253,523 | 9,231,267 | 23.2 | 18.04 | 8 | 50 / 50 | 9,287.1 s (154.78 phút) |

Tổng thời gian huấn luyện hoàn chỉnh cả 6 mô hình (`300` chu kỳ huấn luyện tổng cộng) trên GPU RTX 4050 là `33,544.8 giây` (`559.08 phút`, tương đương `9 giờ 19 phút`).

### 4.2. Diễn biến hội tụ hàm mất mát (Epoch 1 so với Epoch 50)

| Mô hình | Train Box Loss (`Ep1 -> Ep50`) | Train Cls Loss (`Ep1 -> Ep50`) | Train DFL Loss (`Ep1 -> Ep50`) | Val Box Loss (`Ep1 -> Ep50`) | Val Cls Loss (`Ep1 -> Ep50`) | Val DFL Loss (`Ep1 -> Ep50`) |
|---|---|---|---|---|---|---|
| **YOLOv8s** | `1.2877 -> 0.9375` | `1.0714 -> 0.3424` | `1.1699 -> 1.0070` | `1.4625 -> 1.0515` | `1.0239 -> 0.3745` | `1.2946 -> 1.0387` |
| **YOLOv8n** | `1.2809 -> 0.9459` | `1.1948 -> 0.3484` | `1.1730 -> 1.0079` | `1.2706 -> 1.0559` | `0.9916 -> 0.3847` | `1.1888 -> 1.0355` |
| **YOLOv11s** | `1.3133 -> 0.9721` | `1.3645 -> 0.3625` | `1.1928 -> 1.0152` | `1.3984 -> 1.0582` | `1.0392 -> 0.3943` | `1.2824 -> 1.0364` |
| **YOLOv11n** | `1.2902 -> 0.9692` | `1.6564 -> 0.3661` | `1.1580 -> 1.0110` | `1.2805 -> 1.0507` | `0.8471 -> 0.3946` | `1.2088 -> 1.0295` |
| **YOLOv12n** | `1.3151 -> 0.9703` | `1.0599 -> 0.3620` | `1.1871 -> 1.0213` | `1.3353 -> 1.0528` | `0.9927 -> 0.3884` | `1.2703 -> 1.0354` |
| **YOLOv12s** | `1.3550 -> 0.9829` | `1.1157 -> 0.3671` | `1.2818 -> 1.0813` | `1.4169 -> 1.0582` | `1.0338 -> 0.3968` | `1.3537 -> 1.0815` |

### 4.3. Đối chiếu độ chính xác trên tập Validation (`2,048` ảnh) và tập Test độc lập (`1,020` ảnh)

| TT | Mô hình | Val Precision | Val Recall | Val mAP@0.5 | Val mAP@0.5:0.95 | Test Precision | Test Recall | Test F1-Score | Test mAP@0.5 | Test mAP@0.5:0.95 | Chênh lệch Test - Val (`mAP@0.5:0.95`) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **YOLOv8s** | 0.9886 | 0.9448 | **0.9677** | **0.6928** | 0.9884 | 0.9419 | 0.9646 | 0.9661 | 0.6957 | `+0.0029` |
| 2 | **YOLOv8n** | 0.9815 | 0.9458 | 0.9640 | 0.6882 | 0.9865 | 0.9450 | 0.9653 | 0.9591 | 0.6890 | `+0.0008` |
| 3 | **YOLOv11s** | 0.9853 | 0.9463 | 0.9666 | 0.6878 | 0.9848 | **0.9540** | **0.9691** | **0.9684** | **0.6969** | `+0.0090` |
| 4 | **YOLOv11n** | 0.9866 | 0.9453 | 0.9644 | 0.6886 | **0.9931** | 0.9438 | 0.9678 | 0.9641 | 0.6906 | `+0.0019` |
| 5 | **YOLOv12n** | 0.9864 | 0.9476 | 0.9658 | 0.6878 | 0.9866 | 0.9512 | 0.9686 | 0.9670 | 0.6946 | `+0.0068` |
| 6 | **YOLOv12s** | 0.9808 | **0.9524** | 0.9645 | 0.6864 | 0.9884 | 0.9411 | 0.9642 | 0.9670 | 0.6960 | `+0.0096` |

### 4.4. Phân tích Ma trận nhầm lẫn, Độ trùng khớp IoU và Tốc độ xử lý trên tập Test độc lập (`1,085` biển số)

| TT | Mô hình | Ngưỡng `conf` tối ưu F1 | TP / FP / FN (`@conf` tối ưu) | TP / FP / FN (`@conf = 0.25`) | Mean IoU | Median IoU | Suy luận thuần (ms/ảnh) | Tổng xử lý (ms/ảnh)* | FPS suy luận thuần | FPS toàn trình* |
|---:|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | **YOLOv8s** | 0.470 | `1026 / 11 / 59` | `1032 / 22 / 53` | **0.8561** | **0.8739** | 5.58 | 7.16 | 179.2 | 139.6 |
| 2 | **YOLOv8n** | 0.329 | `1024 / 17 / 61` | `1028 / 25 / 57` | 0.8536 | 0.8732 | **2.56** | 4.45 | **390.6** | 224.7 |
| 3 | **YOLOv11s** | 0.316 | **`1032 / 13 / 53`** | **`1034 / 15 / 51`** | 0.8558 | 0.8736 | 5.45 | 6.88 | 183.4 | 145.4 |
| 4 | **YOLOv11n** | 0.466 | `1023 / `**`7`**` / 62` | `1032 / 19 / 53` | 0.8546 | 0.8729 | 2.58 | **4.22** | 387.8 | **237.0** |
| 5 | **YOLOv12n** | 0.288 | `1029 / 13 / 56` | `1030 / 15 / 55` | 0.8528 | 0.8698 | 3.47 | 6.14 | 288.4 | 163.0 |
| 6 | **YOLOv12s** | 0.387 | `1023 / 11 / 62` | `1030 / 16 / 55` | 0.8554 | 0.8717 | 6.91 | 8.32 | 144.6 | 120.2 |

*\*Tổng thời gian xử lý mỗi ảnh bao gồm bước tiền xử lý (Preprocess: `0.62–0.93 ms`), suy luận mạng (Inference: `2.56–6.91 ms`) và hậu xử lý lọc hộp trùng lặp NMS (Postprocess: `0.77–1.74 ms`).*

### 4.5. Biểu đồ hội tụ huấn luyện (`Training & Validation Loss`) và các đường cong đánh giá (`Test Curves`)

Toàn bộ đồ thị diễn biến hàm mất mát (`box_loss`, `cls_loss`, `dfl_loss` trong `03_training_charts/results.png`) và 4 đường cong đánh giá trên tập kiểm thử độc lập `1,020` ảnh (`06_test_evaluation/curves/`: `BoxPR_curve`, `BoxF1_curve`, `BoxP_curve`, `BoxR_curve`) của cả 6 mô hình được hiển thị trực tiếp bên dưới.

#### 4.5.1. `YOLOv11s` — Mô hình chính được chọn (`mAP@0.5 = 0.9684`, `mAP@0.5:0.95 = 0.6969`, `F1 = 0.9691`)

![YOLOv11s Training & Validation Loss](experiments/yolo11s/03_training_charts/results.png)

| Precision–Recall (`BoxPR_curve`) | F1–Confidence (`BoxF1_curve`) |
| :---: | :---: |
| ![YOLOv11s BoxPR](experiments/yolo11s/06_test_evaluation/curves/BoxPR_curve.png) | ![YOLOv11s BoxF1](experiments/yolo11s/06_test_evaluation/curves/BoxF1_curve.png) |

| Precision–Confidence (`BoxP_curve`) | Recall–Confidence (`BoxR_curve`) |
| :---: | :---: |
| ![YOLOv11s BoxP](experiments/yolo11s/06_test_evaluation/curves/BoxP_curve.png) | ![YOLOv11s BoxR](experiments/yolo11s/06_test_evaluation/curves/BoxR_curve.png) |

#### 4.5.2. `YOLOv8s` (`mAP@0.5 = 0.9661`, `mAP@0.5:0.95 = 0.6957`, `F1 = 0.9646`)

![YOLOv8s Training & Validation Loss](experiments/yolo8s/03_training_charts/results.png)

| Precision–Recall (`BoxPR_curve`) | F1–Confidence (`BoxF1_curve`) |
| :---: | :---: |
| ![YOLOv8s BoxPR](experiments/yolo8s/06_test_evaluation/curves/BoxPR_curve.png) | ![YOLOv8s BoxF1](experiments/yolo8s/06_test_evaluation/curves/BoxF1_curve.png) |

| Precision–Confidence (`BoxP_curve`) | Recall–Confidence (`BoxR_curve`) |
| :---: | :---: |
| ![YOLOv8s BoxP](experiments/yolo8s/06_test_evaluation/curves/BoxP_curve.png) | ![YOLOv8s BoxR](experiments/yolo8s/06_test_evaluation/curves/BoxR_curve.png) |

#### 4.5.3. `YOLOv8n` (`mAP@0.5 = 0.9591`, `mAP@0.5:0.95 = 0.6890`, `F1 = 0.9653`)

![YOLOv8n Training & Validation Loss](experiments/yolo8n/03_training_charts/results.png)

| Precision–Recall (`BoxPR_curve`) | F1–Confidence (`BoxF1_curve`) |
| :---: | :---: |
| ![YOLOv8n BoxPR](experiments/yolo8n/06_test_evaluation/curves/BoxPR_curve.png) | ![YOLOv8n BoxF1](experiments/yolo8n/06_test_evaluation/curves/BoxF1_curve.png) |

| Precision–Confidence (`BoxP_curve`) | Recall–Confidence (`BoxR_curve`) |
| :---: | :---: |
| ![YOLOv8n BoxP](experiments/yolo8n/06_test_evaluation/curves/BoxP_curve.png) | ![YOLOv8n BoxR](experiments/yolo8n/06_test_evaluation/curves/BoxR_curve.png) |

#### 4.5.4. `YOLOv11n` — Mô hình nhẹ & nhanh nhất (`mAP@0.5 = 0.9641`, `Precision = 0.9931`, `237.0 FPS`)

![YOLOv11n Training & Validation Loss](experiments/yolo11n/03_training_charts/results.png)

| Precision–Recall (`BoxPR_curve`) | F1–Confidence (`BoxF1_curve`) |
| :---: | :---: |
| ![YOLOv11n BoxPR](experiments/yolo11n/06_test_evaluation/curves/BoxPR_curve.png) | ![YOLOv11n BoxF1](experiments/yolo11n/06_test_evaluation/curves/BoxF1_curve.png) |

| Precision–Confidence (`BoxP_curve`) | Recall–Confidence (`BoxR_curve`) |
| :---: | :---: |
| ![YOLOv11n BoxP](experiments/yolo11n/06_test_evaluation/curves/BoxP_curve.png) | ![YOLOv11n BoxR](experiments/yolo11n/06_test_evaluation/curves/BoxR_curve.png) |

#### 4.5.5. `YOLOv12n` (`mAP@0.5 = 0.9670`, `mAP@0.5:0.95 = 0.6946`, `F1 = 0.9686`)

![YOLOv12n Training & Validation Loss](experiments/yolo12n/03_training_charts/results.png)

| Precision–Recall (`BoxPR_curve`) | F1–Confidence (`BoxF1_curve`) |
| :---: | :---: |
| ![YOLOv12n BoxPR](experiments/yolo12n/06_test_evaluation/curves/BoxPR_curve.png) | ![YOLOv12n BoxF1](experiments/yolo12n/06_test_evaluation/curves/BoxF1_curve.png) |

| Precision–Confidence (`BoxP_curve`) | Recall–Confidence (`BoxR_curve`) |
| :---: | :---: |
| ![YOLOv12n BoxP](experiments/yolo12n/06_test_evaluation/curves/BoxP_curve.png) | ![YOLOv12n BoxR](experiments/yolo12n/06_test_evaluation/curves/BoxR_curve.png) |

#### 4.5.6. `YOLOv12s` (`mAP@0.5 = 0.9670`, `mAP@0.5:0.95 = 0.6960`, `F1 = 0.9642`)

![YOLOv12s Training & Validation Loss](experiments/yolo12s/03_training_charts/results.png)

| Precision–Recall (`BoxPR_curve`) | F1–Confidence (`BoxF1_curve`) |
| :---: | :---: |
| ![YOLOv12s BoxPR](experiments/yolo12s/06_test_evaluation/curves/BoxPR_curve.png) | ![YOLOv12s BoxF1](experiments/yolo12s/06_test_evaluation/curves/BoxF1_curve.png) |

| Precision–Confidence (`BoxP_curve`) | Recall–Confidence (`BoxR_curve`) |
| :---: | :---: |
| ![YOLOv12s BoxP](experiments/yolo12s/06_test_evaluation/curves/BoxP_curve.png) | ![YOLOv12s BoxR](experiments/yolo12s/06_test_evaluation/curves/BoxR_curve.png) |

---

## 5. Phân tích Học thuật và Lựa chọn Mô hình cho Giai đoạn 2

### 5.1. Đánh giá tính hội tụ và khả năng khái quát hóa
1. **Không xảy ra hiện tượng quá khớp (*Overfitting*):** Trên cả 6 mô hình, ba thành phần hàm mất mát (`box_loss`, `cls_loss`, `dfl_loss`) trên tập kiểm định giảm đồng pha với tập huấn luyện và đạt giá trị cực tiểu ở giai đoạn cuối (`Epoch 47–50`). Việc ngắt tăng cường ghép ảnh Mosaic từ chu kỳ 41 (`close_mosaic = 10`) tạo bước giảm rõ rệt trên `train/cls_loss` (khoảng `0.04–0.05` đơn vị giữa chu kỳ 40 và 41), giúp mô hình tinh chỉnh chính xác biên hộp giới hạn trên cấu trúc ảnh thực.
2. **Độ ổn định trên dữ liệu độc lập:** Cả 6/6 mô hình đều ghi nhận chỉ số `mAP@0.5:0.95` trên tập Test độc lập cao hơn so với tập Validation (mức chênh lệch từ `+0.0008` đến `+0.0096`), chứng tỏ trọng số thu được khái quát hóa tốt và không bị thiên lệch theo tập kiểm định.
3. **Chất lượng định vị không gian:** Giá trị `Mean IoU` của cả 6 mô hình đạt từ `0.8528` đến `0.8561` (trung vị `Median IoU` khoảng `0.870–0.874`), đảm bảo vùng biển số trích xuất (*ROI*) bám sát rìa ký tự và hạn chế nhiễu nền truyền sang Giai đoạn 2.

### 5.2. So sánh giữa hai thế hệ kiến trúc chính: `YOLOv8` và `YOLOv11`
Kết quả thực nghiệm cho thấy thế hệ **`YOLOv11` cải thiện đồng thời cả độ chính xác, chi phí tính toán và tốc độ xử lý so với `YOLOv8`** ở cả hai cấp quy mô:
- **Ở quy mô Small (`YOLOv11s` so với `YOLOv8s`):** `YOLOv11s` tăng `mAP@0.5` từ `0.9661` lên **`0.9684`**, tăng `mAP@0.5:0.95` từ `0.6957` lên **`0.6969`**, tăng `F1-Score` từ `0.9646` lên **`0.9691`** và cải thiện `Recall` từ `0.9419` lên **`0.9540`** (giảm số biển số bị bỏ sót từ `59` xuống `53` tại ngưỡng tối ưu). Đồng thời, `YOLOv11s` sử dụng ít hơn `15.3%` số tham số (`9.43M` so với `11.14M`), giảm `24.6%` khối lượng tính toán (`21.4` so với `28.4 GFLOPs`), giảm dung lượng lưu trữ (`18.28 MB` so với `21.46 MB`) và tăng tốc độ toàn trình từ `139.6 FPS` lên `145.4 FPS`.
- **Ở quy mô Nano (`YOLOv11n` so với `YOLOv8n`):** `YOLOv11n` vượt `YOLOv8n` trên cả `mAP@0.5` (`0.9641` so với `0.9591`), `mAP@0.5:0.95` (`0.6906` so với `0.6890`), `F1-Score` (`0.9678` so với `0.9653`) và đạt `Precision` cao nhất toàn cục (**`0.9931`**, chỉ phát sinh `7` dự đoán dương tính giả trên `1,020` ảnh Test), trong khi giảm `17.0%` số tham số (`2.60M` so với `3.14M`), giảm `25.6%` GFLOPs (`6.4` so với `8.6 GFLOPs`) và đạt tốc độ toàn trình cao nhất (**`237.0 FPS`**).
- **Cơ sở kiến trúc:** Việc thay thế khối tích chập `C2f` trong YOLOv8 bằng khối `C3k2` kết hợp mô-đun chú ý không gian `C2PSA` (*Cross Stage Partial with Spatial Attention*) giúp YOLOv11 tập trung tốt hơn vào vùng có cấu trúc biên dày đặc như biển số xe mà vẫn cắt giảm được tham số dư thừa.

### 5.3. Phân tích mở rộng với thế hệ `YOLOv12` (`YOLOv12n`, `YOLOv12s`)
- **Ở quy mô Nano:** `YOLOv12n` (`2.58M` tham số) khai thác hiệu quả cơ chế *Area Attention* và khối *R-ELAN*, đạt `mAP@0.5 = 0.9670`, `mAP@0.5:0.95 = 0.6946` và `F1 = 0.9686` — vượt qua cả hai mô hình Nano còn lại (`YOLOv8n`, `YOLOv11n`) và tiệm cận nhóm Small. Tuy nhiên, chi phí truy xuất bộ nhớ của cơ chế chú ý làm thời gian suy luận tăng từ `2.58 ms` (`YOLOv11n`) lên `3.47 ms` (FPS toàn trình giảm từ `237.0` xuống `163.0`) và kéo dài thời gian huấn luyện thêm `43.6%`.
- **Ở quy mô Small:** `YOLOv12s` (`9.25M` tham số, `23.2 GFLOPs`) đạt `mAP@0.5 = 0.9670` và `mAP@0.5:0.95 = 0.6960` (xếp thứ hai toàn bảng về `mAP@0.5:0.95`, nhỉnh hơn `YOLOv8s`), nhưng vẫn thấp hơn nhẹ so với `YOLOv11s` (`mAP@0.5 = 0.9684`, `mAP@0.5:0.95 = 0.6969`, `Recall = 0.9540`), đồng thời có tốc độ suy luận chậm nhất (`6.91 ms` / `120.2 FPS`) và thời gian huấn luyện lâu nhất (`154.78 phút`). Điều này cho thấy đối với bài toán phát hiện đơn lớp có hình thái hình học ổn định như biển số xe, cơ chế chú ý không gian gọn nhẹ `C2PSA` của `YOLOv11s` đạt điểm cân bằng hiệu năng – chi phí tốt hơn so với kiến trúc thiên về chú ý vùng rộng của `YOLOv12s`.

### 5.4. Giải thích kỹ thuật về Ma trận nhầm lẫn và Phân tích ca lỗi
- **Lưu ý khi đọc biểu đồ `confusion_matrix.png` sinh tự động của Ultralytics:** Trong chế độ đánh giá `val()`, Ultralytics mặc định sử dụng ngưỡng tin cậy nội bộ rất thấp (`conf = 0.001`) để tích phân đầy đủ đường cong Precision–Recall, do đó biểu đồ ma trận nhầm lẫn mặc định ghi nhận cả các dự đoán nền có điểm tin cậy thấp. Khi vận hành thực tế tại ngưỡng tối ưu F1 (`conf = 0.288–0.470` xác định từ `BoxF1_curve.png`), số lượng dương tính giả (`FP`) trên toàn bộ `1,020` ảnh kiểm thử chỉ nằm trong khoảng **`7` đến `17` hộp**.
- **Nguyên nhân các trường hợp bỏ sót (`FN = 53–62` / `1,085` đối tượng):** Qua kiểm tra trực quan các tệp dự đoán trong `06_test_evaluation/predictions/`, các đối tượng bị bỏ sót tập trung ở ba nhóm: (1) phương tiện ở khoảng cách rất xa trong cảnh ùn tắc giao thông làm kích thước biển số xuống dưới `15 × 10 px`; (2) biển số nằm sát biên ảnh bị cắt khuất một phần; và (3) một số ít biển số chụp đặc tả quá sát làm mất ngữ cảnh thân xe xung quanh.

### 5.5. Kết luận lựa chọn mô hình cho Giai đoạn 2
1. **Mô hình chính tích hợp vào Pipeline Giai đoạn 2 (Tiền xử lý ảnh + OCR):** Lựa chọn **`YOLOv11s`** (`experiments/yolo11s/01_weights/best.pt`) do đạt giá trị cao nhất trên cả 4 thước đo cốt lõi của tập Test độc lập (`mAP@0.5 = 0.9684`, `mAP@0.5:0.95 = 0.6969`, `F1 = 0.9691`, `Recall = 0.9540`), độ khít hộp cao (`Mean IoU = 0.8558`) và tốc độ đạt `145.4 FPS`, đáp ứng tốt yêu cầu xử lý video thời gian thực.
2. **Mô hình thay thế cho môi trường hạn chế phần cứng:** Lựa chọn **`YOLOv11n`** (`experiments/yolo11n/01_weights/best.pt`) với dung lượng `5.24 MB`, `6.4 GFLOPs`, `Precision = 0.9931` và tốc độ `237.0 FPS`.

---

## 6. Hướng dẫn Sử dụng và Tái lập Thực nghiệm

Kích hoạt môi trường ảo trước khi thực thi các lệnh trong PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 6.1. Tra cứu trạng thái và xuất lại bảng tổng hợp
```powershell
# Kiểm tra trạng thái hoàn thành của cả 6 mô hình
python train.py --status

# Tái xuất bảng tổng hợp CSV/Markdown và hồ sơ MODEL_README.md
python train.py --export-summary
```

### 6.2. Kiểm thử mô hình trên Video hoặc Camera
Sử dụng [test_video.py](test_video.py) (mặc định hiển thị trực tiếp kết quả suy luận trên màn hình, không sinh tệp video dư thừa trừ khi truyền tham số `--save`):

```powershell
# Kiểm thử trên video với mô hình chính YOLOv11s (ngưỡng tối ưu conf = 0.316)
python test_video.py --source "D:\duong_dan\video.mp4" --model yolo11s --conf 0.316

# Đối chiếu trên cùng video với YOLOv8s hoặc YOLOv12s
python test_video.py --source "D:\duong_dan\video.mp4" --model yolo8s --conf 0.470
python test_video.py --source "D:\duong_dan\video.mp4" --model yolo12s --conf 0.387
```

### 6.3. Huấn luyện và kiểm thử CRNN riêng

Nhánh CRNN sử dụng trực tiếp bộ dữ liệu `data_crnn.zip` (12.190 ảnh biển số cùng nhãn CSV), không cần giải nén. Mô hình CNN–BiLSTM–CTC nhận ảnh xám và hỗ trợ `0–9`, `A–Z`, `Đ`; dữ liệu được chia train/validation theo nội dung biển số để hạn chế rò rỉ ảnh trùng nhãn.

```powershell
# Huấn luyện; checkpoint tốt nhất được lưu tại checkpoints\crnn_best.pt
python train_crnn.py --data "D:\data_crnn.zip" --epochs 30 --batch-size 16

# Tiếp tục từ checkpoint lần trước (crnn_last.pt, hoặc crnn_best.pt cũ)
python train_crnn.py --data "D:\data_crnn.zip" --epochs 30 --batch-size 16 --resume

# Nhận dạng ảnh hoặc toàn bộ ảnh trong một thư mục bằng YOLO + CRNN
python test_crnn.py --source "D:\duong_dan\anh.jpg" `
    --checkpoint "checkpoints\crnn_best.pt" --model yolo11s --save-dir "output_crnn" --no-show

# Xem video hoặc webcam trực tiếp; CRNN nhận dạng mỗi track sau mỗi 5 frame
python test_crnn.py --source "D:\duong_dan\video.mp4" `
    --checkpoint "checkpoints\crnn_best.pt" --model yolo11s --ocr-interval 5
python test_crnn.py --source 0 `
    --checkpoint "checkpoints\crnn_best.pt" --model yolo11s --ocr-interval 5

# Thêm --save-video để lưu video có khung YOLO và kết quả CRNN
python test_crnn.py --source "D:\duong_dan\video.mp4" `
    --checkpoint "checkpoints\crnn_best.pt" --model yolo11s --ocr-interval 5 --save-video
```

Tiền xử lý CRNN nắn góc nghiêng và giữ nguyên biên khi xoay, tự tách/gộp biển hai dòng theo phép chiếu ngang, resize về cao `32 px`, đệm trắng đến rộng tối đa `512 px`, rồi chuẩn hóa về `[-1, 1]`. Khi có sẵn bốn góc biển theo tọa độ trong ROI, `preprocess_plate(roi, corners=...)` thực hiện warp phối cảnh trước deskew. YOLO box không chứa bốn góc, nên pipeline không tự suy đoán phối cảnh từ box; cần truyền góc từ bộ phát hiện keypoint hoặc bước định vị riêng khi cần warp.

Ảnh tiền xử lý trong lúc train được cache trong RAM ở dạng float16; mỗi batch chỉ pad tới độ rộng ảnh lớn nhất trong batch thay vì luôn chạy CNN trên toàn bộ 512 px. Mặc định cứ 10 batch (và ngay sau batch đầu tiên) sẽ in tiến độ và ETA; `--no-cache` tắt cache nếu cần giảm sử dụng RAM. `--resume` tiếp tục từ `checkpoints\crnn_last.pt` (đã lưu trạng thái optimizer sau mỗi epoch); với checkpoint cũ chỉ có `crnn_best.pt`, mô hình tiếp tục từ epoch sau nhưng optimizer được khởi tạo lại.

Trong video, YOLO tracking duy trì kết quả OCR của từng biển và mặc định chỉ chạy lại CRNN sau mỗi 5 frame cho mỗi track; nhấn `SPACE` để tạm dừng, `Q` hoặc `ESC` để thoát. `--save-video` lưu kết quả trong `output_crnn` (hoặc thư mục truyền qua `--save-dir`). Video chạy CPU vẫn có thể chậm do YOLO phân tích từng frame. Để xem đầy đủ tùy chọn, chạy `python test_crnn.py --help`; `test_easyocr.py` vẫn là pipeline video riêng cho EasyOCR.

---

## 7. Tài liệu Đề cương Báo cáo Khoa học

Đề cương chi tiết cho toàn bộ đồ án hai giai đoạn (tuân thủ cấu trúc 8 chương bắt buộc, định mức tối thiểu 40 trang nội dung chính, trích dẫn chuẩn IEEE, kèm thiết kế Khối tiền xử lý & phân đoạn ký tự ảnh biển số cổ điển, Giai đoạn 2A với nhánh Học máy tự huấn luyện ký tự `HOG + SVM / Random Forest / KNN`, và Giai đoạn 2B đối chứng 3 mô hình Deep Learning OCR tiền huấn luyện `Tesseract OCR`, `EasyOCR`, `PaddleOCR`) được trình bày tại:
- [docs/SUON_BAO_CAO_DO_AN.md](docs/SUON_BAO_CAO_DO_AN.md)
