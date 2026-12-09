# GIAI ĐOẠN 2 — NHÁNH TESSERACT OCR

Nhận dạng ký tự biển số xe hai giai đoạn: **`YOLOv11n`** (`../experiments/yolo11n/01_weights/best.pt`) → **Tiền xử lý ảnh số (OpenCV)** → **Tesseract OCR v5 (`--oem 3`)**.

## 1. Cấu trúc gọn sạch

```text
stage2_tesseract/
├── preprocess.py        # 6 bước tiền xử lý ảnh số (Resize, HSV 4 màu VN, CLAHE, Bilateral, Deskew, Adaptive + CCA)
├── ocr_tesseract.py     # Gọi Tesseract OCR (--oem 3, --psm 7/6), tách biển 2 dòng, hậu xử lý biển số VN
├── run_alpr.py          # Chạy nhận dạng cho 1 ảnh, thư mục ảnh, video (.mp4) hoặc webcam ('0')
├── evaluate.py          # Đánh giá định lượng (Exact Match, Char Acc, CER, FPS, Ablation A->F)
├── docs/
│   └── 01_LY_THUYET_TESSERACT_OCR.md   # Tài liệu lý thuyết & ôn vấn đáp
├── data/
│   └── test_images/     # Thư mục đặt ảnh kiểm thử
└── outputs/             # Ảnh dự đoán (predictions/) & ảnh 8 bước tiền xử lý (intermediate_steps/)
```

> Mọi thông số cần tinh chỉnh đều đặt gọn ngay đầu file `preprocess.py` và `ocr_tesseract.py`.

## 2. Câu lệnh chạy (từ thư mục gốc dự án)

```powershell
# 1. Chạy trên cả thư mục ảnh test_images/ (tự lưu ảnh dự đoán + ảnh 8 bước trung gian)
.\.venv\Scripts\python.exe stage2_tesseract/run_alpr.py --source stage2_tesseract/data/test_images

# 2. Chạy trên 1 ảnh cụ thể
.\.venv\Scripts\python.exe stage2_tesseract/run_alpr.py --source "duong_dan\anh.jpg"

# 3. Chạy trên video thực tế hoặc webcam ('0') — nhấn SPACE tạm dừng, Q thoát
.\.venv\Scripts\python.exe stage2_tesseract/run_alpr.py --source "C:\Users\bndt0\Downloads\Video_TestVN.mp4"

# 4. Đánh giá định lượng khi nhóm có file nhãn ground_truth.csv
.\.venv\Scripts\python.exe stage2_tesseract/evaluate.py --init-gt
.\.venv\Scripts\python.exe stage2_tesseract/evaluate.py --ablation
```
