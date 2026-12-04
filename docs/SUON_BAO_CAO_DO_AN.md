# ĐỀ CƯƠNG CHI TIẾT BÁO CÁO ĐỒ ÁN CUỐI KỲ — HỌC PHẦN XỬ LÝ ẢNH SỐ

- **Đề tài 25:** Xây dựng hệ thống nhận dạng biển số xe tự động hai giai đoạn kết hợp kỹ thuật xử lý ảnh số, học máy cổ điển và học sâu (*Two-Stage Automatic License Plate Recognition System*)
- **Quy chuẩn đáp ứng:** Tuân thủ cấu trúc 8 chương bắt buộc, dung lượng tối thiểu **40 trang** nội dung chính (không tính phần mở đầu và phụ lục), chuẩn trích dẫn **IEEE**, có mô tả thuật toán bằng mã giả (*pseudo-code*), hình ảnh minh họa từng bước xử lý, ứng dụng trình diễn thực tế và đối chiếu đầy đủ **15/15 tiêu chí trên Phiếu chấm điểm (tổng thang 330 điểm)**.

---

## PHẦN A. KIẾN TRÚC HỆ THỐNG VÀ PHƯƠNG PHÁP TIẾP CẬN

Hệ thống được thiết kế theo mô hình nối tiếp hai giai đoạn, kết hợp chặt chẽ giữa **Học sâu phát hiện đối tượng**, **Kỹ thuật xử lý ảnh số cổ điển**, **Học máy cổ điển tự huấn luyện phân loại ký tự** và **Học sâu OCR tiền huấn luyện**:
1. **Giai đoạn 1 — Phát hiện vùng biển số (*License Plate Detection*):** Triển khai một phương pháp xử lý ảnh cổ điển làm cơ sở tham chiếu (*baseline*), đồng thời tự huấn luyện và đối chứng công bằng **6 mô hình thuộc họ YOLO** (`YOLOv8s`, `YOLOv8n`, `YOLOv11s`, `YOLOv11n`, `YOLOv12n`, `YOLOv12s`) trên cùng tập dữ liệu `10,125` ảnh để lựa chọn mô hình tối ưu dựa trên số liệu thực nghiệm (`YOLOv11s`).
2. **Khối Trích xuất và Tiền xử lý ảnh biển số (*Classical Image Processing Module*):** Tiếp nhận vùng ảnh biển số cắt ra (*ROI*) từ mô hình phát hiện tốt nhất (`YOLOv11s`) và áp dụng chuỗi biến đổi xử lý ảnh số (nội suy Bicubic, cân bằng sáng cục bộ CLAHE, lọc song phương Bilateral, hiệu chỉnh góc nghiêng bằng biên Canny và biến đổi Hough, phân ngưỡng thích nghi/Otsu, phép toán hình thái học và phân đoạn tách ký tự bằng thành phần liên thông CCA) nhằm chuẩn hóa chất lượng ảnh đầu vào cho cả hai nhánh nhận dạng ở Giai đoạn 2.
3. **Giai đoạn 2 — Nhận dạng ký tự và trích xuất chuỗi biển số (2 nhánh đối chứng):**
   - **Nhánh 2A — Học máy cổ điển tự huấn luyện (*Supervised Machine Learning*):** Tách từng ký tự từ ảnh biển số đã tiền xử lý bằng phân tích thành phần liên thông (*Connected Components Analysis — CCA*), chuẩn hóa kích thước ký tự, trích xuất vector đặc trưng xử lý ảnh **HOG (*Histogram of Oriented Gradients*)**, sau đó tự huấn luyện và đối chứng các mô hình học máy (**`SVM`**, **`Random Forest`**, **`KNN`**) trên tập dữ liệu ký tự (`0–9`, `A–Z`) để dự đoán từng ký tự và ghép chuỗi.
   - **Nhánh 2B — Ba mô hình học sâu OCR tiền huấn luyện (*Pretrained Deep Learning OCR*):** Áp dụng trực tiếp ba mô hình **`Tesseract OCR`**, **`EasyOCR`** và **`PaddleOCR`** lên ảnh biển số đã qua tiền xử lý (không cần huấn luyện lại từ đầu, các mô hình tự phát hiện vùng chữ và giải mã chuỗi văn bản) để so sánh hiệu năng, tốc độ và mức độ phụ thuộc vào tiền xử lý ảnh.
4. **Khối Hậu xử lý chuỗi ký tự (*Format-Aware Post-Processing*):** Làm sạch chuỗi đầu ra từ cả hai nhánh và áp dụng quy tắc biểu thức chính quy (*Regex*) hiệu chỉnh các cặp ký tự dễ nhầm lẫn theo vị trí quy ước của biển số.

```text
[Ảnh tĩnh / Luồng Video / Camera đầu vào]
         │
         ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ GIAI ĐOẠN 1: PHÁT HIỆN VÙNG BIỂN SỐ (HUẤN LUYỆN & ĐỐI CHỨNG TRỰC TIẾP)     │
│  • Phương pháp tham chiếu cổ điển (Baseline):                              │
│      Grayscale -> Bilateral Filter -> Canny Edge -> Morphology -> Contour  │
│  • Thực nghiệm đối chứng 6 mô hình YOLO tự huấn luyện (50 epochs, seed=0): │
│      - Nhóm chính: YOLOv8s, YOLOv8n, YOLOv11s, YOLOv11n                    │
│      - Nhóm mở rộng: YOLOv12n, YOLOv12s                                    │
│  -> Lựa chọn mô hình chính: YOLOv11s (mAP@0.5 = 0.9684, FPS = 145.4)       │
└────────────────────────────────────────────────────────────────────────────┘
         │  (Trích xuất vùng quan tâm ROI kèm biên đệm an toàn 3%)
         ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ KHỐI TIỀN XỬ LÝ ẢNH BIỂN SỐ (XỬ LÝ ẢNH SỐ CỔ ĐIỂN)                         │
│  1. Chuẩn hóa kích thước: Nội suy Bicubic nếu chiều cao ROI < 64 px        │
│  2. Tăng cường tương phản cục bộ: Không gian xám / CIE LAB + CLAHE         │
│  3. Khử nhiễu bảo toàn cạnh: Bộ lọc song phương (Bilateral Filter)         │
│  4. Hiệu chỉnh hình học (Deskewing): Biên Canny + Biến đổi Hough           │
│     -> Phép biến đổi Affine xoay thẳng biển số -> thu được ảnh ROI_enh     │
│  5. Nhị phân hóa & Hình thái học:                                          │
│     Ngưỡng thích nghi Gaussian / Otsu + Opening/Closing -> thu được ROI_bin│
└────────────────────────────────────────────────────────────────────────────┘
         │
         ├─────────────────────────────────────────┐
         ▼                                         ▼
┌───────────────────────────────────────┐ ┌───────────────────────────────────────┐
│ GIAI ĐOẠN 2A: NHÁNH HỌC MÁY (ML)      │ │ GIAI ĐOẠN 2B: 3 MÔ HÌNH HỌC SÂU OCR   │
│ TỰ HUẤN LUYỆN PHÂN LOẠI KÝ TỰ         │ │ TIỀN HUẤN LUYỆN (TRÍCH XUẤT CHUỖI)    │
│  • Phân đoạn tách từng ký tự từ       │ │  1. Tesseract OCR (Baseline OCR:      │
│    ROI_bin bằng CCA + lọc hình học    │ │     LSTM tiền huấn luyện trên ROI_bin)│
│    + sắp xếp thứ tự (biển 1 & 2 dòng) │ │  2. EasyOCR (Pretrained DL:           │
│  • Chuẩn hóa ký tự 32×32 px & trích   │ │     CRAFT + CRNN BiLSTM-CTC trên      │
│    đặc trưng hướng gradient HOG       │ │     ảnh tăng cường ROI_enh)           │
│  • Tự huấn luyện & đối chứng ML:      │ │  3. PaddleOCR (Pretrained PP-OCRv4:   │
│    SVM (RBF/Linear), Random Forest,   │ │     DBNet + SVTR-LCNet CTC trên       │
│    KNN -> dự đoán & ghép chuỗi        │ │     ảnh tăng cường ROI_enh)           │
└───────────────────────────────────────┘ └───────────────────────────────────────┘
         │                                         │
         └────────────────────┬────────────────────┘
                              ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ KHỐI HẬU XỬ LÝ CHUỖI KÝ TỰ (POST-PROCESSING)                               │
│  • Loại bỏ nhiễu ký tự đặc biệt và chuẩn hóa định dạng chuỗi               │
│  • Hiệu chỉnh lỗi nhận dạng theo vị trí quy ước của biển số (Regex):       │
│    Vị trí chữ số: O/D -> 0, I/L -> 1, Z -> 2, S -> 5, B -> 8               │
│    Vị trí chữ cái: 0 -> O, 8 -> B, 5 -> S                                  │
└────────────────────────────────────────────────────────────────────────────┘
         │
         ▼
[Xuất kết quả nhận dạng + Hiển thị trực quan ảnh trung gian từng bước xử lý]
```

---

## PHẦN B. BẢNG ĐỐI CHIẾU ĐỀ CƯƠNG VỚI PHIẾU CHẤM ĐIỂM (330 ĐIỂM)

| Mã mục | Nội dung đánh giá theo Phiếu điểm (Thang điểm) | Chương / Mục tương ứng trong Báo cáo |
|---|---|---|
| **1.1** (20đ) | Phân tích bài toán, đặc điểm ảnh đầu vào, sơ đồ pipeline tổng thể | Chương 3 (3.1, 3.2) & Chương 4 (4.1) |
| **1.2** (20đ) | Cài đặt tiền xử lý & tăng cường ảnh, minh họa trước/sau, giải thích lý do | Chương 3 (3.4) & Chương 4 (4.3) |
| **1.3** (30đ) | Cài đặt mô hình chính (YOLO, trích đặc trưng HOG + ML tự train, 3 OCR), nguyên lý & tham số | Chương 2 (2.3, 2.4) & Chương 4 (4.2, 4.4) |
| **1.4** (20đ) | Đề xuất & triển khai cải tiến kết hợp xử lý ảnh cổ điển với học máy/học sâu | Chương 4 (4.3, 4.5) & Chương 5 (5.4) |
| **1.5** (20đ) | Xây dựng chương trình demo nạp ảnh/video/camera, hiển thị ảnh trung gian | Chương 6 (6.1 – 6.3) |
| **2.1** (20đ) | Xây dựng bộ dữ liệu (biển số GĐ1 & tập ký tự GĐ2): nguồn, số lượng, nhãn, phân bố | Chương 3 (3.2, 3.3) |
| **2.2** (25đ) | Thực nghiệm bằng độ đo chuẩn (IoU, mAP; Acc/P/R/F1 mức ký tự; Exact Match, CER, FPS) | Chương 5 (5.1, 5.2, 5.3) |
| **2.3** (20đ) | Phân tích định lượng và định tính (ma trận nhầm lẫn GĐ1 & ký tự, ca đúng/sai, nguyên nhân) | Chương 5 (5.5) |
| **2.4** (20đ) | Đối sánh với phương pháp tham chiếu (xử lý ảnh cổ điển, Tesseract gốc, ML chưa tiền xử lý) | Chương 5 (5.2, 5.3) |
| **2.5** (25đ) | Đánh giá độ bền vững (ánh sáng yếu, nhiễu, nghiêng, biển số VN) & Ablation Study | Chương 5 (5.4, 5.6) |
| **3.1–3.5** (110đ) | Đầy đủ cấu trúc, tối thiểu 40 trang, bảng/hình đánh số rõ, trích dẫn IEEE | Toàn bộ báo cáo (Chương 1 – Chương 8) |

---

## PHẦN C. ĐỀ CƯƠNG CHI TIẾT CÁC CHƯƠNG (DỰ KIẾN 48 – 55 TRANG NỘI DUNG CHÍNH)

### CÁC TRANG ĐẦU BÁO CÁO *(Không tính vào số trang nội dung chính)*
- Trang bìa chính và trang phụ bìa theo quy định trình bày của nhà trường.
- Bảng phân công nhiệm vụ và xác nhận đóng góp của từng thành viên trong nhóm.
- Lời cảm ơn.
- Mục lục, Danh mục hình vẽ, Danh mục bảng biểu, Danh mục ký hiệu và chữ viết tắt (*ALPR, ANPR, BiLSTM, CCA, CER, CLAHE, CRNN, CTC, DBNet, DFL, FPS, HOG, IoU, KNN, mAP, ML, NMS, OCR, RBF, RF, ROI, SVM, SVTR, YOLO*).
- Tóm tắt báo cáo (*Abstract*) bằng tiếng Việt và tiếng Anh (khoảng 150 – 250 từ).

---

### CHƯƠNG 1. GIỚI THIỆU ĐỀ TÀI *(Dự kiến: 3 – 4 trang)*
- **1.1. Đặt vấn đề và bối cảnh ứng dụng**
  - Vai trò của hệ thống nhận dạng biển số xe tự động trong quản lý bãi đỗ xe thông minh, thu phí điện tử không dừng (ETC), kiểm soát ra vào và giám sát trật tự giao thông.
  - Các yếu tố gây suy giảm chất lượng ảnh trong môi trường thực tế: biến thiên cường độ chiếu sáng (ban đêm, chói đèn pha, bóng râm), biến dạng hình học do góc đặt camera nghiêng, hiện tượng nhòe chuyển động (*motion blur*), kích thước đối tượng nhỏ ở khoảng cách xa và sự khác biệt bố cục giữa biển số 1 dòng với biển số 2 dòng tại Việt Nam.
- **1.2. Mục tiêu nghiên cứu**
  - Khảo sát và huấn luyện đối chứng 6 mô hình học sâu thuộc ba thế hệ `YOLOv8`, `YOLOv11`, `YOLOv12` cùng phương pháp xử lý ảnh truyền thống nhằm xác định bộ phát hiện vùng biển số tối ưu.
  - Thiết kế mô-đun tiền xử lý ảnh vùng biển số bằng các kỹ thuật xử lý ảnh số cổ điển nhằm khôi phục độ tương phản, khử nhiễu, hiệu chỉnh góc nghiêng, nhị phân hóa và phân đoạn tách từng ký tự.
  - Xây dựng và tự huấn luyện nhánh **Học máy cổ điển (*Machine Learning*)** trên bộ dữ liệu ảnh ký tự đã qua tiền xử lý và trích xuất đặc trưng HOG (`SVM`, `Random Forest`, `KNN`), đồng thời đối chứng trực tiếp với **3 mô hình học sâu OCR tiền huấn luyện** (`Tesseract OCR`, `EasyOCR`, `PaddleOCR`) kết hợp hậu xử lý chuỗi ký tự.
  - Xây dựng phần mềm thực nghiệm cho phép kiểm thử trực tiếp trên ảnh tĩnh, tệp video và camera thời gian thực, đồng thời trực quan hóa đầy đủ ảnh trung gian của từng khâu xử lý.
- **1.3. Đối tượng và phạm vi nghiên cứu**
  - Đối tượng nghiên cứu: Ảnh phương tiện giao thông chứa biển số từ bộ dữ liệu chuẩn quốc tế (`10,125` ảnh), bộ dữ liệu ảnh ký tự biển số cho huấn luyện học máy, và tập ảnh kiểm thử mở rộng biển số xe tại Việt Nam.
  - Phạm vi giới hạn: Xử lý ảnh tĩnh và luồng video trong điều kiện biển số còn khả năng quan sát được ký tự bằng mắt thường (không bị che khuất hoàn toàn).
- **1.4. Bố cục của báo cáo** *(Giới thiệu tóm tắt nội dung từ Chương 2 đến Chương 8).*

---

### CHƯƠNG 2. TỔNG QUAN LÝ THUYẾT XỬ LÝ ẢNH SỐ, HỌC MÁY VÀ HỌC SÂU *(Dự kiến: 11 – 13 trang)*
- **2.1. Tổng quan các hướng tiếp cận nhận dạng biển số xe**
  - Lược khảo các phương pháp dựa trên đặc trưng biên, màu sắc, hình thái học truyền thống, phương pháp học máy dựa trên đặc trưng thủ công (*hand-crafted features*) và sự chuyển dịch sang kiến trúc học sâu hai giai đoạn (*Detection + OCR*) `[1]–[8]`.
- **2.2. Cơ sở lý thuyết các phép toán xử lý ảnh số cổ điển**
  - **2.2.1. Chuyển đổi không gian màu và nội suy hình ảnh:** Biến đổi `RGB -> Grayscale`, không gian màu `CIE LAB` (tách kênh độ chói `L*`), và phương pháp nội suy song lập phương (*Bicubic Interpolation*) khi phóng đại vùng ảnh nhỏ `[1]`.
  - **2.2.2. Lọc nhiễu trong miền không gian:** Nguyên lý tích chập 2 chiều, bộ lọc Gaussian, bộ lọc trung vị (*Median Filter*) và bộ lọc song phương (**Bilateral Filter**) kết hợp trọng số khoảng cách không gian với trọng số chênh lệch cường độ sáng để làm trơn vùng nhiễu mà không làm nhòe biên ký tự `[1]`.
  - **2.2.3. Tăng cường độ tương phản:** Cân bằng lược đồ xám toàn cục (*Histogram Equalization*) và thuật toán cân bằng lược đồ xám thích nghi giới hạn độ tương phản (**CLAHE** — cơ chế chia lưới cục bộ và ngưỡng cắt `clipLimit` ngăn khuếch đại nhiễu nền) `[1]`.
  - **2.2.4. Phát hiện biên và biến đổi hình học:** Thuật toán phát hiện biên **Canny** (làm trơn Gaussian, tính đạo hàm Sobel, triệt tiêu phi cực đại, phân ngưỡng trễ hai mức) `[2]`; phép biến đổi **Hough đường thẳng** (*Probabilistic Hough Line Transform*) ước lượng góc nghiêng và ma trận biến đổi **Affine** xoay chuẩn hóa biển số.
  - **2.2.5. Phân ngưỡng nhị phân, toán tử hình thái học và phân đoạn ký tự:** Thuật toán chọn ngưỡng tự động **Otsu** (cực đại hóa phương sai giữa hai lớp), phân ngưỡng thích nghi cục bộ (*Adaptive Gaussian Thresholding*), các phép co (*Erosion*), giãn (*Dilation*), mở (*Opening*), đóng (*Closing*), trích xuất đường bao (*Contour*) và phân tích thành phần liên thông (**Connected Components Analysis — CCA**) để tách riêng từng ký tự trên biển số `[1]`.
  - **2.2.6. Trích xuất đặc trưng hướng gradient HOG (*Histogram of Oriented Gradients*):** Cơ sở tính biên độ và góc hướng gradient bằng toán tử Sobel theo trục $x, y$, tổng hợp biểu đồ hướng trên từng ô (*cell*), chuẩn hóa cục bộ theo khối (*block* — chuẩn $L_2$) giúp đặc trưng hình dạng nét chữ bất biến tương đối với thay đổi cường độ sáng `[3]`.
- **2.3. Kiến trúc mạng học sâu phát hiện đối tượng họ YOLO**
  - Nguyên lý phát hiện một giai đoạn không dùng hộp neo (*Anchor-Free One-Stage Detector*), cấu trúc 3 phần Backbone – Neck (FPN/PAN) – Decoupled Head và thuật toán lọc hộp trùng lặp **Non-Maximum Suppression (NMS)**.
  - Đặc trưng kiến trúc **YOLOv8** (khối `C2f`, cơ chế gán nhãn động *Task-Aligned Assigner*, tổ hợp hàm mất mát CIoU + DFL + BCE) `[8]`.
  - Đặc trưng kiến trúc **YOLOv11** (khối `C3k2` tối ưu tham số, khối chú ý không gian `C2PSA` tăng khả năng tập trung vào vùng đối tượng kích thước nhỏ) `[9]`.
  - Đặc trưng kiến trúc **YOLOv12** (cơ chế chú ý phân vùng *Area Attention* và khối tổng hợp đặc trưng *R-ELAN*) `[10]`.
- **2.4. Cơ sở lý thuyết các mô hình nhận dạng ký tự ở Giai đoạn 2**
  - **2.4.1. Nhánh Học máy cổ điển (*Machine Learning*) tự huấn luyện trên đặc trưng HOG:**
    - **Máy vector hỗ trợ (SVM — *Support Vector Machine*):** Bài toán tối ưu tìm siêu phẳng phân tách có lề cực đại (*maximum margin*), biến bù lỗi mềm (*soft margin* $C$), thủ thuật hàm nhân (*Kernel Trick*: Linear và RBF $K(x, x') = \exp(-\gamma \|x - x'\|^2)$) và chiến lược phân loại đa lớp *One-vs-One / One-vs-Rest* `[4]`.
    - **Rừng ngẫu nhiên (*Random Forest*):** Cơ chế tổng hợp nhiều cây quyết định độc lập (*Bagging* kết hợp chọn ngẫu nhiên tập con đặc trưng tại mỗi nút chia dựa trên chỉ số *Gini* hoặc *Entropy*) giúp giảm phương sai và chống quá khớp `[5]`.
    - **Thuật toán $k$ láng giềng gần nhất (*k-Nearest Neighbors — KNN*):** Nguyên lý phân loại phi tham số dựa trên khoảng cách Euclid/Manhattan có trọng số trong không gian đặc trưng HOG.
  - **2.4.2. Nhánh Ba mô hình Học sâu OCR tiền huấn luyện (*Pretrained Deep Learning OCR*):**
    - Cơ chế nhận dạng chuỗi văn bản hiện đại: Phát hiện vùng chữ (*Text Detection*) -> Mô hình hóa chuỗi (*Sequence Modeling*) -> Giải mã không cần phân đoạn ký tự rời bằng hàm **CTC (*Connectionist Temporal Classification*)** `[6]`.
    - **Tesseract OCR:** Sự kết hợp giữa quy trình nhị phân hóa, phân tích bố cục dòng ký tự cổ điển và mạng bộ nhớ dài–ngắn hai chiều (**LSTM**) `[11]`.
    - **EasyOCR:** Kiến trúc nối tiếp gồm mạng **CRAFT** (*Character Region Awareness for Text Detection*) phát hiện tọa độ vùng chữ và mạng **CRNN** (`ResNet/VGG + BiLSTM + CTC`) nhận dạng nội dung chuỗi `[6], [7], [12]`.
    - **PaddleOCR (PP-OCRv4):** Kiến trúc gọn nhẹ gồm mạng phân đoạn khả vi **DBNet** phát hiện vùng chữ, bộ phân loại hướng văn bản và mạng nhận dạng lai **SVTR-LCNet** kết hợp giải mã CTC `[13]`.
  - **Bảng 2.1.** Tổng hợp so sánh bản chất kiến trúc, yêu cầu dữ liệu huấn luyện, cơ chế tách ký tự và loại ảnh đầu vào của Nhánh ML tự huấn luyện (`HOG + SVM / RF / KNN`) với ba mô hình học sâu OCR (`Tesseract OCR`, `EasyOCR`, `PaddleOCR`).
- **2.5. Các độ đo đánh giá thực nghiệm**
  - Định nghĩa và công thức tính toán cho từng bài toán con:
    - **Phát hiện đối tượng (Giai đoạn 1):** Độ giao trên hợp (`IoU`), `Precision`, `Recall`, `F1-Score`, `AP`, `mAP@0.5`, `mAP@0.5:0.95`.
    - **Phân loại ký tự (Giai đoạn 2A — ML):** `Accuracy`, `Macro Precision`, `Macro Recall`, `Macro F1-Score` và ma trận nhầm lẫn đa lớp (*Multi-class Confusion Matrix*).
    - **Nhận dạng chuỗi toàn trình (Giai đoạn 2A & 2B End-to-End):** Tỷ lệ khớp chính xác toàn biển số (*Plate Exact Match Accuracy*), độ chính xác mức ký tự (*Character Accuracy*), tỷ lệ lỗi ký tự (`CER` dựa trên khoảng cách chỉnh sửa Levenshtein) và tốc độ xử lý (`ms/ảnh`, `FPS`).

---

### CHƯƠNG 3. PHÂN TÍCH BÀI TOÁN VÀ XÂY DỰNG BỘ DỮ LIỆU *(Dự kiến: 6 – 8 trang)*
- **3.1. Phát biểu bài toán và phân tích đặc trưng ảnh đầu vào**
  - Xác định rõ dữ liệu đầu vào, kết quả đầu ra và các ràng buộc kỹ thuật của hệ thống hai giai đoạn.
  - Phân tích phân bố kích thước, tỷ lệ khung hình, màu sắc và các dạng suy giảm chất lượng thường gặp trên ảnh biển số thực tế.
- **3.2. Bộ dữ liệu Giai đoạn 1 — Phát hiện vùng biển số**
  - Nguồn gốc dữ liệu (*License Plate Recognition v11 — Roboflow Universe*, giấy phép `CC BY 4.0`) `[14]`, quy trình kiểm tra tính toàn vẹn cặp ảnh–nhãn và chuẩn hóa cấu hình `data.yaml`.
  - **Bảng 3.1. Thống kê quy mô và phân bố bộ dữ liệu phát hiện biển số:**
    - Tổng số `10,125` ảnh `.jpg` không gian màu `RGB`: Tập `Train` gồm `7,057` ảnh (`69.70%`, `7,357` biển số, `5` ảnh nền); Tập `Validation` gồm `2,048` ảnh (`20.23%`, `2,195` biển số, `3` ảnh nền); Tập `Test` độc lập gồm `1,020` ảnh (`10.07%`, `1,085` biển số, `1` ảnh nền). Tổng cộng `10,637` đối tượng (`1.05` biển số/ảnh).
    - Kích thước ảnh biến thiên từ `90 × 86 px` đến `5,568 × 4,608 px` (kích thước trung bình `577 × 407 px`; độ phân giải phổ biến nhất `472 × 303 px` chiếm `73.02%`).
  - **Hình 3.1.** Biểu đồ thống kê phân bố vị trí tâm và kích thước hộp giới hạn của tập huấn luyện (`labels.jpg`).
  - **Hình 3.2.** Minh họa một số mẫu ảnh và nhãn hộp giới hạn thực tế trong các điều kiện khoảng cách và góc chụp khác nhau.
- **3.3. Bộ dữ liệu Giai đoạn 2 — Dữ liệu ký tự huấn luyện Học máy và Tập kiểm thử OCR**
  - **3.3.1. Bộ dữ liệu ảnh ký tự đơn lẻ (phục vụ tự huấn luyện Nhánh Machine Learning — `SVM`, `Random Forest`, `KNN`):**
    - Nguồn gốc và quy trình xây dựng: Mô tả nguồn bộ dữ liệu ký tự biển số (`Kaggle / GitHub` và/hoặc trích xuất trực tiếp từ vùng biển số qua pipeline tiền xử lý + tách thành phần liên thông CCA có rà soát nhãn thủ công).
    - **Bảng 3.2. Đặc tả bộ dữ liệu ký tự huấn luyện Học máy:** Số lượng lớp (`[30–36]` lớp ký tự `0–9` và `A–Z`), định dạng ảnh (`.jpg/.png`), kích thước chuẩn hóa (`32 × 32 px`), tổng số ảnh ký tự `[Điền số lượng thực tế]`, tỷ lệ chia phân tầng (*Stratified Split*) `Train / Validation / Test` (`70% / 15% / 15%` hoặc `80% / 10% / 10%`).
    - **Hình 3.3.** Biểu đồ phân bố số lượng mẫu theo từng lớp ký tự và ảnh mẫu minh họa các lớp dễ nhầm lẫn (`0/O`, `1/I`, `2/Z`, `5/S`, `8/B`).
  - **3.3.2. Tập dữ liệu kiểm thử toàn trình End-to-End (đối chứng Nhánh ML và 3 mô hình OCR trên cùng dữ liệu):**
    - Trích xuất mẫu từ tập kiểm thử độc lập kết hợp thu thập bổ sung ảnh biển số Việt Nam thực tế (gồm cả biển dài 1 dòng và biển vuông 2 dòng), gán nhãn chuỗi ký tự chuẩn (*Ground Truth Text*).
    - **Bảng 3.3. Thống kê phân nhóm tập kiểm thử End-to-End:** Số lượng mẫu `[Điền số lượng thực tế, ví dụ: 150 – 300 ảnh]` chia theo 5 kịch bản (điều kiện tiêu chuẩn ban ngày, thiếu sáng/ban đêm, ảnh mờ/nhiễu, góc nghiêng lớn hơn $20^\circ$, và tập biển số Việt Nam thực tế).
- **3.4. Tiền xử lý và tăng cường dữ liệu**
  - Giai đoạn 1: Giải thích vai trò của *Letterbox Resize* `640 × 640`, chuẩn hóa `[0, 1]`, biến đổi màu HSV, ghép ảnh Mosaic (kèm cơ chế ngắt Mosaic ở 10 chu kỳ cuối) và lý do bật lật ngang (`fliplr = 0.5`) nhưng tắt lật dọc (`flipud = 0.0`).
  - Giai đoạn 2: Quy trình tạo các đầu ra chuyên biệt sau khi cắt vùng biển số — ảnh xám tăng cường tương phản và hiệu chỉnh góc nghiêng (`ROI_enh`) cho `EasyOCR`/`PaddleOCR`; ảnh nhị phân làm sạch hình thái học (`ROI_bin`) cho `Tesseract OCR`; và ảnh từng ký tự tách rời chuẩn hóa `32 × 32 px` (kèm tăng cường dữ liệu nhẹ như xoay $\pm 5^\circ$, dịch chuyển, thêm nhiễu nhẹ nếu cần cân bằng lớp) cho nhánh **Machine Learning tự huấn luyện**.
  - **Hình 3.4.** Minh họa trực quan lô ảnh tăng cường dữ liệu Giai đoạn 1 (`train_batch0.jpg`) và chuỗi biến đổi tiền xử lý + tách ký tự ở Giai đoạn 2.

---

### CHƯƠNG 4. PHƯƠNG PHÁP ĐỀ XUẤT VÀ THIẾT KẾ HỆ THỐNG *(Dự kiến: 10 – 12 trang)*
- **4.1. Kiến trúc tổng thể của hệ thống đề xuất**
  - **Hình 4.1.** Sơ đồ khối luồng dữ liệu toàn trình của hệ thống nhận dạng biển số hai giai đoạn (thể hiện rõ 2 nhánh GĐ2: ML tự huấn luyện và 3 mô hình OCR).
  - Bảng đặc tả chi tiết dữ liệu đầu vào, phép biến đổi và dữ liệu đầu ra của từng khối chức năng.
  - **Thuật toán 4.1 (Mã giả mô tả quy trình tổng thể):**
    ```text
    Algorithm 1: Two-Stage Automatic License Plate Recognition Pipeline
    Input : Raw RGB image I, Trained detector M_det (YOLOv11s),
            Recognizer mode M_rec ∈ {ML_SVM, ML_RF, ML_KNN, Tesseract, EasyOCR, PaddleOCR}, threshold τ
    Output: List of (BoundingBox, RecognizedText, Confidence, IntermediateImages)

    1. I_norm ← LetterboxResize(I, 640 × 640) / 255.0
    2. Detections ← NonMaxSuppression(M_det(I_norm), conf_thresh = τ)
    3. Outputs ← []
    4. For each (bbox, conf_det) in Detections do:
    5.     ROI ← CropWithMargin(I, bbox, margin_ratio = 0.03)
    6.     (ROI_enh, ROI_bin, Chars, StepImages) ← PreprocessAndSegmentPlate(ROI)   // Algorithm 2
    7.     If M_rec ∈ {ML_SVM, ML_RF, ML_KNN} then:                                 // Nhánh 2A: ML tự train
    8.         raw_str ← ""
    9.         scores  ← []
    10.        For each char_img in Chars do:
    11.            feat ← ExtractHOGFeature(char_img)
    12.            (ch, prob) ← M_rec.PredictWithProb(feat)
    13.            raw_str ← raw_str + ch; Append prob to scores
    14.        End For
    15.        conf_rec ← Mean(scores)
    16.    Else If M_rec == Tesseract then:                                         // Nhánh 2B: 3 models OCR
    17.        (raw_str, conf_rec) ← TesseractOCR(ROI_bin, psm = 6/7, whitelist = "0-9A-Z")
    18.    Else If M_rec == EasyOCR then:
    19.        (raw_str, conf_rec) ← EasyOCR(ROI_enh, allowlist = "0-9A-Z")
    20.    Else If M_rec == PaddleOCR then:
    21.        (raw_str, conf_rec) ← PaddleOCR(ROI_enh)
    22.    End If
    23.    clean_str ← FormatAwarePostProcess(raw_str)
    24.    Append (bbox, clean_str, conf_det × conf_rec, StepImages) to Outputs
    25. End For
    26. Return Outputs
    ```
- **4.2. Thiết kế Giai đoạn 1 — Phát hiện vùng biển số**
  - **4.2.1. Phương pháp tham chiếu dựa trên xử lý ảnh cổ điển (*Classical Baseline*):** Trình bày chuỗi xử lý `Grayscale -> Bilateral Filter -> Canny Edge -> Morphological Closing -> Contour Aspect-Ratio & Area Filtering` kèm mã giả Thuật toán 4.2.
  - **4.2.2. Thiết kế thực nghiệm đối chứng 6 mô hình YOLO (`YOLOv8s`, `YOLOv8n`, `YOLOv11s`, `YOLOv11n`, `YOLOv12n`, `YOLOv12s`):**
    - Cơ sở lựa chọn hai cấp kích thước Nano (`n`) và Small (`s`) để đánh giá sự đánh đổi giữa tốc độ suy luận và độ chính xác định vị.
    - Quy trình học chuyển giao (*Transfer Learning*) từ tập trọng số COCO và kiểm soát tính công bằng thực nghiệm (`seed = 0`, `epochs = 50`, `imgsz = 640`, `AdamW`, `nbs = 64`).
- **4.3. Thiết kế Khối trích xuất, tiền xử lý ảnh biển số và phân đoạn tách ký tự**
  - Phân tích cơ sở toán học và lý do lựa chọn tham số cho từng bước xử lý:
    1. Trích xuất vùng quan tâm kèm biên đệm `3%` tránh mất nét ký tự ngoài cùng và nội suy **Bicubic** khi chiều cao ảnh nhỏ hơn `64 px`.
    2. Cân bằng lược đồ xám cục bộ **CLAHE** (`clipLimit = 2.0`, `tileGridSize = 8 × 8`).
    3. Khử nhiễu bảo toàn cạnh bằng **Bilateral Filter** (`d = 9`, `sigmaColor = 75`, `sigmaSpace = 75`).
    4. Ước lượng và hiệu chỉnh góc nghiêng (**Deskewing**) dựa trên biên **Canny** (`50, 150`), biến đổi **Hough** xác định góc trung vị của các đoạn thẳng dài và phép xoay **Affine** -> tạo `ROI_enh`.
    5. Phân ngưỡng thích nghi Gaussian / **Otsu** kết hợp phép đóng/mở hình thái học (nhân cấu trúc `3 × 3`) -> tạo ảnh nhị phân `ROI_bin`.
    6. **Phân đoạn tách ký tự (phục vụ Nhánh 2A — ML):** Áp dụng **Connected Components Analysis (CCA)** trên `ROI_bin` (đảm bảo ký tự trắng trên nền đen), lọc thành phần theo tỷ lệ chiều cao (`h_ratio ∈ [0.30, 0.90]`), tỷ lệ khung hình (`w/h ∈ [0.15, 1.0]`) và diện tích tối thiểu để loại đinh ốc/khung viền; sắp xếp thứ tự ký tự từ trên xuống dưới (nếu biển 2 dòng dựa trên phân cụm tọa độ tâm $y$) và từ trái sang phải; đệm viền vuông bảo toàn tỷ lệ và chuẩn hóa về `32 × 32 px`.
  - **Thuật toán 4.3 (Mã giả mô tả quy trình tiền xử lý, hiệu chỉnh góc nghiêng và tách ký tự):**
    ```text
    Algorithm 2: License Plate Enhancement, Deskewing, Binarization & Character Segmentation
    Input : Cropped RGB region ROI
    Output: Enhanced image ROI_enh, Binary image ROI_bin, Ordered char list Chars, Dict StepImages

    1.  If height(ROI) < 64 then ROI ← BicubicInterpolate(ROI, scale = 64 / height(ROI))
    2.  Gray ← ConvertRGBToGray(ROI)
    3.  Enh  ← ApplyCLAHE(Gray, clipLimit = 2.0, tileGridSize = 8 × 8)
    4.  Den  ← BilateralFilter(Enh, d = 9, sigma_color = 75, sigma_space = 75)
    5.  Edges ← CannyEdgeDetector(Den, low_thresh = 50, high_thresh = 150)
    6.  Lines ← ProbabilisticHoughLines(Edges)
    7.  θ ← MedianAngleOfHorizontalCandidates(Lines, max_abs_angle = 35°)
    8.  ROI_enh ← RotateImageAffine(Den, angle = -θ, borderMode = Replicate)
    9.  Bin_raw ← AdaptiveGaussianThreshold(ROI_enh, blockSize = 19, C = 5)
    10. ROI_bin ← MorphologicalOpenAndClose(Bin_raw, kernel = 3 × 3)
    11. Components ← ConnectedComponentsWithStats(InvertIfDarkText(ROI_bin))
    12. ValidBoxes ← FilterGeometricConstraints(Components, h_ratio, aspect_ratio, area)
    13. SortedBoxes ← SortSingleOrTwoRowReadingOrder(ValidBoxes)
    14. Chars ← [PadSquareAndResize(Crop(ROI_bin, b), 32 × 32) for b in SortedBoxes]
    15. Record (Gray, Enh, Den, Edges, ROI_enh, ROI_bin, SortedBoxes, Chars) into StepImages
    16. Return ROI_enh, ROI_bin, Chars, StepImages
    ```
  - **Hình 4.2.** Chuỗi hình ảnh kết quả thực tế qua từng bước của Thuật toán 2 (bao gồm cả hộp tách ký tự CCA và chuỗi ảnh ký tự `32 × 32 px`) trên mẫu biển số nghiêng và thiếu sáng.
- **4.4. Thiết kế Giai đoạn 2 — Nhánh Học máy tự huấn luyện và 3 Mô hình học sâu OCR**
  - **4.4.1. Nhánh 2A — Trích xuất đặc trưng xử lý ảnh và tự huấn luyện mô hình Học máy (ML):**
    - Quy trình tiền xử lý thống nhất trên tập ảnh ký tự huấn luyện (nhị phân hóa Otsu / làm sạch hình thái học / đệm vuông giữ tỷ lệ `32 × 32 px`) trước khi trích xuất đặc trưng.
    - Cấu hình bộ trích xuất đặc trưng **HOG** (`orientations = 9`, `pixels_per_cell = (4, 4)` hoặc `(8, 8)`, `cells_per_block = (2, 2)`, `block_norm = 'L2-Hys'`), phân tích số chiều vector đặc trưng và chuẩn hóa đặc trưng (`StandardScaler`).
    - Thiết kế huấn luyện và tìm kiếm siêu tham số tối ưu (*k-fold Cross-Validation / GridSearchCV*) cho 3 thuật toán học máy:
      - **SVM (Kernel RBF & Linear):** Tinh chỉnh siêu tham số phạt `C` và hệ số nhân `gamma`, bật ước lượng xác suất (`probability = True`) để tính độ tin cậy chuỗi.
      - **Random Forest:** Tinh chỉnh số lượng cây `n_estimators`, độ sâu tối đa `max_depth` và `max_features`.
      - **KNN:** Tinh chỉnh số láng giềng `n_neighbors`, hàm trọng số (`distance` vs `uniform`) và độ đo khoảng cách.
    - Thiết lập thí nghiệm đối chứng: huấn luyện cùng mô hình ML trên **ảnh ký tự thô (pixel phẳng)** so với **ảnh đã qua tiền xử lý XLAS + đặc trưng HOG** để chứng minh vai trò của xử lý ảnh số.
  - **4.4.2. Nhánh 2B — Tích hợp và chuẩn hóa 3 mô hình học sâu OCR tiền huấn luyện:**
    - **Tesseract OCR (Baseline):** Cấu hình `--oem 3`, chế độ phân trang `--psm 7` (biển 1 dòng) / `--psm 6` (biển 2 dòng), giới hạn bảng ký tự hợp lệ (`whitelist = 0-9A-Z`) trên đầu vào `ROI_bin`.
    - **EasyOCR:** Cấu hình `allowlist = 0-9A-Z`, chạy tăng tốc trên GPU CUDA với đầu vào `ROI_enh`, ghép nối và sắp xếp các hộp văn bản tự phát hiện theo thứ tự đọc 1 dòng và 2 dòng.
    - **PaddleOCR (PP-OCRv4):** Khởi chạy mô-đun phát hiện **DBNet** và nhận dạng **SVTR-LCNet** trên đầu vào `ROI_enh`, chuẩn hóa sắp xếp tọa độ hộp văn bản cho biển 1 dòng và 2 dòng, tổng hợp điểm tin cậy trung bình.
- **4.5. Khối hậu xử lý chuỗi ký tự dựa trên quy tắc định dạng**
  - Lọc bỏ ký tự nhiễu ngoài bảng chữ cái–chữ số và áp dụng ánh xạ sửa lỗi theo vị trí định dạng biển số (`0 <-> O/D`, `1 <-> I/L`, `2 <-> Z`, `5 <-> S`, `8 <-> B`).

---

### CHƯƠNG 5. THỰC NGHIỆM, ĐÁNH GIÁ KẾT QUẢ VÀ THẢO LUẬN *(Dự kiến: 13 – 15 trang)*
- **5.1. Môi trường cài đặt và thông số thực nghiệm**
  - **Bảng 5.1.** Cấu hình phần cứng và phiên bản thư viện thực nghiệm (`Windows 11`, `RTX 4050 Laptop GPU 6 GB VRAM`, `Python 3.12.10`, `PyTorch 2.14.1+cu126`, `CUDA 12.6`, `Ultralytics 8.4.224`, `OpenCV 5.1.0`, `scikit-learn`, `scikit-image`, `Tesseract OCR`, `EasyOCR`, `PaddleOCR`).
  - **Bảng 5.2.** Tổng hợp siêu tham số huấn luyện của 6 mô hình YOLO (GĐ1), cấu hình HOG và siêu tham số tối ưu của các mô hình ML (GĐ2A), cùng cấu hình khối tiền xử lý và 3 mô hình OCR (GĐ2B).

- **5.2. Kết quả thực nghiệm Giai đoạn 1 — Phát hiện vùng biển số**
  - **Hình 5.1.** Đồ thị diễn biến hàm mất mát (`box_loss`, `cls_loss`, `dfl_loss`) và các chỉ số kiểm định (`Precision`, `Recall`, `mAP@0.5`, `mAP@0.5:0.95`) qua 50 chu kỳ huấn luyện của 6 mô hình YOLO (trích từ `experiments/<model>/03_training_charts/results.png`).
  - **Bảng 5.3. Kết quả đối chứng phương pháp cổ điển và 6 mô hình YOLO trên tập Test độc lập (`1,020` ảnh, `1,085` biển số) — Số liệu thực nghiệm chính thức:**

| Phương pháp / Mô hình | Phân nhóm | Tham số (M) / GFLOPs | Dung lượng (MB) | Precision | Recall | F1-Score | mAP@0.5 | mAP@0.5:0.95 | Mean IoU | Suy luận / Tổng (ms/ảnh) | FPS (Thuần / Tổng) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Classical Baseline (Canny + Morph + Contour) | Tham chiếu | — | — | `[...]` | `[...]` | `[...]` | `[...]` | — | `[...]` | `[...]` | `[...]` |
| **YOLOv8s** | Chính (GĐ1) | `11.14` / `28.4` | `21.46` | `0.9884` | `0.9419` | `0.9646` | `0.9661` | `0.6957` | **0.8561** | `5.58` / `7.16` | `179.2` / `139.6` |
| **YOLOv8n** | Chính (GĐ1) | `3.14` / `8.6` | `6.19` | `0.9865` | `0.9450` | `0.9653` | `0.9591` | `0.6890` | `0.8536` | **2.56** / `4.45` | **390.6** / `224.7` |
| **YOLOv11s** *(Mô hình chính được chọn)* | Chính (GĐ1) | `9.43` / `21.4` | `18.28` | `0.9848` | **0.9540** | **0.9691** | **0.9684** | **0.6969** | `0.8558` | `5.45` / `6.88` | `183.4` / `145.4` |
| **YOLOv11n** *(Mô hình nhẹ & nhanh nhất)* | Chính (GĐ1) | `2.60` / **6.4** | **5.24** | **0.9931** | `0.9438` | `0.9678` | `0.9641` | `0.6906` | `0.8546` | `2.58` / **4.22** | `387.8` / **237.0** |
| **YOLOv12n** | Mở rộng | **2.58** / `7.4` | `5.29` | `0.9866` | `0.9512` | `0.9686` | `0.9670` | `0.6946` | `0.8528` | `3.47` / `6.14` | `288.4` / `163.0` |
| **YOLOv12s** | Mở rộng | `9.25` / `23.2` | `18.04` | `0.9884` | `0.9411` | `0.9642` | `0.9670` | `0.6960` | `0.8554` | `6.91` / `8.32` | `144.6` / `120.2` |

  - **Thảo luận kết quả Giai đoạn 1 và cơ sở lựa chọn mô hình:**
    - Phân tích sự vượt trội của `YOLOv11` so với `YOLOv8` ở cả hai quy mô (`YOLOv11s` cao hơn `YOLOv8s` trên cả `mAP@0.5`, `mAP@0.5:0.95`, `F1` và `Recall` dù giảm `15.3%` tham số và `24.6%` GFLOPs; tương tự `YOLOv11n` vượt `YOLOv8n` đồng thời đạt `Precision = 0.9931` và `237.0 FPS`).
    - Phân tích đặc tính đánh đổi của `YOLOv12`: `YOLOv12n` nâng đáng kể độ chính xác của nhóm Nano (`mAP@0.5:0.95 = 0.6946`), còn `YOLOv12s` đạt `0.6960` (đứng thứ hai toàn cục), nhưng chi phí tính toán của khối *Area Attention* làm giảm tốc độ suy luận (`120.2 FPS` ở bản `12s`) mà chưa vượt qua được `YOLOv11s` (`0.6969`, `145.4 FPS`) trên bài toán đơn lớp biển số.
    - Chốt lựa chọn **`YOLOv11s`** làm bộ phát hiện chuẩn cho Giai đoạn 2 (và `YOLOv11n` cho cấu hình ưu tiên tốc độ).

- **5.3. Kết quả thực nghiệm Giai đoạn 2 — Nhánh Học máy tự huấn luyện và 3 Mô hình học sâu OCR**
  - **5.3.1. Đánh giá phân loại ký tự đơn lẻ của Nhánh Học máy tự huấn luyện (Giai đoạn 2A):**
    - **Bảng 5.4. Kết quả đối chứng các mô hình Học máy trên tập Test ký tự (đối chiếu trước và sau tiền xử lý ảnh + đặc trưng HOG):**

| Mô hình Học máy (Giai đoạn 2A) | Tiền xử lý XLAS & Đặc trưng | Accuracy (%) | Macro Precision | Macro Recall | Macro F1-Score | Thời gian (ms/ký tự) | Dung lượng mô hình (MB) |
|---|---|---:|---:|---:|---:|---:|---:|
| **SVM (RBF)** *(Đối chứng chưa dùng HOG)* | Pixel phẳng (chưa tiền xử lý) | `[...]` | `[...]` | `[...]` | `[...]` | `[...]` | `[...]` |
| **KNN** | Tiền xử lý XLAS + Đặc trưng **HOG** | `[...]` | `[...]` | `[...]` | `[...]` | `[...]` | `[...]` |
| **Random Forest** | Tiền xử lý XLAS + Đặc trưng **HOG** | `[...]` | `[...]` | `[...]` | `[...]` | `[...]` | `[...]` |
| **SVM (Linear)** | Tiền xử lý XLAS + Đặc trưng **HOG** | `[...]` | `[...]` | `[...]` | `[...]` | `[...]` | `[...]` |
| **SVM (RBF)** *(Mô hình chính nhánh ML)* | Tiền xử lý XLAS + Đặc trưng **HOG** | `[...]` | `[...]` | `[...]` | `[...]` | `[...]` | `[...]` |

    - **Hình 5.2.** Biểu đồ so sánh hiệu năng (`Accuracy`, `Macro F1-Score`) và ma trận nhầm lẫn đa lớp (*Character Confusion Matrix*) của mô hình Học máy tốt nhất trên tập kiểm thử ký tự.

  - **5.3.2. Kết quả đối chứng toàn trình End-to-End giữa Nhánh Học máy tự huấn luyện và 3 mô hình OCR:**
    - **Bảng 5.5. So sánh hiệu năng trích xuất chuỗi toàn biển số trên cùng đầu vào (`YOLOv11s` + Khối tiền xử lý ảnh):**

| Tổ hợp Pipeline End-to-End | Nhóm phương pháp GĐ2 | Ảnh đầu vào GĐ2 | Plate Exact Match Acc (%) | Character Acc (%) | CER (%) | Thời gian GĐ2 (ms/biển) | Tổng thời gian (ms/ảnh) | Tốc độ toàn trình (FPS) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `YOLOv11s` + Tiền xử lý + CCA + **ML tốt nhất (`HOG + SVM`)** | Học máy tự huấn luyện | `Chars` (`32×32`) | `[...]` | `[...]` | `[...]` | `[...]` | `[...]` | `[...]` |
| `YOLOv11s` + Tiền xử lý + **Tesseract OCR** *(Baseline)* | DL OCR tiền huấn luyện | `ROI_bin` | `[...]` | `[...]` | `[...]` | `[...]` | `[...]` | `[...]` |
| `YOLOv11s` + Tiền xử lý + **EasyOCR** | DL OCR tiền huấn luyện | `ROI_enh` | `[...]` | `[...]` | `[...]` | `[...]` | `[...]` | `[...]` |
| `YOLOv11s` + Tiền xử lý + **PaddleOCR** | DL OCR tiền huấn luyện | `ROI_enh` | `[...]` | `[...]` | `[...]` | `[...]` | `[...]` | `[...]` |

    - **Hình 5.3.** Biểu đồ đối chiếu độ chính xác khớp toàn biển số (*Plate Exact Match Accuracy*), tỷ lệ lỗi ký tự (`CER`) và thời gian suy luận giữa Nhánh Học máy tự huấn luyện và ba mô hình OCR.

- **5.4. Khảo sát thực nghiệm loại bỏ thành phần (*Ablation Study* về Tiền xử lý & Hậu xử lý)**
  - **Bảng 5.6. Ảnh hưởng của từng phép toán xử lý ảnh và hậu xử lý lên Nhánh ML tự huấn luyện và cả 3 mô hình OCR (`Plate Exact Match Acc % / CER %`):**

| Cấu hình khảo sát | ML tự train (`CCA + HOG + SVM`) | Tesseract OCR | EasyOCR | PaddleOCR | Vai trò kỹ thuật ghi nhận |
|---|---:|---:|---:|---:|---|
| (A) Đối chứng gốc: Cắt ROI trực tiếp từ `YOLOv11s` (không tiền xử lý) | `[...]` / `[...]` | `[...]` / `[...]` | `[...]` / `[...]` | `[...]` / `[...]` | Mức cơ sở khi chưa áp dụng xử lý ảnh |
| (B) + Nội suy **Bicubic** & Cân bằng sáng cục bộ **CLAHE** | `[...]` / `[...]` | `[...]` / `[...]` | `[...]` / `[...]` | `[...]` / `[...]` | Cải thiện biển số kích thước nhỏ, thiếu sáng |
| (C) + Lọc song phương bảo toàn cạnh **Bilateral Filter** | `[...]` / `[...]` | `[...]` / `[...]` | `[...]` / `[...]` | `[...]` / `[...]` | Giảm nhiễu hạt JPEG mà không nhòe nét chữ |
| (D) + Hiệu chỉnh góc nghiêng **Deskew (Canny + Hough + Affine)** | `[...]` / `[...]` | `[...]` / `[...]` | `[...]` / `[...]` | `[...]` / `[...]` | Khắc phục lỗi tách dòng & nhận dạng do góc xiên |
| (E) + Phân ngưỡng thích nghi & Hình thái học (**Otsu/Adaptive + Morph**) | `[...]` / `[...]` | `[...]` / `[...]` | *(đối chứng)* | *(đối chứng)* | Tách nền–chữ sạch cho CCA (nhánh ML) & Tesseract |
| (F) + Hậu xử lý chuỗi quy tắc định dạng (**Regex Post-processing**) | `[...]` / `[...]` | `[...]` / `[...]` | `[...]` / `[...]` | `[...]` / `[...]` | Giảm lỗi nhầm lẫn các cặp ký tự đồng dạng |

- **5.5. Phân tích định lượng và định tính sai số**
  - **Bảng 5.7 & Hình 5.4.** Phân tích ma trận nhầm lẫn Giai đoạn 1 trên tập Test độc lập (`TP = 1,032`, `FP = 13`, `FN = 53` đối với `YOLOv11s` tại `conf = 0.316`; `FP = 7` thấp nhất đối với `YOLOv11n` tại `conf = 0.466`), kết hợp phân tích sai số Giai đoạn 2:
    - Đối với Nhánh ML (`CCA + HOG + SVM`): tách rõ hai nguồn lỗi — (i) lỗi phân đoạn CCA (hai ký tự dính liền nhau, ký tự mảnh bị đứt nét hoặc lọt đinh ốc khung biển) và (ii) lỗi phân loại cặp ký tự đồng dạng trên ma trận nhầm lẫn (`0 <-> O/D`, `8 <-> B`, `5 <-> S`, `1 <-> I/7`, `2 <-> Z`).
    - Đối với 3 mô hình OCR (`Tesseract`, `EasyOCR`, `PaddleOCR`): phân tích khả năng khắc phục lỗi dính ký tự nhờ cơ chế CTC nhưng dễ bị mất chữ khi độ phân giải thấp hoặc chói sáng cục bộ.
  - **Hình 5.5.** Trực quan hóa các trường hợp nhận dạng chính xác qua toàn bộ các khâu của pipeline (cả nhánh ML tách từng ký tự lẫn nhánh OCR).
  - **Hình 5.6.** Trực quan hóa các trường hợp nhận dạng sai và phân tích nguyên nhân kỹ thuật (đối tượng quá nhỏ dưới ngưỡng phân giải, cắt khuyết tại biên khung hình, lóa sáng cục bộ, chữ dính liền hoặc nhòe chuyển động mạnh).

- **5.6. Đánh giá độ bền vững và khả năng mở rộng trên biển số Việt Nam**
  - **Bảng 5.8. Kết quả kiểm thử độ bền vững theo điều kiện môi trường và kiểm thử chéo trên biển số xe Việt Nam:**

| Điều kiện kiểm thử | Số lượng mẫu | `YOLOv11s` Recall (%) | ML tự train (`HOG+SVM`) Acc (%) | Tesseract OCR Acc (%) | EasyOCR Acc (%) | PaddleOCR Acc (%) | Nhận xét thực nghiệm |
|---|---:|---:|---:|---:|---:|---:|---|
| Điều kiện tiêu chuẩn (ban ngày, rõ nét, góc chụp thẳng) | `[...]` | `[...]` | `[...]` | `[...]` | `[...]` | `[...]` | `[...]` |
| Điều kiện chiếu sáng kém (ban đêm, ngược sáng, chói đèn) | `[...]` | `[...]` | `[...]` | `[...]` | `[...]` | `[...]` | `[...]` |
| Ảnh suy giảm chất lượng (nhòe chuyển động, nhiễu hạt) | `[...]` | `[...]` | `[...]` | `[...]` | `[...]` | `[...]` | `[...]` |
| Góc chụp xiên lớn ($> 20^\circ$) | `[...]` | `[...]` | `[...]` | `[...]` | `[...]` | `[...]` | `[...]` |
| **Tập mở rộng biển số Việt Nam thực tế** (1 dòng & 2 dòng) | `[...]` | `[...]` | `[...]` | `[...]` | `[...]` | `[...]` | *Đánh giá khả năng khái quát hóa khác miền dữ liệu* |

---

### CHƯƠNG 6. XÂY DỰNG CHƯƠNG TRÌNH ỨNG DỤNG DEMO *(Dự kiến: 4 – 5 trang)*
- **6.1. Kiến trúc phần mềm và công nghệ triển khai**
  - Triển khai giao diện tương tác bằng **Streamlit** / **Gradio** (ứng dụng Web cục bộ) hoặc **PyQt5 / Tkinter** (ứng dụng Desktop), tích hợp đồng bộ mô-đun phát hiện YOLO, mô-đun tiền xử lý & phân đoạn ký tự OpenCV, mô-đun Học máy tự huấn luyện (`HOG + SVM / RF / KNN`) và 3 mô-đun OCR (`Tesseract OCR`, `EasyOCR`, `PaddleOCR`).
- **6.2. Thiết kế chức năng và hiển thị kết quả trung gian**
  - Hỗ trợ ba nguồn dữ liệu đầu vào: **Tải tệp ảnh tĩnh**, **Tải tệp video (`.mp4`)**, và **Thu hình trực tiếp từ Camera**.
  - Cho phép lựa chọn linh hoạt mô hình phát hiện (`YOLOv11s`, `YOLOv11n`, `YOLOv8s`, `YOLOv12s`...), lựa chọn bộ nhận dạng Giai đoạn 2 (**Nhánh ML tự huấn luyện** `HOG + SVM` / `Random Forest` / `KNN`, hoặc **Nhánh OCR** `Tesseract OCR` / `EasyOCR` / `PaddleOCR`, kèm chế độ chạy đối chiếu đồng thời cả 4 phương pháp trên cùng một ảnh), điều chỉnh ngưỡng tin cậy `conf` và bật/tắt khối tiền xử lý ảnh.
  - **Hiển thị trực quan chuỗi ảnh trung gian của từng bước xử lý** (đáp ứng yêu cầu Mục 1.5 trên Phiếu điểm):
    1. Ảnh gốc đầu vào;
    2. Ảnh đánh dấu hộp giới hạn phát hiện biển số kèm độ tin cậy;
    3. Ảnh vùng biển số cắt thô (*Raw ROI*);
    4. Ảnh sau nội suy Bicubic, cân bằng tương phản cục bộ **CLAHE** và lọc **Bilateral**;
    5. Ảnh sau hiệu chỉnh góc nghiêng **Deskew** (`ROI_enh`) và ảnh nhị phân hình thái học (`ROI_bin`);
    6. Ảnh minh họa khung phân đoạn tách từng ký tự **CCA** và dãy ảnh ký tự `32 × 32 px` kèm nhãn dự đoán từng ký tự của nhánh Học máy;
    7. Chuỗi biển số trích xuất từ nhánh ML và 3 mô hình OCR, chuỗi sau hậu xử lý Regex, điểm tin cậy tổng hợp và thời gian thực thi (`ms`, `FPS`).
- **6.3. Kết quả vận hành thực tế của chương trình**
  - **Hình 6.1 – 6.4.** Minh họa giao diện hoạt động của ứng dụng trong các chế độ xử lý ảnh tĩnh, trực quan hóa bước tách ký tự ML, đối chiếu đồng thời Nhánh ML với 3 mô hình OCR và xử lý luồng video/camera.

---

### CHƯƠNG 7. KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN *(Dự kiến: 2 – 3 trang)*
- **7.1. Kết luận chung**
  - Tổng kết các đóng góp thực nghiệm: hoàn thành huấn luyện và đối chứng 6 mô hình YOLO trên `10,125` ảnh (xác lập `YOLOv11s` đạt `mAP@0.5 = 0.9684`, `mAP@0.5:0.95 = 0.6969`, `145.4 FPS`); xây dựng mô-đun tiền xử lý và phân đoạn ký tự bằng xử lý ảnh số cổ điển; tự huấn luyện và đối chứng thành công nhánh Học máy (`HOG + SVM / Random Forest / KNN`) với 3 mô hình học sâu OCR (`Tesseract OCR`, `EasyOCR`, `PaddleOCR`) và hoàn thiện ứng dụng trình diễn trực quan.
- **7.2. Một số hạn chế của đề tài**
  - Tập dữ liệu huấn luyện Giai đoạn 1 chủ yếu gồm biển số phương tiện quốc tế dạng 1 dòng, tỷ lệ mẫu biển số vuông 2 dòng đặc thù của xe máy tại Việt Nam còn hạn chế.
  - Nhánh Học máy cổ điển phụ thuộc vào chất lượng bước phân đoạn tách ký tự CCA, do đó dễ suy giảm độ chính xác khi các ký tự bị dính liền, đứt nét nặng hoặc khung biển số bị rỉ sét/che khuất một phần.
  - Phương pháp hiệu chỉnh góc nghiêng bằng phép xoay Affine 2 chiều chưa khử hết biến dạng phối cảnh 3 chiều khi góc chụp lệch quá lớn theo cả phương ngang và phương đứng.
- **7.3. Hướng nghiên cứu tiếp theo**
  - Bổ sung và tinh chỉnh (*fine-tuning*) mô hình phát hiện 4 điểm góc biển số (*4-corner Keypoint Detection*) kết hợp phép biến đổi đồng dạng phẳng (*Homography Perspective Warp*) cho biển số Việt Nam 1 dòng và 2 dòng.
  - Kết hợp kỹ thuật tách ký tự dính liền bằng biểu đồ chiếu đứng (*Vertical Projection Profile*) cho nhánh ML hoặc tinh chỉnh chuyên biệt mạng nhận dạng **SVTR-LCNet** của PaddleOCR trên tập biển số Việt Nam; lượng tử hóa mô hình sang chuẩn **ONNX / TensorRT** kết hợp theo dõi đối tượng đa khung hình (**ByteTrack** + bỏ phiếu chuỗi ký tự theo vết chuyển động).

---

### CHƯƠNG 8. TÀI LIỆU THAM KHẢO *(Chuẩn IEEE — Dự kiến: 1 – 2 trang)*
*(Quy tắc bắt buộc: Toàn bộ tài liệu trong danh mục phải được trích dẫn tương ứng `[1]`, `[2]`... trong nội dung các chương từ Chương 1 đến Chương 5).*

- `[1]` R. C. Gonzalez and R. E. Woods, *Digital Image Processing*, 4th ed. New York, NY, USA: Pearson, 2018.
- `[2]` J. Canny, "A computational approach to edge detection," *IEEE Trans. Pattern Anal. Mach. Intell.*, vol. PAMI-8, no. 6, pp. 679–698, Nov. 1986.
- `[3]` N. Dalal and B. Triggs, "Histograms of oriented gradients for human detection," in *Proc. IEEE Comput. Soc. Conf. Comput. Vis. Pattern Recognit. (CVPR)*, San Diego, CA, USA, 2005, pp. 886–893.
- `[4]` C. Cortes and V. Vapnik, "Support-vector networks," *Machine Learning*, vol. 20, no. 3, pp. 273–297, Sep. 1995.
- `[5]` L. Breiman, "Random forests," *Machine Learning*, vol. 45, no. 1, pp. 5–32, Oct. 2001.
- `[6]` B. Shi, X. Bai, and C. Yao, "An end-to-end trainable neural network for image-based sequence recognition and its application to scene text recognition," *IEEE Trans. Pattern Anal. Mach. Intell.*, vol. 39, no. 11, pp. 2298–2304, Nov. 2017.
- `[7]` Y. Baek, B. Lee, D. Han, S. Yun, and H. Lee, "Character region awareness for text detection," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, Long Beach, CA, USA, 2019, pp. 9365–9374.
- `[8]` G. Jocher, A. Chaurasia, and J. Qiu, "Ultralytics YOLOv8," 2023. [Online]. Available: https://github.com/ultralytics/ultralytics
- `[9]` R. Khanam and M. Hussain, "YOLOv11: An overview of the key architectural enhancements," *arXiv preprint arXiv:2410.17725*, 2024.
- `[10]` Y. Tian, Q. Ye, and D. Doermann, "YOLOv12: Attention-centric real-time object detectors," *arXiv preprint arXiv:2502.12524*, 2025.
- `[11]` R. Smith, "An overview of the Tesseract OCR engine," in *Proc. 9th Int. Conf. Document Anal. Recognit. (ICDAR)*, Curitiba, Brazil, 2007, pp. 629–633.
- `[12]` Jaided AI, "EasyOCR: Ready-to-use OCR with 80+ supported languages," GitHub Repository, 2020. [Online]. Available: https://github.com/JaidedAI/EasyOCR
- `[13]` Y. Du et al., "PP-OCR: A practical ultra lightweight OCR system," *arXiv preprint arXiv:2009.09941*, 2020.
- `[14]` Roboflow Universe Projects, "License Plate Recognition Dataset (Version 11)," Roboflow, Apr. 2025. [Online]. Available: https://universe.roboflow.com/roboflow-universe-projects/license-plate-recognition-rxg4e/dataset/11

### PHỤ LỤC *(Không tính vào số trang nội dung chính)*
- **Phụ lục A:** Trích đoạn mã nguồn chính (`train.py`, mô-đun tiền xử lý & phân đoạn ký tự CCA, mã nguồn trích xuất HOG & huấn luyện ML, mô-đun tích hợp 3 bộ OCR và giao diện ứng dụng).
- **Phụ lục B:** Bảng nhật ký số liệu huấn luyện chi tiết (`comparison_6_models.csv`, kết quả tối ưu hóa siêu tham số ML, cấu hình `args.yaml` và minh chứng môi trường thực thi GPU).

---

## PHẦN D. PHƯƠNG ÁN PHÂN CÔNG THỰC HIỆN VÀ BẢO VỆ VẤN ĐÁP (3 – 4 SINH VIÊN)

Quy định của Phiếu điểm: Tổng thang điểm toàn phiếu là **330 điểm** (3 phần × 110 điểm); mỗi sinh viên nhận **tối đa 40 điểm ở mỗi phần**, **tối đa 100 điểm tổng cộng**, và **mỗi tiểu mục chỉ do đúng 1 sinh viên trình bày vấn đáp**.

### Bảng phân bổ đồng đều cho nhóm 4 sinh viên

| Thành viên | Phụ trách chuyên môn chính | Mục 1 (<= 40đ) | Mục 2 (<= 40đ) | Mục 3 (<= 40đ) | Tổng điểm đăng ký |
|---|---|---|---|---|---:|
| **Sinh viên 1** | Phân tích bài toán, bộ dữ liệu GĐ1–GĐ2 & Khối tiền xử lý / tách ký tự CCA | `1.1` (20) + `1.2` (20) = **40đ** | `2.1` (20) = **20đ** | `3.1` (25) = **25đ** | **85đ** |
| **Sinh viên 2** | Huấn luyện & đánh giá định lượng 6 mô hình YOLO và Nhánh ML tự huấn luyện | `1.3` (30) = **30đ** | `2.2` (25) = **25đ** | `3.3` (25) = **25đ** | **80đ** |
| **Sinh viên 3** | Cải tiến XLAS + Regex, Baseline cổ điển, đối chứng 3 OCR & phân tích sai số | `1.4` (20) = **20đ** | `2.3` (20) + `2.4` (20) = **40đ** | `3.2` (20) = **20đ** | **80đ** |
| **Sinh viên 4** | Ứng dụng Demo hiển thị ảnh trung gian, khảo sát độ bền vững / Ablation & chuẩn IEEE | `1.5` (20) = **20đ** | `2.5` (25) = **25đ** | `3.4` (20) + `3.5` (20) = **40đ** | **85đ** |
| **Tổng cộng** | **Bao phủ 15/15 tiểu mục** | **110đ** | **110đ** | **110đ** | **330đ** |

*(Trường hợp nhóm có **3 sinh viên**: mỗi sinh viên đăng ký tối đa `100 điểm` với điểm từng phần không vượt quá `40 điểm/phần`; báo cáo vẫn trình bày đầy đủ toàn bộ 15 tiểu mục theo cấu trúc trên).*

---

## PHẦN E. CÁC VẤN ĐỀ CHUYÊN MÔN TRỌNG TÂM KHI BẢO VỆ VẤN ĐÁP

1. **Khác biệt bản chất giữa Nhánh Học máy tự huấn luyện (`CCA + HOG + SVM`) và Nhánh 3 mô hình Học sâu OCR tiền huấn luyện (`Tesseract`, `EasyOCR`, `PaddleOCR`) là gì?**
   - *Nội dung trả lời:* Nhánh Học máy (`CCA + HOG + SVM`) hoạt động theo cơ chế phân loại ký tự rời: bắt buộc phải tách từng ký tự riêng lẻ bằng xử lý ảnh (`Adaptive/Otsu + Morphology + CCA`), trích xuất đặc trưng thủ công HOG rồi phân loại từng ảnh `32 × 32 px`. Ưu điểm là mô hình rất nhẹ, tốc độ suy luận nhanh, hoàn toàn làm chủ được dữ liệu huấn luyện và dễ giải thích về mặt toán học; nhược điểm là độ chính xác toàn biển phụ thuộc mạnh vào bước tách ký tự (nếu chữ dính liền hoặc đứt nét thì lỗi truyền tiếp). Ngược lại, `EasyOCR` và `PaddleOCR` nhận dạng trực tiếp cả chuỗi nhờ cơ chế giải mã **CTC**, khắc phục hiệu quả lỗi dính ký tự, đổi lại dung lượng mô hình lớn hơn và chi phí suy luận cao hơn.
2. **Vì sao trong Nhánh Học máy cần trích xuất đặc trưng HOG trên ảnh đã tiền xử lý thay vì đưa trực tiếp giá trị điểm ảnh thô vào SVM?**
   - *Nội dung trả lời:* Điểm ảnh thô nhạy cảm cao với sự dịch chuyển nhỏ, độ dày nét chữ và thay đổi độ sáng cục bộ, đồng thời tạo ra không gian đặc trưng kém phân tách tuyến tính. Đặc trưng **HOG** mã hóa phân bố hướng cạnh cục bộ theo từng *cell* và chuẩn hóa năng lượng theo *block*, giữ lại hình thái đặc trưng của từng chữ cái/chữ số bất biến tốt hơn trước biến đổi chiếu sáng, giúp biên phân tách của SVM sắc nét hơn (được kiểm chứng định lượng tại **Bảng 5.4**).
3. **Vai trò của khối xử lý ảnh cổ điển đối với cả Nhánh ML và 3 mô hình OCR tiền huấn luyện là gì?**
   - *Nội dung trả lời:* Với Nhánh ML, các bước `CLAHE`, `Bilateral Filter`, `Deskew` và `Adaptive/Otsu + Morphology` quyết định trực tiếp việc bước phân đoạn CCA có tách đúng đủ số ký tự mà không dính viền/đinh ốc hay không. Với ba mô hình OCR tiền huấn luyện trên văn bản tổng quát, khối tiền xử lý giúp khôi phục tương phản trên biển nhỏ/thiếu sáng và đưa biển về phương ngang trước khi đọc chuỗi. Mức đóng góp định lượng của từng phép toán được chứng minh trực tiếp qua khảo sát loại bỏ thành phần tại **Bảng 5.6**.
4. **Vì sao `Tesseract OCR` và bước phân đoạn CCA của Nhánh ML sử dụng ảnh nhị phân `ROI_bin`, trong khi `EasyOCR` và `PaddleOCR` sử dụng ảnh đa mức xám `ROI_enh`?**
   - *Nội dung trả lời:* Phân tích thành phần liên thông (CCA) và tiền xử lý nội bộ của `Tesseract OCR` vận hành dựa trên mặt nạ nhị phân tách biệt rõ tiền cảnh ký tự và hậu cảnh biển số. Ngược lại, các lớp tích chập trong `EasyOCR` (`CRAFT + CRNN`) và `PaddleOCR` (`DBNet + SVTR-LCNet`) học trực tiếp từ biến thiên mức xám liên tục; việc áp ngưỡng nhị phân cứng có thể làm đứt nét mảnh và đánh mất thông tin biên chuyển tiếp hữu ích cho mạng nơ-ron.
5. **Cơ sở định lượng để chọn `YOLOv11s` làm mô hình phát hiện chính thay vì `YOLOv8s` hoặc `YOLOv12s` là gì?**
   - *Nội dung trả lời:* Trên tập kiểm thử độc lập `1,020` ảnh (**Bảng 5.3**), `YOLOv11s` đạt kết quả cao nhất ở cả bốn độ đo chính (`mAP@0.5 = 0.9684`, `mAP@0.5:0.95 = 0.6969`, `F1 = 0.9691`, `Recall = 0.9540`). So với `YOLOv8s`, `YOLOv11s` giảm `15.3%` tham số và `24.6%` GFLOPs nhưng chính xác hơn và nhanh hơn (`145.4` so với `139.6 FPS`). So với `YOLOv12s` (`mAP@0.5:0.95 = 0.6960`, `120.2 FPS`), `YOLOv11s` tránh được chi phí độ trễ của cơ chế *Area Attention* mà vẫn duy trì độ chính xác nhỉnh hơn trên bài toán phát hiện đơn lớp.
6. **Ý nghĩa của sự chênh lệch giữa `mAP@0.5` (`~0.968`) và `mAP@0.5:0.95` (`~0.697`) là gì?**
   - *Nội dung trả lời:* `mAP@0.5` đánh giá tại ngưỡng giao trên hợp `IoU >= 0.50`, phản ánh tỷ lệ phát hiện đúng sự tồn tại và vị trí vùng biển số. `mAP@0.5:0.95` lấy trung bình trên 10 mức ngưỡng từ `0.50` đến `0.95` (bước nhảy `0.05`), yêu cầu sai lệch tọa độ chỉ vài điểm ảnh ở các ngưỡng `0.85–0.95`. Trên thực tế, độ trùng khớp trung bình `Mean IoU` của các phát hiện đúng đạt **`0.8558`**, hoàn toàn đáp ứng yêu cầu cắt vùng biển số cho bước tiền xử lý, tách ký tự ML và nhận dạng OCR ở Giai đoạn 2.
