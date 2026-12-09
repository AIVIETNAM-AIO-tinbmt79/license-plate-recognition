# CƠ SỞ LÝ THUYẾT TESSERACT OCR CHO BÀI TOÁN NHẬN DẠNG BIỂN SỐ XE

- **Học phần:** Xử lý ảnh số (Đề tài 25 — Nhận dạng biển số xe tự động hai giai đoạn)
- **Phạm vi tài liệu:** Giai đoạn 2 — Nhánh nhận dạng ký tự quang học bằng **Tesseract OCR** (đầu vào nhận từ mô hình phát hiện biển số **`YOLOv11n`** được chọn ở Giai đoạn 1)
- **Mục đích sử dụng:**
  1. Nắm vững bản chất toán học, quy trình xử lý nội bộ và hệ thống tham số của Tesseract OCR trước khi viết mã nguồn.
  2. Làm tư liệu chuẩn học thuật để triển khai **Chương 2 (Mục 2.4.2)**, **Chương 4 (Mục 4.3 – 4.5)** và chuẩn bị **bảo vệ vấn đáp (Mục 1.3, 1.4, 2.4, 2.5 trên Phiếu điểm)**.

---

## 1. Tổng quan về OCR và Lịch sử phát triển của Tesseract OCR

### 1.1. Khái niệm Nhận dạng Ký tự Quang học (OCR)
**OCR (*Optical Character Recognition*)** là bài toán chuyển đổi vùng ảnh chứa văn bản (chữ in, chữ đánh máy hoặc chữ viết tay) thành chuỗi ký tự mã hóa số (ASCII/UTF-8) mà máy tính có thể đọc, tìm kiếm và xử lý được.

Trong hệ thống nhận dạng biển số xe hai giai đoạn (*Two-Stage ALPR*), nhiệm vụ của mô-đun OCR ở Giai đoạn 2 là tiếp nhận vùng ảnh cắt biển số (*Region of Interest — ROI*) từ bộ phát hiện đối tượng được chọn ở Giai đoạn 1 (**`YOLOv11n`**, đạt `mAP@0.5 = 0.9641`, `Precision = 0.9931`, `Mean IoU = 0.8546`, `6.4 GFLOPs`, `5.24 MB`, `237.0 FPS`) và trích xuất chính xác chuỗi chữ cái – chữ số trên biển số (ví dụ: `51F12345`, `30H88921`, `AB123CD`).

### 1.2. Nguồn gốc và các thế hệ kiến trúc của Tesseract OCR
- **Giai đoạn khởi đầu (1985 – 1994):** Tesseract được nghiên cứu và phát triển tại phòng thí nghiệm Hewlett-Packard (HP Labs) nhằm phục vụ số hóa tài liệu văn bản.
- **Mở mã nguồn và phát triển bởi Google (2005 – nay):** HP và UNLV phát hành mã nguồn mở vào năm 2005; từ năm 2006 đến nay dự án được Google bảo trợ và duy trì bởi cộng đồng mã nguồn mở dưới giấy phép **Apache 2.0** `[1]`.
- **Bước ngoặt kiến trúc giữa hai thế hệ:**
  - **Tesseract v3 (Kiến trúc cổ điển — *Legacy Engine*):** Thực hiện phân đoạn tách từng ký tự rời rạc, xấp xỉ đường bao ký tự thành các đoạn thẳng đa giác (*polygonal approximation*), trích xuất đặc trưng hình học và phân loại từng ký tự bằng bộ phân loại thích nghi (*adaptive classifier*) kết hợp nhận dạng hai lượt (*two-pass recognition*) `[1]`.
  - **Tesseract v4 và v5 (Kiến trúc hiện đại — *LSTM Engine*):** Giữ lại tầng phân tích bố cục và tách dòng cổ điển dựa trên thư viện xử lý ảnh **Leptonica**, nhưng thay thế toàn bộ bộ nhận dạng ký tự rời bằng **mạng nơ-ron hồi quy dài–ngắn hai chiều (BiLSTM)** kết hợp giải mã chuỗi **CTC (*Connectionist Temporal Classification*)**. Nhờ đó, động cơ LSTM nhận dạng trực tiếp cả dòng văn bản mà không cần cắt rời từng ký tự đơn lẻ.

### 1.3. Vai trò của Tesseract OCR trong đồ án của nhóm
Trong thiết kế đối chứng 3 mô hình OCR ở Giai đoạn 2 (`Tesseract OCR`, `EasyOCR`, `PaddleOCR`), **Tesseract OCR** đảm nhiệm hai vai trò khoa học quan trọng:
1. **Mô hình tham chiếu cơ sở (*Baseline OCR — Mục 2.4 Phiếu điểm*):** Là công cụ OCR mã nguồn mở tiêu chuẩn, gọn nhẹ, chạy thuần trên CPU và được giảng viên gợi ý trực tiếp trong mô tả Đề tài 25.
2. **Thước đo kiểm chứng hiệu quả của Xử lý ảnh số (*Mục 1.2, 1.4 & 2.5 Phiếu điểm*):** Vì Tesseract nguyên bản được thiết kế cho ảnh tài liệu phẳng (nền trắng, chữ đen, độ phân giải cao), hiệu năng của nó **rất nhạy cảm** với nhiễu, thiếu sáng, góc nghiêng và độ phân giải thấp của biển số xe. Khi đưa ảnh cắt thô từ YOLO vào Tesseract, độ chính xác thường thấp; nhưng khi áp dụng đúng chuỗi tiền xử lý ảnh số (`Bicubic`, `CLAHE`, `Bilateral`, `Deskew`, `Adaptive/Otsu + Morphology`, `White Border`), độ chính xác tăng lên rõ rệt — đây là minh chứng thực nghiệm rất thuyết phục cho bài toán môn **Xử lý ảnh số**.

---

## 2. Kiến trúc xử lý bên trong (Internal Pipeline) của Tesseract OCR

Khi truyền một ảnh biển số đầu vào cho Tesseract v5 (ở chế độ mặc định `--oem 3`), ảnh không đi thẳng vào mạng học sâu ngay lập tức mà trải qua chuỗi 5 bước nội bộ sau:

```text
[Ảnh đầu vào (RGB / Grayscale / Binary)]
         │
         ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ BƯỚC 1: TIỀN XỬ LÝ & NHỊ PHÂN HÓA NỘI BỘ (Thư viện Leptonica)           │
│  • Chuyển ảnh màu sang ảnh xám (nếu cần)                                │
│  • Áp dụng phân ngưỡng tự động Otsu (Adaptive/Global Otsu Thresholding) │
│    nhằm tách tiền cảnh (nét chữ) và hậu cảnh (nền biển)                 │
└─────────────────────────────────────────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ BƯỚC 2: PHÂN TÍCH THÀNH PHẦN LIÊN THÔNG & BỐ CỤC (CCA & Layout)         │
│  • Tìm các đường bao khép kín (Outlines / Connected Components - Blobs) │
│  • Gom các Blob theo phương ngang thành từng dòng chữ (Text Lines)      │
│  • Khớp đường cơ sở (Quadratic Baseline Fitting) bù độ nghiêng/cong nhẹ │
│  • Tách vùng từ (Word Segmentation) dựa trên khoảng cách ngang          │
└─────────────────────────────────────────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ BƯỚC 3: CHUẨN HÓA DÒNG CHỮ & TRÍCH ĐẶC TRƯNG ĐẦU VÀO MẠNG LSTM          │
│  • Chuẩn hóa chiều cao ảnh dòng văn bản về kích thước cố định (~36–48px)│
│  • Chia dòng chữ thành chuỗi các lát cắt dọc liên tiếp từ trái sang phải│
│  • Trích xuất đặc trưng cục bộ qua các lớp tích chập (Conv + MaxPool)   │
└─────────────────────────────────────────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ BƯỚC 4: NHẬN DẠNG CHUỖI BẰNG MẠNG BiLSTM + GIẢI MÃ CTC                  │
│  • Mạng LSTM hai chiều (xuôi từ trái->phải & ngược từ phải->trái) học   │
│    hình thái nét chữ và ngữ cảnh lân cận tại mỗi bước thời gian t       │
│  • Lớp Linear + Softmax dự đoán xác suất ký tự tại từng vị trí t        │
│  • Giải mã CTC loại bỏ nhãn trống (blank ε) và gộp ký tự lặp liên tiếp  │
└─────────────────────────────────────────────────────────────────────────┘
         │
         ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ BƯỚC 5: HẬU XỬ LÝ NGÔN NGỮ & XUẤT KẾT QUẢ                               │
│  • Tùy chọn đối chiếu từ điển DAWG (CẦN TẮT khi nhận dạng biển số xe)   │
│  • Áp dụng bộ lọc ký tự hợp lệ (tessedit_char_whitelist)                │
│  • Trả về chuỗi văn bản, tọa độ hộp từng từ/ký tự và điểm tin cậy (0-100│
└─────────────────────────────────────────────────────────────────────────┘
```

### 2.1. Phân tích sâu Bước 1 và Bước 2: Vì sao tiền xử lý ảnh ngoài lại quyết định?
- Ở **Bước 1**, Leptonica sử dụng **thuật toán Otsu** (tìm ngưỡng $T^*$ cực đại hóa phương sai giữa hai lớp tiền cảnh và hậu cảnh):
  $$\sigma_B^2(T) = \omega_0(T)\,\omega_1(T)\,\big[\mu_0(T) - \mu_1(T)\big]^2$$
  trong đó $\omega_0, \omega_1$ là xác suất xuất hiện của hai lớp điểm ảnh (tối và sáng) và $\mu_0, \mu_1$ là mức xám trung bình của từng lớp.
- **Điểm yếu trên biển số xe thực tế:** Otsu toàn cục chỉ dùng **một ngưỡng duy nhất** cho toàn ảnh. Khi biển số bị bóng râm che một nửa, bị chói đèn pha, hoặc có nền màu tối (biển xanh/đỏ ở Việt Nam), một ngưỡng duy nhất sẽ làm mất nét chữ ở vùng sáng hoặc bết đen ở vùng tối.
- Ở **Bước 2**, Tesseract gom các thành phần liên thông (*Blobs*) theo phương ngang. Nếu biển số bị **nghiêng quá $10^\circ – 15^\circ$**, hoặc khung viền đen xung quanh biển số chạm vào ký tự đầu/cuối, hoặc biển số có 2 dòng nhưng bị đặt chế độ đọc 1 dòng, thuật toán tìm dòng (*Line Finding*) sẽ **thất bại ngay trước khi mạng LSTM kịp đọc chữ**.
- **Hệ quả kỹ thuật:** Trước khi gọi Tesseract, ta cần tự thực hiện khối tiền xử lý bằng OpenCV (phóng đại Bicubic, cân bằng tương phản cục bộ **CLAHE**, lọc nhiễu giữ biên **Bilateral**, xoay thẳng **Deskew**, nhị phân hóa thích nghi **Adaptive Gaussian/Otsu + Morphology**, đảm bảo **chữ đen nền trắng** và thêm viền trắng đệm xung quanh) để tạo ảnh `ROI_bin` đạt chuẩn.

### 2.2. Cơ sở toán học của mạng BiLSTM và giải mã CTC (Bước 4)

#### a) Tế bào LSTM (*Long Short-Term Memory*)
Ảnh dòng chữ sau các lớp tích chập được biến đổi thành một chuỗi vector đặc trưng theo chiều ngang $X = (x_1, x_2, \dots, x_T)$, với $T$ là số bước thời gian (*time steps*) dọc theo chiều rộng dòng chữ.

Tại mỗi bước thời gian $t$, một tế bào LSTM duy trì trạng thái bộ nhớ dài hạn $C_t$ và trạng thái ẩn $h_t$ thông qua ba cổng điều khiển (sử dụng hàm kích hoạt sigmoid $\sigma$ và $\tanh$):

$$f_t = \sigma(W_f \cdot [h_{t-1}, x_t] + b_f) \quad \text{(Cổng quên — Forget Gate)}$$
$$i_t = \sigma(W_i \cdot [h_{t-1}, x_t] + b_i) \quad \text{(Cổng nạp — Input Gate)}$$
$$\tilde{C}_t = \tanh(W_C \cdot [h_{t-1}, x_t] + b_C) \quad \text{(Ứng viên bộ nhớ mới)}$$
$$C_t = f_t \odot C_{t-1} + i_t \odot \tilde{C}_t \quad \text{(Cập nhật trạng thái ô nhớ)}$$
$$o_t = \sigma(W_o \cdot [h_{t-1}, x_t] + b_o) \quad \text{(Cổng xuất — Output Gate)}$$
$$h_t = o_t \odot \tanh(C_t) \quad \text{(Trạng thái ẩn đầu ra)}$$

Trong **BiLSTM (*Bidirectional LSTM*)**, dòng chữ được đọc đồng thời theo hai chiều: chiều xuôi ($\overrightarrow{h}_t$, từ trái sang phải) và chiều ngược ($\overleftarrow{h}_t$, từ phải sang trái), sau đó ghép nối $h_t = [\overrightarrow{h}_t; \overleftarrow{h}_t]$. Nhờ kết hợp ngữ cảnh hai phía, mạng phân biệt hình dạng trọn vẹn của một ký tự tốt hơn so với LSTM một chiều.

#### b) Giải mã chuỗi không cần cắt ký tự bằng CTC (*Connectionist Temporal Classification*)
Mỗi ký tự trên biển số có bề rộng khác nhau (ví dụ ký tự `1` hẹp hơn nhiều so với `W` hay `8`), nên một ký tự thường trải dài qua nhiều lát cắt dọc liên tiếp. Để chuyển dãy nhãn độ dài $T$ thành chuỗi ký tự thực độ dài $L \le T$, CTC bổ sung một ký tự đặc biệt gọi là **nhãn trống** (*blank*, ký hiệu $\epsilon$) vào tập ký tự $\Sigma' = \Sigma \cup \{\epsilon\}$ `[2]`.

Tại mỗi bước $t$, tầng Softmax xuất phân bố xác suất $y_t^k = P(k \mid X)$ cho mọi $k \in \Sigma'$. Phép ánh xạ rút gọn $\mathcal{B}$ biến một đường dẫn dự đoán $\pi = (\pi_1, \dots, \pi_T)$ thành chuỗi kết quả bằng hai thao tác liên tiếp:
1. Gộp các ký tự giống hệt nhau đứng cạnh nhau thành một ký tự duy nhất.
2. Xóa bỏ toàn bộ các nhãn trống $\epsilon$.

*Ví dụ minh họa phép ánh xạ rút gọn $\mathcal{B}$:*
$$\mathcal{B}(\text{"55}\epsilon\text{1}\epsilon\text{FF}\epsilon\text{8}\epsilon\text{8"}) = \text{"51F88"}$$

Nhờ có $\epsilon$ xen giữa hai ký tự `8` giống nhau đứng cạnh nhau, mạng vẫn giải mã đúng thành `88` (thay vì gộp nhầm thành một chữ `8`). Ở pha suy luận (*inference*), Tesseract tìm chuỗi tối ưu bằng giải mã tham lam (*Greedy Decoding*) hoặc tìm kiếm chùm (*Beam Search*):
$$\hat{Y} = \mathcal{B}\!\left(\arg\max_{\pi} \prod_{t=1}^{T} y_t^{\pi_t}\right)$$

---

## 3. Hệ thống Tham số Quan trọng của Tesseract OCR cho Biển số xe

Phần này đáp ứng trực tiếp tiêu chí **Mục 1.3 trên Phiếu điểm** (*"giải thích được nguyên lý và tham số quan trọng"*). Khi gọi Tesseract qua dòng lệnh hoặc qua `pytesseract`, chuỗi cấu hình `config` quyết định phần lớn độ chính xác.

### 3.1. Chế độ động cơ nhận dạng — `--oem` (*OCR Engine Mode*)

| Giá trị `--oem` | Động cơ sử dụng | Phân tích cho bài toán Biển số xe |
| :---: |---|---|
| `0` | Chỉ dùng **Legacy Engine** (Tesseract v3 cổ điển) | Nhạy cảm cao với lỗi tách ký tự; cần file `traineddata` bản legacy. Không ưu tiên làm mặc định. |
| `1` | Chỉ dùng **LSTM Neural Network** (Tesseract v4/v5) | Độ chính xác cao, ổn định trên chuỗi ký tự liền mạch. **Rất phù hợp.** |
| `2` | Kết hợp Legacy + LSTM | Nặng hơn, hiếm khi vượt trội trên chuỗi ngắn như biển số. |
| **`3`** *(Khuyên dùng)* | **Mặc định tự động** (chọn LSTM trên các bản Tesseract v4/v5 chuẩn) | An toàn, tương thích tốt nhất với cả `tessdata_fast` và `tessdata_best`. |

### 3.2. Chế độ phân đoạn bố cục trang — `--psm` (*Page Segmentation Mode*)

Tesseract có 14 chế độ từ `0` đến `13`. Với ảnh **biển số xe đã được YOLO cắt sát vùng ROI**, tuyệt đối **không để mặc định `--psm 3`** (vì `--psm 3` mặc định coi ảnh là một trang tài liệu nhiều đoạn văn bản, dễ bỏ qua chuỗi ngắn ít ký tự của biển số!). Các chế độ cốt lõi cần nắm vững:

| Giá trị `--psm` | Mô tả chính thức | Ứng dụng trực tiếp trên Biển số xe |
| :---: |---|---|
| `3` *(Mặc định — TRÁNH DÙNG)* | Tự động phân đoạn toàn trang | Kém hiệu quả trên ROI biển số nhỏ vì Tesseract dễ coi biển số là nhiễu đồ họa và trả về chuỗi rỗng. |
| **`6`** | Coi ảnh là **một khối văn bản đồng nhất** (*Single uniform block of text*) | **Chuẩn nhất cho biển số vuông 2 dòng** (xe máy và ô tô biển vuông Việt Nam, ví dụ dòng 1: `59X1`, dòng 2: `23456`). |
| **`7`** | Coi ảnh là **một dòng văn bản duy nhất** (*Single text line*) | **Chuẩn nhất cho biển số dài 1 dòng** (biển ô tô quốc tế và biển dài 1 dòng Việt Nam). |
| `8` | Coi ảnh là **một từ duy nhất** (*Single word*) | Hữu ích khi biển số 1 dòng không có khoảng trắng; có thể dùng làm phương án đối chứng với `--psm 7`. |
| `11` | Văn bản thưa rải rác (*Sparse text*) | Đôi khi vớt được chữ khi nền còn nhiễu, nhưng dễ sinh ký tự rác từ khung biển. |
| `13` | Dòng thô (*Raw line — bỏ qua một số quy tắc phỏng đoán riêng của Tesseract*) | Hữu ích để thử nghiệm khi biển số chỉ có các ký tự lớn, ít khoảng cách. |

> **Chiến lược chọn `--psm` tự động theo tỷ lệ hình học của hộp cắt YOLO:**  
> Gọi $r = W / H$ là tỷ lệ giữa chiều rộng và chiều cao của vùng biển số `ROI`:
> - Nếu $r \ge 2.2$ → Biển số dài **1 dòng** → dùng **`--psm 7`** (hoặc đối chứng với `--psm 8`).
> - Nếu $r < 2.2$ → Biển số vuông **2 dòng** → dùng **`--psm 6`**.

### 3.3. Nhóm tham số tinh chỉnh bắt buộc cho biển số xe (`-c key=value`)

1. **Giới hạn bảng ký tự hợp lệ (`tessedit_char_whitelist`):**
   ```text
   -c tessedit_char_whitelist=0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ
   ```
   - *Nguyên lý:* Ép bộ giải mã chỉ chọn trong 36 ký tự chữ số và chữ cái in hoa. Loại bỏ hoàn toàn khả năng nhận nhầm đinh ốc/vết bẩn thành dấu chấm, dấu phẩy, gạch dưới, ký tự đặc biệt hay chữ thường.
   - *(Lưu ý phiên bản:* Trong Tesseract v4.0 đời đầu, `whitelist` từng có lỗi không hoạt động với LSTM; từ **Tesseract v4.1 và v5.x trở lên**, lỗi này đã được sửa hoàn toàn.)

2. **Tắt bộ từ điển ngôn ngữ tích hợp (`load_system_dawg=0`, `load_freq_dawg=0`):**
   ```text
   -c load_system_dawg=0 -c load_freq_dawg=0
   ```
   - *Nguyên lý:* Tesseract lưu từ điển tiếng Anh dưới dạng cấu trúc **DAWG** (*Directed Acyclic Word Graph*) để tự sửa những chuỗi giống từ tiếng Anh. Ví dụ chuỗi biển số `51F88` có thể bị cơ chế từ điển kéo về từ có nghĩa gần giống. Tắt cả hai cờ DAWG buộc mạng LSTM giữ nguyên kết quả nhận dạng thuần túy theo hình thái từng ký tự.

3. **Chỉ định độ phân giải DPI (`--dpi 300`):**
   - Các tệp ảnh cắt từ OpenCV thường không chứa siêu dữ liệu DPI trong header (Tesseract phải tự phỏng đoán và phát cảnh báo `Warning: Invalid resolution 0 dpi`). Truyền tường minh `--dpi 300` giúp cố định tỷ lệ phân tích bố cục.

4. **Lựa chọn gói ngôn ngữ (`-l eng`) và 3 phiên bản trọng số `traineddata`:**
   - Gói `-l eng` đã bao phủ đầy đủ bảng chữ cái Latin (`A–Z`) và chữ số (`0–9`), lại nhẹ hơn gói `-l vie` (vì gói tiếng Việt có thêm hàng chục nhãn dấu thanh dễ gây nhầm vết bẩn phía trên chữ thành dấu sắc/huyền/hỏi/ngã!).
   - Ba biến thể trọng số của Tesseract v5:
     - **`tessdata_fast`** *(cài mặc định theo bộ cài Windows)*: Trọng số LSTM lượng tử hóa số nguyên `8-bit` (*int8*) — tốc độ rất nhanh (~20–40 ms/biển), độ chính xác khá.
     - **`tessdata`** *(tiêu chuẩn)*: Chứa cả nhánh Legacy và LSTM lượng tử hóa.
     - **`tessdata_best`**: Trọng số LSTM dấu phẩy động đầy đủ (*float32*) — chậm hơn một chút nhưng **độ chính xác cao nhất**, rất đáng để thử nghiệm đối chứng (thêm một điểm cộng tinh chỉnh mô hình cho **Mục 1.4 Phiếu điểm**).

**Chuỗi cấu hình chuẩn khuyên dùng cho dự án:**
- Biển số 1 dòng:
  ```text
  --oem 3 --psm 7 --dpi 300 -l eng -c tessedit_char_whitelist=0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ -c load_system_dawg=0 -c load_freq_dawg=0
  ```
- Biển số 2 dòng (xe máy / ô tô biển vuông VN):
  ```text
  --oem 3 --psm 6 --dpi 300 -l eng -c tessedit_char_whitelist=0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ -c load_system_dawg=0 -c load_freq_dawg=0
  ```

---

## 4. Yêu cầu Ảnh đầu vào & Mối liên kết với Khối Tiền xử lý Ảnh số

Tài liệu kỹ thuật chính thức của Tesseract chỉ rõ 6 điều kiện ảnh đầu vào giúp mô hình đạt hiệu năng cao nhất. Đây chính là cơ sở lý thuyết để bạn thiết kế bước tiền xử lý riêng cho nhánh Tesseract và làm **Ablation Study (Bảng 5.6)** trong báo cáo:

1. **Chiều cao ký tự tối ưu khoảng `30 – 60 pixel` (tương đương chiều cao ảnh biển 1 dòng khoảng `64 – 100 px`, biển 2 dòng khoảng `120 – 160 px`):**
   - Nếu chiều cao chữ `< 20 px`: các nét mảnh của chữ `E`, `B`, `8`, `5` bị gãy hoặc bết dính.
   - Nếu phóng đại quá lớn (`> 150 px` cho chữ): các lớp tích chập ban đầu của LSTM mất tầm nhìn bao quát toàn bộ ký tự -> độ chính xác giảm ngược trở lại.
   - *Giải pháp xử lý ảnh:* Dùng nội suy **Bicubic** (`cv2.INTER_CUBIC`) chuẩn hóa chiều cao `ROI` về mốc chuẩn (ví dụ `height = 80 px` cho biển 1 dòng hoặc `140 px` cho biển 2 dòng).
2. **Độ tương phản rõ rệt & Quy ước cực tính *Chữ đen trên nền trắng* (`Black text on White background`):**
   - Tesseract v4/v5 hoạt động ổn định nhất trên ảnh chữ tối (giá trị `0`) đặt trên nền sáng (giá trị `255`).
   - Với biển số nền tối chữ trắng (như biển xanh/đỏ ở Việt Nam hoặc biển một số nước châu Âu/Mỹ), nếu ảnh nhị phân có nền đen chiếm đa số (tỷ lệ điểm trắng `< 50%` ở vùng biên), cần **đảo ngược cực tính** (`cv2.bitwise_not`) về đúng chuẩn chữ đen trên nền trắng.
3. **Khử nhiễu không làm nhòe nét chữ:**
   - Dùng **CLAHE** (`clipLimit=2.0, tileGridSize=(8, 8)`) cân bằng sáng cục bộ trước khi phân ngưỡng để khắc phục hiện tượng nửa sáng nửa tối.
   - Dùng **Bilateral Filter** (`d=9, sigmaColor=75, sigmaSpace=75`) giảm nhiễu hạt nén JPEG trong vùng nền phẳng nhưng giữ nguyên độ sắc nét của cạnh ký tự.
4. **Hiệu chỉnh góc nghiêng (*Deskewing*) về phạm vi $\lvert\theta\rvert < 5^\circ$:**
   - Phát hiện biên bằng **Canny** kết hợp **Probabilistic Hough Line Transform** (hoặc `cv2.minAreaRect`) để ước lượng góc nghiêng $\theta$, sau đó xoay bù góc $-\theta$ bằng phép biến đổi **Affine**.
5. **Loại bỏ khung viền đen và thêm viền trắng an toàn (*Quiet Zone / White Padding*):**
   - Khi hộp YOLO cắt dính sát viền đen của khung biển số, Tesseract có thể nhận nhầm viền dọc trái/phải thành chữ `I`, `1` hoặc `L`, hoặc làm thuật toán CCA gộp cả khung biển với ký tự thành một khối lỗi.
   - **Kỹ thuật bắt buộc với Tesseract:** Cắt nhẹ viền thừa hoặc xóa thành phần đen dính sát 4 cạnh ảnh, sau đó **thêm một đường viền trắng tinh rộng `10 – 15 px`** (`cv2.copyMakeBorder(..., value=255)`) bao quanh ảnh `ROI_bin`. Thiếu viền trắng là nguyên nhân phổ biến nhất khiến Tesseract mất ký tự đầu hoặc ký tự cuối!
6. **Lọc hình thái học vừa phải (`Opening / Closing` nhân `2×2` hoặc `3×3`):**
   - Xóa các đốm nhiễu rời rạc nhỏ và nối các nét đứt nhẹ trên ảnh nhị phân, tránh dùng nhân quá lớn (`>= 5×5`) vì sẽ làm dính liền hai ký tự đứng sát nhau.

---

## 5. Hậu xử lý Chuỗi ký tự (Post-Processing) và Đặc thù Lỗi của Tesseract

### 5.1. Các cặp ký tự dễ nhầm lẫn phổ biến trên biển số xe
Do kiểu chữ dập nổi trên biển số có các nét hình học tương đồng cao khi ảnh mờ hoặc thiếu sáng, Tesseract thường phát sinh nhầm lẫn theo các cặp có quy luật:

| Ký tự thực tế | Ký tự Tesseract hay dự đoán nhầm | Nguyên nhân hình thái học |
| :---: | :---: |---|
| `0` (số không) | `O`, `D`, `Q` | Khung hình bầu dục khép kín gần tương đồng, vết bụi dưới đáy dễ thành đuôi chữ `Q`. |
| `1` (số một) | `I`, `L`, `7` | Nét đứng mảnh, móc chân/đầu bị mờ hoặc mất do phân ngưỡng. |
| `2` (số hai) | `Z` | Phần cong trên của số `2` bị gãy thành góc nhọn khi ảnh độ phân giải thấp. |
| `5` (số năm) | `S` | Góc vuông phía trên bên trái số `5` bị làm tròn bởi bộ lọc nhiễu. |
| `8` (số tám) | `B`, `3`, `6` | Khuyết nhẹ cạnh trái tạo thành `3`, hoặc làm thẳng cạnh trái tạo thành `B`. |
| `4` (số bốn) | `A` | Khuyết hở đỉnh hoặc nét ngang kéo dài. |
| `6` (số sáu) | `G`, `C` | Khuyết vòng khép kín phía dưới. |

### 5.2. Cơ chế Hậu xử lý theo Quy tắc định dạng (Format-Aware Regex)
1. **Bước 1 — Chuẩn hóa chuỗi cơ bản (áp dụng cho mọi biển số):**
   - Đổi toàn bộ sang chữ in hoa (`upper()`), loại bỏ khoảng trắng, ký tự xuống dòng `\n`, dấu gạch ngang và ký tự ngoài `[0-9A-Z]`.
   - Với biển số 2 dòng, nối dòng 1 và dòng 2 theo thứ tự từ trên xuống dưới thành chuỗi chuẩn liên tục (hoặc giữ dấu phân cách tùy định dạng nhãn `ground_truth.csv` thống nhất của cả nhóm).
2. **Bước 2 — Hiệu chỉnh theo vị trí cấu trúc (áp dụng khi khớp mẫu biển số Việt Nam):**
   - Ví dụ cấu trúc biển số ô tô Việt Nam `NN-A-NNNNN` (ví dụ `51F12345`, `30H88921`) hoặc xe máy `NN-AN-NNNNN` (ví dụ `59X123456`):
     - Tại các vị trí **bắt buộc là chữ số** (2 ký tự mã tỉnh đầu tiên và 4–5 ký tự số phía sau): ánh xạ `O/D/Q -> 0`, `I/L -> 1`, `Z -> 2`, `S -> 5`, `G -> 6`, `B -> 8`.
     - Tại vị trí **bắt buộc là chữ cái sê-ri** (ký tự thứ 3): ánh xạ `0 -> O` *(hoặc loại trừ theo quy định biển VN)*, `8 -> B`, `5 -> S`, `4 -> A`, `2 -> Z`.
   - *Lưu ý khoa học:* Trên tập ảnh biển số quốc tế đa quốc gia (không có một quy chuẩn vị trí cố định duy nhất), chỉ nên áp dụng Bước 1; Bước 2 chỉ kích hoạt khi chuỗi khớp mẫu định dạng biển số Việt Nam cụ thể, tránh sửa sai chuỗi hợp lệ của biển số nước ngoài.

---

## 6. Hệ thống Độ đo Đánh giá Nhánh Tesseract OCR

Để so sánh công bằng tuyệt đối với hai thành viên làm **EasyOCR** và **PaddleOCR** (điền vào **Bảng 5.5, 5.6 và 5.8** trong Báo cáo), mọi mô hình OCR phải đo theo cùng 4 chỉ số chuẩn sau:

1. **Tỷ lệ khớp chính xác toàn biển số (*Plate Exact Match Accuracy*):**
   $$\text{Exact Match Acc} = \frac{1}{M} \sum_{i=1}^{M} \mathbb{I}\!\left(\hat{Y}_i = Y_i\right) \times 100\%$$
   trong đó $M$ là tổng số biển số kiểm thử, $Y_i$ là chuỗi nhãn thực tế (*Ground Truth*) đã chuẩn hóa, $\hat{Y}_i$ là chuỗi dự đoán và $\mathbb{I}(\cdot)$ bằng `1` nếu khớp tuyệt đối từng ký tự, ngược lại bằng `0`.

2. **Tỷ lệ lỗi ký tự (*Character Error Rate — CER*):**
   Dựa trên khoảng cách chỉnh sửa **Levenshtein** $d_{\text{Lev}}(\hat{Y}_i, Y_i) = S_i + D_i + I_i$ (tổng số phép biến đổi tối thiểu gồm thay thế $S_i$, xóa $D_i$ và chèn $I_i$ để biến $\hat{Y}_i$ thành $Y_i$):
   $$\text{CER} = \frac{\sum_{i=1}^{M} (S_i + D_i + I_i)}{\sum_{i=1}^{M} \lvert Y_i \rvert} \times 100\%$$
   Giá trị `CER` **càng nhỏ càng tốt** (`0%` là hoàn hảo).

3. **Độ chính xác mức ký tự (*Character Accuracy*):**
   $$\text{Char Acc} = \max\left(0,\; 1 - \frac{\text{CER}}{100}\right) \times 100\%$$

4. **Chi phí thời gian và tốc độ xử lý (*Latency & FPS*):**
   - Đo riêng thời gian trung bình cho từng khâu trên tập kiểm thử:
     $$t_{\text{total}} = t_{\text{YOLOv11n}} + t_{\text{Preprocess}} + t_{\text{Tesseract}} \quad (\text{ms/ảnh})$$
   - Tốc độ khung hình toàn trình: $\text{FPS} = \dfrac{1000}{t_{\text{total}}}$.

---

## 7. Đối chiếu Lý thuyết giữa Tesseract OCR với EasyOCR và PaddleOCR

| Tiêu chí so sánh | **Tesseract OCR** *(Phần bạn phụ trách)* | **EasyOCR** | **PaddleOCR (PP-OCRv4)** |
|---|---|---|---|
| **Vai trò trong đồ án** | Baseline OCR cổ điển – LSTM | Deep Learning OCR (PyTorch) | Deep Learning OCR siêu nhẹ |
| **Phát hiện vùng chữ** | Cổ điển: Otsu + CCA + Phân tích dòng | Mạng học sâu **CRAFT** | Mạng học sâu **DBNet** |
| **Nhận dạng chuỗi** | Mạng **BiLSTM + CTC** | Mạng **CRNN** (`ResNet/VGG + BiLSTM + CTC`) | Mạng **SVTR-LCNet + CTC** |
| **Ảnh đầu vào tối ưu** | Ảnh nhị phân sạch **`ROI_bin`** (chữ đen nền trắng + viền trắng) | Ảnh xám/màu tăng cường **`ROI_enh`** | Ảnh xám/màu tăng cường **`ROI_enh`** |
| **Phần cứng chạy** | Thuần **CPU** (rất nhẹ, không cần GPU) | **GPU CUDA** (chậm hơn trên CPU) | **CPU / GPU** đều rất nhanh |
| **Mức phụ thuộc tiền xử lý** | **Rất cao** (nhạy mạnh với nghiêng, bóng đổ, viền đen, cỡ chữ) | Trung bình | Thấp – trung bình |
| **Ưu điểm nổi bật** | Mã nguồn mở chuẩn kinh điển, dễ cấu hình `psm`/`whitelist`, minh chứng rõ hiệu quả tiền xử lý XLAS | Dễ tích hợp PyTorch, chịu góc nghiêng và nền phức tạp tốt | Nhanh, độ chính xác cao trên chữ nhỏ/mờ và biển số 2 dòng |
| **Hạn chế chính** | Dễ trả chuỗi rỗng hoặc sai nặng khi ảnh nghiêng lớn, mờ hoặc nhị phân hóa kém | Thời gian khởi tạo & suy luận lâu hơn PaddleOCR | Cài đặt môi trường PaddlePaddle phức tạp hơn trên một số phiên bản Python |

---

## 8. Bộ Câu hỏi Vấn đáp Trọng tâm dành riêng cho Phần Tesseract OCR

1. **Tesseract OCR hiện đại (v4/v5) là thuật toán xử lý ảnh cổ điển hay học sâu?**
   - *Trả lời:* Là kiến trúc **lai giữa xử lý ảnh cổ điển và học sâu**. Khâu tiền xử lý nhị phân hóa (Otsu qua Leptonica) và phân tích bố cục tách dòng (Connected Components, khớp đường cơ sở) sử dụng xử lý ảnh cổ điển; còn khâu nhận dạng chuỗi văn bản bên trong sử dụng mạng học sâu **BiLSTM kết hợp giải mã CTC** (`--oem 1` / `--oem 3`).
2. **Tại sao phải dùng `--psm 7` cho biển 1 dòng và `--psm 6` cho biển 2 dòng thay vì để mặc định `--psm 3`?**
   - *Trả lời:* `--psm 3` giả định ảnh đầu vào là một trang tài liệu đầy đủ nên cố gắng tìm cột, đoạn văn và dễ loại nhầm biển số nhỏ thành nhiễu đồ họa. Khi ảnh đã được `YOLOv11n` cắt sát vùng biển số, `--psm 7` ép Tesseract xử lý toàn vùng như một dòng chữ duy nhất (biển dài), còn `--psm 6` coi toàn vùng là một khối chữ đồng nhất (biển vuông 2 dòng).
3. **Vì sao bắt buộc phải thiết lập `load_system_dawg=0` và `load_freq_dawg=0` khi nhận dạng biển số?**
   - *Trả lời:* Hai tham số này tắt từ điển ngôn ngữ tích hợp của Tesseract. Chuỗi biển số xe là tổ hợp chữ–số phi ngữ nghĩa (như `51F12345`), không nằm trong từ điển tiếng Anh; nếu giữ từ điển bật, Tesseract có xu hướng ép sửa ký tự sang các từ tiếng Anh gần giống gây sai lệch.
4. **Vì sao `Tesseract OCR` nên dùng ảnh nhị phân `ROI_bin` có thêm viền trắng, còn `EasyOCR`/`PaddleOCR` lại dùng ảnh mức xám `ROI_enh`?**
   - *Trả lời:* Tesseract vẫn thực hiện phân tích thành phần liên thông (CCA) và tách dòng trên ảnh nhị phân trước khi đưa vào LSTM; nếu ảnh bị bóng đổ, Otsu toàn cục mặc định của Leptonica sẽ nhị phân hỏng. Đồng thời nếu chữ chạm sát mép ảnh cắt, CCA dễ nối chữ vào viền biên hoặc cắt cụt ký tự đầu/cuối — nên cần nhị phân thích nghi sạch + thêm viền trắng đệm `10–15 px`. Ngược lại, `CRAFT`/`DBNet` học đặc trưng trực tiếp từ gradient mức xám liên tục nên nhị phân cứng có thể làm mất thông tin biên hữu ích.
5. **Cơ chế giải mã CTC trong Tesseract giải quyết vấn đề gì?**
   - *Trả lời:* CTC loại bỏ yêu cầu cắt rời từng ký tự bằng tay và không cần biết trước vị trí chính xác của từng ký tự trong dòng chữ. Nhờ ký tự trống $\epsilon$ và phép rút gọn $\mathcal{B}$, mạng xử lý được ký tự có bề rộng khác nhau và vẫn phân biệt chính xác hai ký tự giống nhau đứng cạnh nhau (ví dụ `88` trong `30H88921`).
6. **Vì sao ta dùng gói ngôn ngữ `-l eng` thay vì `-l vie` cho biển số xe Việt Nam?**
   - *Trả lời:* Biển số xe Việt Nam chỉ sử dụng các chữ cái Latin không dấu (`A–Z`) và chữ số (`0–9`). Gói `-l eng` bao phủ đầy đủ tập ký tự này và kết hợp `whitelist` rất gọn; nếu dùng `-l vie`, không gian nhãn đầu ra chứa thêm hàng chục ký tự có dấu thanh tiếng Việt khiến đinh ốc hoặc vết bẩn phía trên chữ dễ bị nhận nhầm thành dấu sắc, huyền, ngã.
7. **Sự khác nhau giữa độ đo `Plate Exact Match Accuracy` và `CER` là gì? Tại sao phải báo cáo cả hai?**
   - *Trả lời:* `Plate Exact Match` rất khắt khe — một biển 8 ký tự chỉ cần sai duy nhất 1 ký tự (ví dụ `51F12345` đọc thành `51F12346`) vẫn tính là sai hoàn toàn (`0%`). Trong khi đó, `CER` đo tỷ lệ lỗi ở mức từng ký tự dựa trên khoảng cách Levenshtein (ví dụ trên chỉ là `1/8 = 12.5%` lỗi, tức `87.5%` đúng mức ký tự). Báo cáo đồng thời cả hai giúp đánh giá cả độ chính xác sử dụng thực tế lẫn mức độ cải thiện tinh vi khi thêm từng bước tiền xử lý ảnh.
8. **Hạn chế lớn nhất của Tesseract OCR so với EasyOCR và PaddleOCR trong bài toán này là gì?**
   - *Trả lời:* Tesseract có độ bền vững kém hơn trên các biển số nghiêng góc lớn (biến dạng phối cảnh 3D), bị nhòe chuyển động mạnh hoặc độ phân giải quá thấp, do tầng phân tích bố cục cổ điển dễ hỏng trước khi tới mạng LSTM. Tuy nhiên, đây lại là baseline lý tưởng để chứng minh sức mạnh của các kỹ thuật tiền xử lý ảnh số cổ điển trong bài toán *Ablation Study*.

---

## 9. Tài liệu tham khảo (Chuẩn IEEE)

- `[1]` R. Smith, "An overview of the Tesseract OCR engine," in *Proc. 9th Int. Conf. Document Anal. Recognit. (ICDAR)*, Curitiba, Brazil, 2007, pp. 629–633.
- `[2]` A. Graves, S. Fernández, F. Gomez, and J. Schmidhuber, "Connectionist temporal classification: Labelling unsegmented sequence data with recurrent neural networks," in *Proc. 23rd Int. Conf. Mach. Learn. (ICML)*, Pittsburgh, PA, USA, 2006, pp. 369–376.
- `[3]` R. C. Gonzalez and R. E. Woods, *Digital Image Processing*, 4th ed. New York, NY, USA: Pearson, 2018.
- `[4]` Tesseract OCR Documentation, "Improving the quality of the output," GitHub Wiki. [Online]. Available: https://tesseract-ocr.github.io/tessdoc/ImproveQuality.html
