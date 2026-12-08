"""
Kiến trúc mô hình CRNN (CNN + Bidirectional LSTM + CTC) cho nhận diện biển số xe 1 hàng
(bao gồm cả biển 2 hàng đã được ghép ngang bằng chế độ stitch trong preprocess_images.py).

Thành phần chính:
- CRNN: Backbone CNN trích xuất đặc trưng tuần tự theo chiều ngang + 2 tầng BiLSTM + tầng tuyến tính CTC.
- CTCLabelConverter: Mã hóa chuỗi nhãn sang tensor target cho CTCLoss và giải mã Greedy CTC kèm độ tin cậy.
- resize_and_pad_for_crnn: Chuẩn hóa ảnh đầu vào (giữ nguyên tỷ lệ khung hình + đệm phải) dùng chung cho Train & Inference.
"""

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class BidirectionalLSTM(nn.Module):
    """Một khối BiLSTM kết hợp tầng Linear ánh xạ sang không gian ẩn/đầu ra."""

    def __init__(self, n_in: int, n_hidden: int, n_out: int, dropout: float = 0.0):
        super().__init__()
        self.rnn = nn.LSTM(n_in, n_hidden, bidirectional=True)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.embedding = nn.Linear(n_hidden * 2, n_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (T, B, n_in)
        recurrent, _ = self.rnn(x)
        recurrent = self.dropout(recurrent)
        t_steps, batch_size, hidden_dim = recurrent.size()
        out = self.embedding(recurrent.reshape(t_steps * batch_size, hidden_dim))
        return out.reshape(t_steps, batch_size, -1)


class CRNN(nn.Module):
    """
    Mạng CRNN cho ảnh biển số đầu vào kích thước cố định (B, in_channels, img_h=32, img_w=192):
    - CNN giảm chiều cao 32 -> 1 và giảm chiều rộng 192 -> 48 bước thời gian (T = W // 4).
    - 2 tầng BiLSTM học ngữ cảnh hai chiều dọc theo chuỗi ký tự.
    - Đầu ra logits có shape (T, B, num_classes), trong đó index 0 là CTC blank token.
    """

    def __init__(self, num_classes: int, in_channels: int = 1, hidden_size: int = 256, dropout: float = 0.2):
        super().__init__()
        self.num_classes = num_classes
        self.in_channels = in_channels
        self.hidden_size = hidden_size

        self.cnn = nn.Sequential(
            # Stage 1: (B, C, 32, W) -> (B, 64, 16, W/2)
            nn.Conv2d(in_channels, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Stage 2: (B, 64, 16, W/2) -> (B, 128, 8, W/4)
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),

            # Stage 3: (B, 128, 8, W/4) -> (B, 256, 4, W/4) (giữ nguyên chiều rộng W/4)
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),

            # Stage 4: (B, 256, 4, W/4) -> (B, 512, 2, W/4)
            nn.Conv2d(256, 512, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1)),

            # Stage 5: (B, 512, 2, W/4) -> (B, 512, 1, W/4)
            nn.Conv2d(512, 512, kernel_size=(2, 1), stride=1, padding=0, bias=False),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Dropout2d(p=dropout * 0.5) if dropout > 0 else nn.Identity(),
        )

        self.rnn = nn.Sequential(
            BidirectionalLSTM(512, hidden_size, hidden_size, dropout=dropout),
            BidirectionalLSTM(hidden_size, hidden_size, num_classes, dropout=0.0),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, 32, W)
        conv = self.cnn(x)                 # (B, 512, 1, T)
        conv = conv.squeeze(2)             # (B, 512, T)
        conv = conv.permute(2, 0, 1)       # (T, B, 512)
        logits = self.rnn(conv)            # (T, B, num_classes)
        return logits


class CTCLabelConverter:
    """Chuyển đổi giữa chuỗi nhãn văn bản và chỉ số lớp CTC (index 0 dành riêng cho ký tự blank)."""

    def __init__(self, charset: str):
        self.charset = charset
        self.blank_idx = 0
        self.char_to_idx = {ch: i + 1 for i, ch in enumerate(charset)}
        self.idx_to_char = {i + 1: ch for i, ch in enumerate(charset)}
        self.num_classes = len(charset) + 1

    def encode(self, texts):
        """Mã hóa danh sách chuỗi nhãn thành (targets_1d, target_lengths) dùng cho nn.CTCLoss."""
        lengths = []
        encoded = []
        for text in texts:
            seq = [self.char_to_idx[ch] for ch in text if ch in self.char_to_idx]
            encoded.extend(seq)
            lengths.append(len(seq))
        return (
            torch.tensor(encoded, dtype=torch.long),
            torch.tensor(lengths, dtype=torch.long),
        )

    @torch.no_grad()
    def decode_greedy(self, logits: torch.Tensor):
        """
        Giải mã CTC Greedy từ tensor logits (T, B, num_classes).
        Trả về danh sách [(text, avg_confidence), ...] cho từng ảnh trong batch.
        """
        probs = F.softmax(logits.float(), dim=2)          # (T, B, C)
        max_probs, max_indices = probs.max(dim=2)         # (T, B)
        max_probs = max_probs.permute(1, 0).cpu().numpy() # (B, T)
        max_indices = max_indices.permute(1, 0).cpu().numpy()

        results = []
        for idx_seq, prob_seq in zip(max_indices, max_probs):
            chars = []
            confs = []
            prev = self.blank_idx
            for idx, p in zip(idx_seq, prob_seq):
                if idx != self.blank_idx and idx != prev:
                    chars.append(self.idx_to_char.get(int(idx), ""))
                    confs.append(float(p))
                prev = idx
            text = "".join(chars)
            avg_conf = float(np.mean(confs)) if confs else 0.0
            results.append((text, avg_conf))
        return results


def resize_and_pad_for_crnn(img_bgr: np.ndarray, img_h: int = 32, img_w: int = 192) -> np.ndarray:
    """
    Chuẩn hóa ảnh đầu vào CRNN (dùng chung cho cả Train và Inference):
    - Chuyển ảnh mức xám 1 kênh.
    - Resize giữ nguyên tỷ lệ khung hình về chiều cao img_h (mặc định 32px).
    - Nếu chiều rộng < img_w: đệm bên phải bằng màu nền sáng (phân vị 80%) để không kéo méo ký tự.
    - Nếu chiều rộng > img_w: thu gọn về đúng img_w.
    - Chuẩn hóa giá trị pixel về [-1.0, 1.0], trả về mảng float32 shape (1, img_h, img_w).
    """
    if img_bgr.ndim == 3:
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    else:
        gray = img_bgr

    h, w = gray.shape[:2]
    new_w = max(1, int(round(w * (img_h / float(max(1, h))))))

    if new_w >= img_w:
        resized = cv2.resize(gray, (img_w, img_h), interpolation=cv2.INTER_AREA if new_w > img_w else cv2.INTER_CUBIC)
        canvas = resized
    else:
        interp = cv2.INTER_CUBIC if new_w > w else cv2.INTER_AREA
        resized = cv2.resize(gray, (new_w, img_h), interpolation=interp)
        pad_val = int(np.percentile(resized, 80))
        canvas = np.full((img_h, img_w), pad_val, dtype=np.uint8)
        canvas[:, :new_w] = resized

    norm = (canvas.astype(np.float32) / 255.0 - 0.5) / 0.5
    return norm[np.newaxis, :, :]


if __name__ == "__main__":
    # Kiểm tra nhanh kiến trúc và kích thước đầu ra của CRNN
    dummy_charset = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    converter = CTCLabelConverter(dummy_charset)
    model = CRNN(num_classes=converter.num_classes, in_channels=1, hidden_size=256)
    x = torch.randn(4, 1, 32, 192)
    out = model(x)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Input shape : {tuple(x.shape)}")
    print(f"Output shape: {tuple(out.shape)} (T={out.shape[0]}, B={out.shape[1]}, C={out.shape[2]})")
    print(f"Trainable params: {n_params:,}")
