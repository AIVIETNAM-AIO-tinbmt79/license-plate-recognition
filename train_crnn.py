"""
Script huấn luyện mô hình CRNN + CTC Loss trên dữ liệu đã tiền xử lý trong data_crnn_clean/.

Tính năng chính:
- Dùng kiến trúc CRNN & CTCLabelConverter từ model_crnn.py.
- Data Augmentation chuyên biệt cho biển số (motion blur, hạ rồi phóng độ phân giải, xoay/nghiêng nhẹ,
  đổ bóng bất đồng đều, đổi sáng/tương phản, nhiễu hạt) — áp dụng mạnh hơn cho ảnh synthetic (generated)
  để thu hẹp khoảng cách miền (domain gap) sang ảnh camera thực tế.
- Hỗ trợ Mixed Precision (AMP) trên GPU CUDA, gradient clipping, lịch học OneCycleLR.
- Đánh giá mỗi epoch trên tập val.csv (100% ảnh thật): val_loss, Plate Accuracy (Exact Match %) và Char Accuracy.
- Tự động lưu best_crnn.pt, last_crnn.pt, training_log.csv và xuất best_crnn.onnx để chạy nhanh trên CPU.

Cách chạy:
    python train_crnn.py
    python train_crnn.py --epochs 60 --batch-size 64 --lr 1e-3
    python train_crnn.py --resume experiments/crnn/last_crnn.pt
"""

import argparse
import csv
import os
import random
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from model_crnn import CRNN, CTCLabelConverter, resize_and_pad_for_crnn


def parse_args():
    parser = argparse.ArgumentParser(description="Huấn luyện mô hình CRNN + CTC trên data_crnn_clean")
    parser.add_argument("--data-dir", type=str, default="data_crnn_clean", help="Thư mục dữ liệu sạch từ preprocess_images.py")
    parser.add_argument("--save-dir", type=str, default="experiments/crnn", help="Thư mục lưu trọng số & log huấn luyện")
    parser.add_argument("--epochs", type=int, default=60, help="Số epoch huấn luyện (mặc định: 60)")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size (mặc định: 64)")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate tối đa cho OneCycleLR (mặc định: 1e-3)")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="Weight decay cho AdamW")
    parser.add_argument("--img-h", type=int, default=32, help="Chiều cao ảnh đầu vào CRNN (mặc định: 32)")
    parser.add_argument("--img-w", type=int, default=192, help="Chiều rộng ảnh đầu vào CRNN (mặc định: 192)")
    parser.add_argument("--hidden-size", type=int, default=256, help="Kích thước tầng ẩn BiLSTM")
    parser.add_argument("--dropout", type=float, default=0.2, help="Tỷ lệ Dropout chống overfitting")
    parser.add_argument("--workers", type=int, default=4, help="Số luồng DataLoader (đặt 0 nếu gặp lỗi trên Windows)")
    parser.add_argument("--seed", type=int, default=42, help="Seed cố định kết quả")
    parser.add_argument("--resume", type=str, default="", help="Đường dẫn checkpoint (.pt) để tiếp tục huấn luyện")
    parser.add_argument("--no-onnx", action="store_true", help="Tắt bước tự động xuất best_crnn.onnx sau khi train")
    return parser.parse_args()


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def augment_plate_image(img_bgr: np.ndarray, strong: bool = False) -> np.ndarray:
    """
    Tăng cường dữ liệu mô phỏng điều kiện camera giao thông thực tế:
    - Xoay/nghiêng phối cảnh nhẹ (affine/shear)
    - Hạ độ phân giải rồi phóng to lại (mô phỏng xe ở xa)
    - Motion blur / Gaussian blur
    - Đổi độ sáng, tương phản, đổ bóng gradient bất đồng đều và nhiễu hạt
    """
    out = img_bgr.copy()
    h, w = out.shape[:2]
    p_scale = 1.0 if strong else 0.65

    # 1. Biến đổi hình học nhẹ (xoay ±4°, nghiêng shear nhẹ, dịch chuyển 2%)
    if random.random() < 0.65 * p_scale:
        angle = random.uniform(-4.0, 4.0)
        shear = random.uniform(-0.08, 0.08)
        scale = random.uniform(0.95, 1.04)
        M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, scale)
        M[0, 1] += shear
        M[0, 2] += random.uniform(-0.02, 0.02) * w
        M[1, 2] += random.uniform(-0.03, 0.03) * h
        out = cv2.warpAffine(out, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    # 2. Mô phỏng ảnh mờ từ xa (hạ độ phân giải rồi phóng to lại)
    if random.random() < 0.45 * p_scale and h >= 16 and w >= 32:
        down_scale = random.uniform(0.45, 0.80)
        dw, dh = max(16, int(w * down_scale)), max(10, int(h * down_scale))
        small = cv2.resize(out, (dw, dh), interpolation=cv2.INTER_AREA)
        out = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)

    # 3. Nhòe chuyển động (Motion Blur) hoặc Gaussian Blur
    if random.random() < 0.40 * p_scale:
        if random.random() < 0.5:
            k = random.choice([3, 5])
            kernel = np.zeros((k, k), dtype=np.float32)
            if random.random() < 0.7:
                kernel[k // 2, :] = 1.0 / k  # Nhòe ngang
            else:
                kernel[:, k // 2] = 1.0 / k  # Nhòe dọc
            out = cv2.filter2D(out, -1, kernel)
        else:
            sigma = random.uniform(0.4, 1.2)
            out = cv2.GaussianBlur(out, (3, 3), sigmaX=sigma)

    # 4. Thay đổi độ sáng, tương phản & bóng râm gradient
    if random.random() < 0.75 * p_scale:
        alpha = random.uniform(0.70, 1.30)  # Tương phản
        beta = random.uniform(-35, 35)      # Độ sáng
        out_f = out.astype(np.float32) * alpha + beta

        # Tạo bóng râm đổ nghiêng ngang/dọc
        if random.random() < 0.5:
            g_start = random.uniform(0.60, 1.05)
            g_end = random.uniform(0.60, 1.05)
            if random.random() < 0.5:
                grad = np.linspace(g_start, g_end, w, dtype=np.float32)[np.newaxis, :, np.newaxis]
            else:
                grad = np.linspace(g_start, g_end, h, dtype=np.float32)[:, np.newaxis, np.newaxis]
            out_f = out_f * grad

        out = np.clip(out_f, 0, 255).astype(np.uint8)

    # 5. Nhiễu hạt cảm biến Gaussian nhẹ
    if random.random() < 0.40 * p_scale:
        sigma_n = random.uniform(3.0, 11.0)
        noise = np.random.normal(0.0, sigma_n, out.shape).astype(np.float32)
        out = np.clip(out.astype(np.float32) + noise, 0, 255).astype(np.uint8)

    return out


class LicensePlateCRNNDataset(Dataset):
    """Dataset nạp ảnh biển số sạch từ train.csv / val.csv cho CRNN."""

    def __init__(self, data_dir: str, csv_name: str, img_h: int = 32, img_w: int = 192, is_train: bool = True):
        self.data_dir = data_dir
        self.img_h = img_h
        self.img_w = img_w
        self.is_train = is_train
        self.samples = []

        csv_path = os.path.join(data_dir, csv_name)
        with open(csv_path, mode="r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                self.samples.append((row["image"], row["label"], row.get("source", "cropped")))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        rel_path, label, source = self.samples[idx]
        img_path = os.path.join(self.data_dir, rel_path)
        img = cv2.imread(img_path)
        if img is None:
            img = np.full((self.img_h, self.img_w, 3), 128, dtype=np.uint8)

        if self.is_train:
            # Tăng cường mạnh hơn trên ảnh synthetic (generated) để mô phỏng điều kiện thực tế
            aug_prob = 0.85 if source == "generated" else 0.55
            if random.random() < aug_prob:
                img = augment_plate_image(img, strong=(source == "generated"))

        tensor_np = resize_and_pad_for_crnn(img, img_h=self.img_h, img_w=self.img_w)
        return torch.from_numpy(tensor_np), label


def levenshtein_distance(s1: str, s2: str) -> int:
    """Tính khoảng cách chỉnh sửa (Levenshtein) để đo tỷ lệ lỗi ký tự (CER)."""
    if len(s1) < len(s2):
        s1, s2 = s2, s1
    if len(s2) == 0:
        return len(s1)
    prev = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1, start=1):
        curr = [i]
        for j, c2 in enumerate(s2, start=1):
            cost = 0 if c1 == c2 else 1
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def evaluate(model, loader, criterion, converter, device, use_amp: bool):
    model.eval()
    total_loss = 0.0
    total_samples = 0
    exact_matches = 0
    total_edit_dist = 0
    total_gt_chars = 0
    sample_preds = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            targets, target_lengths = converter.encode(labels)
            targets = targets.to(device)
            target_lengths = target_lengths.to(device)

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(images)  # (T, B, C)

            log_probs = F.log_softmax(logits.float(), dim=2)
            t_steps, batch_size, _ = log_probs.size()
            input_lengths = torch.full((batch_size,), t_steps, dtype=torch.long, device=device)

            loss = criterion(log_probs, targets, input_lengths, target_lengths)
            total_loss += float(loss.item()) * batch_size
            total_samples += batch_size

            decoded = converter.decode_greedy(logits)
            for (pred_text, conf), gt_text in zip(decoded, labels):
                if pred_text == gt_text:
                    exact_matches += 1
                total_edit_dist += levenshtein_distance(pred_text, gt_text)
                total_gt_chars += len(gt_text)
                if len(sample_preds) < 5:
                    sample_preds.append((gt_text, pred_text, conf))

    avg_loss = total_loss / max(1, total_samples)
    plate_acc = exact_matches / max(1, total_samples)
    char_acc = max(0.0, 1.0 - (total_edit_dist / max(1, total_gt_chars)))
    return avg_loss, plate_acc, char_acc, sample_preds


def export_to_onnx(model, img_h: int, img_w: int, onnx_path: str):
    """Xuất mô hình CRNN tốt nhất sang định dạng ONNX để chạy siêu nhanh trên CPU."""
    model_cpu = model.to("cpu").eval()
    dummy_input = torch.randn(1, model_cpu.in_channels, img_h, img_w, dtype=torch.float32)
    torch.onnx.export(
        model_cpu,
        dummy_input,
        onnx_path,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch_size"}, "logits": {1: "batch_size"}},
        opset_version=14,
    )
    print(f"[ONNX] Đã xuất mô hình tối ưu CPU tại: {onnx_path}")


def main():
    args = parse_args()
    set_seed(args.seed)
    os.makedirs(args.save_dir, exist_ok=True)

    charset_path = os.path.join(args.data_dir, "charset.txt")
    if not os.path.exists(charset_path):
        raise FileNotFoundError(f"Không tìm thấy {charset_path}. Hãy chạy preprocess_images.py trước!")

    with open(charset_path, mode="r", encoding="utf-8") as f:
        charset = f.read().strip()

    converter = CTCLabelConverter(charset)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    print(f"Thiết bị huấn luyện : {device}" + (f" ({torch.cuda.get_device_name(0)})" if use_amp else ""))
    print(f"Bảng ký tự ({len(charset)} + 1 blank): {charset}")

    train_dataset = LicensePlateCRNNDataset(args.data_dir, "train.csv", args.img_h, args.img_w, is_train=True)
    val_dataset = LicensePlateCRNNDataset(args.data_dir, "val.csv", args.img_h, args.img_w, is_train=False)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=use_amp,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=use_amp,
    )
    print(f"Số mẫu Train: {len(train_dataset)} | Số mẫu Val (100% ảnh thật): {len(val_dataset)}")

    model = CRNN(
        num_classes=converter.num_classes,
        in_channels=1,
        hidden_size=args.hidden_size,
        dropout=args.dropout,
    ).to(device)

    criterion = nn.CTCLoss(blank=converter.blank_idx, zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=args.lr,
        epochs=args.epochs,
        steps_per_epoch=max(1, len(train_loader)),
        pct_start=0.15,
    )
    scaler = torch.amp.GradScaler(device="cuda", enabled=use_amp)

    start_epoch = 1
    best_plate_acc = 0.0

    if args.resume and os.path.exists(args.resume):
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        best_plate_acc = ckpt.get("best_plate_acc", 0.0)
        start_epoch = ckpt.get("epoch", 0) + 1
        print(f"Đã nạp checkpoint từ {args.resume} (tiếp tục từ epoch {start_epoch}, best_plate_acc={best_plate_acc:.4f})")

    log_path = os.path.join(args.save_dir, "training_log.csv")
    log_file = open(log_path, mode="w", newline="", encoding="utf-8")
    log_writer = csv.DictWriter(
        log_file,
        fieldnames=["epoch", "lr", "train_loss", "val_loss", "plate_acc", "char_acc", "epoch_time_s"],
    )
    log_writer.writeheader()

    best_ckpt_path = os.path.join(args.save_dir, "best_crnn.pt")
    last_ckpt_path = os.path.join(args.save_dir, "last_crnn.pt")

    print("\n================ BẮT ĐẦU HUẤN LUYỆN CRNN ================")
    t_total = time.perf_counter()

    for epoch in range(start_epoch, args.epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        running_loss = 0.0
        n_train = 0

        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            targets, target_lengths = converter.encode(labels)
            targets = targets.to(device)
            target_lengths = target_lengths.to(device)

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(images)  # (T, B, C)

            # Tính log_softmax & CTCLoss ở float32 để ổn định số học tuyệt đối (tránh NaN)
            log_probs = F.log_softmax(logits.float(), dim=2)
            t_steps, batch_size, _ = log_probs.size()
            input_lengths = torch.full((batch_size,), t_steps, dtype=torch.long, device=device)

            loss = criterion(log_probs, targets, input_lengths, target_lengths)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            running_loss += float(loss.item()) * batch_size
            n_train += batch_size

        train_loss = running_loss / max(1, n_train)
        val_loss, plate_acc, char_acc, sample_preds = evaluate(model, val_loader, criterion, converter, device, use_amp)
        ep_time = time.perf_counter() - t_ep
        cur_lr = optimizer.param_groups[0]["lr"]

        log_writer.writerow({
            "epoch": epoch,
            "lr": round(cur_lr, 6),
            "train_loss": round(train_loss, 4),
            "val_loss": round(val_loss, 4),
            "plate_acc": round(plate_acc, 4),
            "char_acc": round(char_acc, 4),
            "epoch_time_s": round(ep_time, 2),
        })
        log_file.flush()

        is_best = plate_acc > best_plate_acc
        if is_best:
            best_plate_acc = plate_acc

        ckpt_payload = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "charset": charset,
            "img_h": args.img_h,
            "img_w": args.img_w,
            "hidden_size": args.hidden_size,
            "best_plate_acc": best_plate_acc,
        }
        torch.save(ckpt_payload, last_ckpt_path)
        if is_best:
            torch.save(ckpt_payload, best_ckpt_path)

        mark = " *BEST*" if is_best else ""
        print(
            f"Epoch [{epoch:02d}/{args.epochs:02d}] | "
            f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
            f"Plate Acc: {plate_acc*100:5.2f}% | Char Acc: {char_acc*100:5.2f}% | "
            f"LR: {cur_lr:.2e} | {ep_time:.1f}s{mark}"
        )

        if epoch == 1 or epoch % 5 == 0 or is_best:
            preview = " | ".join([f"GT:{gt}->Pred:{pr}({c:.2f})" for gt, pr, c in sample_preds[:4]])
            print(f"   Mẫu Val: {preview}")

    log_file.close()
    total_min = (time.perf_counter() - t_total) / 60.0
    print(f"\n[HOÀN TẤT] Thời gian: {total_min:.2f} phút | Best Val Plate Acc: {best_plate_acc*100:.2f}%")
    print(f"Trọng số tốt nhất: {best_ckpt_path}")

    if not args.no_onnx and os.path.exists(best_ckpt_path):
        best_ckpt = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(best_ckpt["model_state_dict"])
        export_to_onnx(model, args.img_h, args.img_w, os.path.join(args.save_dir, "best_crnn.onnx"))


if __name__ == "__main__":
    main()
