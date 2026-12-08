"""
Script làm sạch, lọc lỗi ảnh/nhãn và chuẩn hóa dữ liệu biển số cho huấn luyện CRNN (+ CTC Loss).

Tính năng chính:
1. Kiểm tra & loại bỏ:
   - Ảnh mồ côi (không có nhãn trong CSV) và nhãn mồ côi (không có file ảnh).
   - Dòng trùng tên file, thiếu cột, nhãn rỗng hoặc sai ký tự/độ dài bất thường (vd: '71578').
   - Ảnh hỏng (corrupt), ảnh quá nhỏ vỡ hạt, tỷ lệ khung hình bị cắt cụt (aspect ratio bất thường).
   - Ảnh quá tối/chói mất chi tiết hoặc quá mờ (phương sai Laplacian quá thấp).
   - (Tùy chọn --ocr-verify) Kiểm tra chéo bằng PaddleOCR để phát hiện ảnh sai nhãn / cắt lẹm.
2. Chuẩn hóa & kiểm tra cắt lỗi cho CRNN (Stitch):
   - Tự động nắn thẳng góc nghiêng (deskew) trước khi cắt 2 hàng trên ảnh thật.
   - Tìm khe hở giữa 2 hàng bằng chiếu ngang Sobel dọc và kiểm định độ sâu khe cắt (valley_ratio) +
     cân bằng 2 đỉnh chữ để loại bỏ các ca cắt lẹm vào chữ hoặc không tách rõ 2 hàng.
   - Cắt đôi và ghép ngang thành 1 hàng duy nhất (chuẩn đầu vào CRNN + CTC Loss).
3. Tự động chia tập train.csv / val.csv chuẩn (Validation CHỈ dùng ảnh thật cropped, không trộn generated)
   và xuất bảng ký tự charset.txt + nhật ký ảnh bị loại rejected_log.csv.

Cách chạy:
    python preprocess_images.py
    python preprocess_images.py --min-w 36 --min-h 16
    python preprocess_images.py --ocr-verify   # Bật kiểm tra chéo nhãn lỗi bằng PaddleOCR (chậm hơn)
"""

import argparse
import csv
import os
import random
import re
from collections import Counter

import cv2
import numpy as np

# Bộ ký tự hợp lệ tổng quát (chữ hoa Latin, chữ số, chữ Đ Việt Nam và dấu cách ngăn cách 2 hàng)
VALID_LABEL_PATTERN = re.compile(r'^[A-Z0-9Đ ]+$')


def parse_args():
    parser = argparse.ArgumentParser(description="Lọc ảnh/nhãn lỗi và tiền xử lý dataset cho CRNN")
    parser.add_argument("--data-dir", type=str, default="data_crnn", help="Thư mục dataset gốc (mặc định: data_crnn)")
    parser.add_argument("--out-dir", type=str, default="data_crnn_clean", help="Thư mục xuất dữ liệu sạch")
    parser.add_argument("--min-w", type=int, default=36, help="Chiều rộng tối thiểu của ảnh (px)")
    parser.add_argument("--min-h", type=int, default=16, help="Chiều cao tối thiểu của ảnh 1 hàng (px)")
    parser.add_argument("--min-h-2line", type=int, default=24, help="Chiều cao tối thiểu của ảnh 2 hàng (px)")
    parser.add_argument("--min-blur", type=float, default=25.0, help="Ngưỡng phương sai Laplacian tối thiểu (lọc ảnh quá mờ)")
    parser.add_argument("--max-valley-ratio", type=float, default=0.72, help="Tỷ lệ đáy khe/đỉnh chữ tối đa để chấp nhận đường cắt 2 hàng")
    parser.add_argument("--min-len", type=int, default=6, help="Số ký tự tối thiểu của nhãn (không tính dấu cách)")
    parser.add_argument("--max-len", type=int, default=10, help="Số ký tự tối đa của nhãn (không tính dấu cách)")
    parser.add_argument("--val-ratio", type=float, default=0.15, help="Tỷ lệ tập validation (chỉ lấy từ ảnh thật cropped)")
    parser.add_argument("--seed", type=int, default=42, help="Seed chia tập train/val")
    parser.add_argument(
        "--ocr-verify",
        action="store_true",
        help="Dùng PaddleOCR kiểm tra chéo ảnh thật cropped để phát hiện & loại bỏ mẫu sai nhãn/cắt cụt"
    )
    return parser.parse_args()


def normalize_label(raw_label: str) -> str:
    """Chuẩn hóa nhãn: viết hoa, bỏ khoảng trắng thừa hai đầu và gom nhiều dấu cách liên tiếp."""
    cleaned = re.sub(r'\s+', ' ', raw_label.strip().upper())
    return cleaned


def _order_rect_points_upright(pts: np.ndarray):
    """
    Sắp xếp 4 đỉnh của minAreaRect thành [TL, TR, BR, BL] dựa theo cạnh dài (hỗ trợ góc nghiêng tới ±38°),
    trả về (quad, rw, rh, angle_deg).
    """
    pts = np.asarray(pts, dtype=np.float32)
    # 4 cạnh liên tiếp của hình chữ nhật xoay
    edges = [pts[(i + 1) % 4] - pts[i] for i in range(4)]
    lens = [float(np.linalg.norm(e)) for e in edges]
    # Cạnh dài nhất là cạnh ngang của biển số (biển số luôn rộng >= cao)
    long_idx = 0 if (lens[0] + lens[2]) >= (lens[1] + lens[3]) else 1
    e = edges[long_idx]
    if e[0] < 0:
        e = -e
    angle_deg = float(np.degrees(np.arctan2(e[1], max(1e-5, e[0]))))

    # Chiếu các đỉnh lên trục ngang (u) và trục dọc (v) theo góc biển số để gán chính xác TL, TR, BR, BL
    rad = np.radians(angle_deg)
    u_axis = np.array([np.cos(rad), np.sin(rad)], dtype=np.float32)
    v_axis = np.array([-np.sin(rad), np.cos(rad)], dtype=np.float32)
    center = np.mean(pts, axis=0)
    rel = pts - center
    u = rel @ u_axis
    v = rel @ v_axis

    v_order = np.argsort(v)
    top2 = v_order[:2]
    bot2 = v_order[2:]
    tl = pts[top2[np.argmin(u[top2])]]
    tr = pts[top2[np.argmax(u[top2])]]
    bl = pts[bot2[np.argmin(u[bot2])]]
    br = pts[bot2[np.argmax(u[bot2])]]
    quad = np.array([tl, tr, br, bl], dtype=np.float32)
    rw = float(np.linalg.norm(tr - tl))
    rh = float(np.linalg.norm(bl - tl))
    return quad, rw, rh, angle_deg


def rectify_plate_if_tilted(img_bgr: np.ndarray) -> np.ndarray:
    """
    Nắn phối cảnh phẳng (Perspective Rectification) cho biển số bị chụp nghiêng (tới ±38°):
    - Cứu các biển 1 hàng bị chụp chéo (tránh nhận nhầm tỷ lệ w/h < 2.2 thành biển 2 hàng).
    - Nắn thẳng biển 2 hàng bị nghiêng để khe ngang giữa 2 hàng nằm phẳng trước khi cắt stitch.
    """
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask_eroded = cv2.erode(mask, np.ones((3, 3), dtype=np.uint8), iterations=1)

    for cur_mask in (mask_eroded, mask):
        contours, _ = cv2.findContours(cur_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best_cnt, best_area = None, 0.0
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 0.22 * w * h or area > 0.96 * w * h:
                continue
            if cv2.pointPolygonTest(cnt, (w * 0.5, h * 0.5), False) < 0:
                continue
            if area > best_area:
                best_area, best_cnt = area, cnt

        if best_cnt is not None:
            pts = cv2.boxPoints(cv2.minAreaRect(best_cnt))
            quad, rw, rh, angle_deg = _order_rect_points_upright(pts)
            ar_rect = rw / max(1.0, rh)
            # Chỉ nắn khi góc nghiêng rõ (2°..38°) và hình chữ nhật sau nắn có kích thước/tỷ lệ hợp lý
            if 2.0 <= abs(angle_deg) <= 38.0 and rw >= 32 and rh >= 16 and 0.9 <= ar_rect <= 6.2:
                out_w = max(32, int(round(rw)))
                out_h = max(16, int(round(rh)))
                dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], dtype=np.float32)
                M = cv2.getPerspectiveTransform(quad, dst)
                return cv2.warpPerspective(
                    img_bgr, M, (out_w, out_h),
                    flags=cv2.INTER_CUBIC,
                    borderMode=cv2.BORDER_REPLICATE
                )
            break

    return img_bgr


def find_two_line_split_y(img_bgr: np.ndarray, max_valley_ratio: float = 0.72):
    """
    Tìm vị trí đường cắt ngang tối ưu giữa hàng 1 và hàng 2 bằng biểu đồ chiếu ngang đạo hàm dọc Sobel,
    đồng thời kiểm định độ sâu khe cắt để phát hiện các ca cắt lỗi (biển 1 hàng nghiêng hoặc 2 hàng dính/chồng chữ).
    Trả về: (split_y: int, is_valid_split: bool, valley_ratio: float)
    """
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    sobel_x = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    x1, x2 = int(w * 0.06), max(int(w * 0.94), int(w * 0.06) + 1)
    proj_y = np.mean(sobel_x[:, x1:x2], axis=1)
    proj_smooth = cv2.GaussianBlur(proj_y.reshape(-1, 1), (1, 7), 0).ravel()

    y_start, y_end = int(h * 0.35), int(h * 0.65)
    if y_end <= y_start:
        return h // 2, False, 1.0

    split_y = y_start + int(np.argmin(proj_smooth[y_start:y_end]))
    valley_val = float(proj_smooth[split_y])

    top_slice = proj_smooth[int(h * 0.08):split_y]
    bot_slice = proj_smooth[split_y:int(h * 0.92)]
    if top_slice.size == 0 or bot_slice.size == 0:
        return split_y, False, 1.0

    top_peak = float(np.max(top_slice))
    bot_peak = float(np.max(bot_slice))
    min_peak = min(top_peak, bot_peak)
    max_peak = max(top_peak, bot_peak)

    if min_peak < 1e-3:
        return split_y, False, 1.0

    valley_ratio = valley_val / min_peak
    peak_balance = min_peak / max_peak

    # Đường cắt hợp lệ khi cả 2 hàng đều có mật độ biên chữ rõ (peak_balance >= 0.30)
    # và khe ở giữa thấp hơn hẳn 2 đỉnh chữ (valley_ratio <= max_valley_ratio)
    is_valid_split = (valley_ratio <= max_valley_ratio) and (peak_balance >= 0.30)
    return split_y, is_valid_split, valley_ratio


def stitch_two_line_to_one(img_bgr: np.ndarray, split_y: int, target_h: int = 48) -> np.ndarray:
    """Tách ảnh biển số 2 hàng tại split_y rồi ghép ngang thành 1 hàng duy nhất cho CRNN + CTC."""
    h, w = img_bgr.shape[:2]
    overlap = max(1, int(h * 0.03))

    top_row = img_bgr[:min(h, split_y + overlap), :]
    bot_row = img_bgr[max(0, split_y - overlap):, :]

    def _resize_to_h(strip):
        sh, sw = strip.shape[:2]
        new_w = max(1, int(round(sw * (target_h / float(max(1, sh))))))
        return cv2.resize(strip, (new_w, target_h), interpolation=cv2.INTER_CUBIC)

    top_r = _resize_to_h(top_row)
    bot_r = _resize_to_h(bot_row)

    # Thêm khoảng đệm nhỏ ở giữa 2 hàng bằng màu nền sáng của biển để ký tự cuối hàng 1 không dính hàng 2
    bg_color = tuple(int(v) for v in np.percentile(img_bgr.reshape(-1, 3), 80, axis=0))
    gap = np.full((target_h, 6, 3), bg_color, dtype=np.uint8)
    return np.hstack([top_r, gap, bot_r])


def check_image_quality(img_bgr: np.ndarray, args, is_generated: bool = False):
    """
    Kiểm tra toàn diện chất lượng ảnh:
    - Kích thước tối thiểu (lọc ảnh vỡ hạt quá nhỏ)
    - Tỷ lệ khung hình (lọc ảnh bị cắt cụt)
    - Độ sáng & độ tương phản (lọc ảnh đen kịt/cháy trắng)
    - Độ nét Laplacian (lọc ảnh nhòe không đọc được)
    Trả về (is_valid: bool, reason: str, is_two_line: bool)
    """
    if img_bgr is None or img_bgr.size == 0 or img_bgr.ndim != 3:
        return False, "corrupt_image", False

    h, w = img_bgr.shape[:2]
    ar = w / float(max(1, h))
    is_two_line = ar < 2.2

    if ar < 0.75 or ar > 6.5:
        return False, f"extreme_aspect_ratio({ar:.2f})", is_two_line

    if not is_generated:
        min_h_req = args.min_h_2line if is_two_line else args.min_h
        if w < args.min_w or h < min_h_req:
            return False, f"too_small({w}x{h})", is_two_line

        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        mean_val = float(np.mean(gray))
        std_val = float(np.std(gray))
        if mean_val < 20.0 or mean_val > 245.0:
            return False, f"bad_exposure(mean={mean_val:.1f})", is_two_line
        if std_val < 12.0:
            return False, f"low_contrast(std={std_val:.1f})", is_two_line

        lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        if lap_var < args.min_blur:
            return False, f"too_blurry(lap={lap_var:.1f})", is_two_line

    return True, "ok", is_two_line


def init_optional_ocr():
    """Khởi tạo PaddleOCR chỉ khi người dùng bật cờ --ocr-verify."""
    from paddleocr import PaddleOCR
    return PaddleOCR(
        use_angle_cls=False,
        lang='en',
        use_gpu=False,
        show_log=False,
        det_db_thresh=0.20,
        det_db_box_thresh=0.30,
        det_db_unclip_ratio=1.8
    )


def verify_label_with_ocr(ocr_engine, img_bgr: np.ndarray, expected_label: str) -> bool:
    """
    Kiểm tra chéo nhanh bằng PaddleOCR để loại bỏ ảnh sai nhãn hoàn toàn hoặc bị cắt mất nửa biển.
    Chấp nhận mẫu nếu độ tương đồng chuỗi >= 0.45 (chỉ lọc ca lệch nhãn nặng, không lọc quá tay ảnh khó).
    """
    from difflib import SequenceMatcher

    h, w = img_bgr.shape[:2]
    target_h = 96 if (w / float(max(1, h))) < 2.2 else 48
    up = cv2.resize(img_bgr, (max(1, int(w * (target_h / float(h)))), target_h), interpolation=cv2.INTER_CUBIC)
    padded = cv2.copyMakeBorder(up, 8, 8, 8, 8, cv2.BORDER_REPLICATE)
    res = ocr_engine.ocr(padded, det=True, rec=True, cls=False)
    if not res or not res[0]:
        return True  # Nếu OCR không bắt được box (ảnh khó/mờ nhẹ), vẫn giữ lại để không bỏ sót dữ liệu khó

    # Sắp xếp từ trên xuống dưới, trái sang phải
    items = []
    for box, (txt, conf) in res[0]:
        pts = np.array(box, dtype=np.float32)
        items.append((float(np.mean(pts[:, 1])), float(np.mean(pts[:, 0])), txt, float(conf)))
    items.sort(key=lambda x: (round(x[0] / max(1.0, target_h * 0.35)), x[1]))

    pred_str = re.sub(r'[^A-Z0-9]', '', "".join(x[2] for x in items).upper())
    avg_conf = float(np.mean([x[3] for x in items]))
    gt_str = re.sub(r'[^A-Z0-9]', '', expected_label.upper().replace('Đ', 'D'))

    # Chỉ loại bỏ khi OCR đọc rất tự tin (conf >= 0.80) nhưng khác hẳn nhãn gốc (ratio < 0.45)
    if avg_conf >= 0.80 and len(pred_str) >= 4:
        sim = SequenceMatcher(None, pred_str, gt_str).ratio()
        if sim < 0.45:
            return False
    return True


def process_subset(csv_path, img_dir, source_tag, out_img_dir, args, ocr_engine=None):
    valid_records = []
    rejected_records = []
    reason_stats = Counter()

    if not os.path.exists(csv_path) or not os.path.isdir(img_dir):
        print(f"[CẢNH BÁO] Bỏ qua {source_tag}: không tìm thấy {csv_path} hoặc {img_dir}")
        return valid_records, rejected_records, reason_stats

    disk_files = {
        f for f in os.listdir(img_dir)
        if os.path.isfile(os.path.join(img_dir, f)) and f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))
    }

    seen_files = set()
    is_generated = (source_tag == "generated")

    with open(csv_path, mode="r", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        for row_idx, row in enumerate(reader, start=2):
            if len(row) < 2:
                reason_stats["malformed_csv_row"] += 1
                rejected_records.append({"source": source_tag, "filename": f"row_{row_idx}", "label": "", "reason": "malformed_csv_row"})
                continue

            fname = os.path.basename(row[0].strip())
            raw_lbl = row[1]
            plate_type = row[2].strip() if len(row) >= 3 else "0"

            if not fname:
                reason_stats["empty_filename"] += 1
                rejected_records.append({"source": source_tag, "filename": f"row_{row_idx}", "label": raw_lbl, "reason": "empty_filename"})
                continue

            if fname in seen_files:
                reason_stats["duplicate_filename"] += 1
                rejected_records.append({"source": source_tag, "filename": fname, "label": raw_lbl, "reason": "duplicate_filename"})
                continue
            seen_files.add(fname)

            img_path = os.path.join(img_dir, fname)
            if not os.path.exists(img_path):
                reason_stats["missing_image_file"] += 1
                rejected_records.append({"source": source_tag, "filename": fname, "label": raw_lbl, "reason": "missing_image_file"})
                continue

            norm_lbl = normalize_label(raw_lbl)
            no_space_lbl = norm_lbl.replace(" ", "")
            if not norm_lbl:
                reason_stats["empty_label"] += 1
                rejected_records.append({"source": source_tag, "filename": fname, "label": raw_lbl, "reason": "empty_label"})
                continue
            if not VALID_LABEL_PATTERN.match(norm_lbl):
                reason_stats["invalid_characters"] += 1
                rejected_records.append({"source": source_tag, "filename": fname, "label": norm_lbl, "reason": "invalid_characters"})
                continue
            if not (args.min_len <= len(no_space_lbl) <= args.max_len):
                reason_stats["invalid_label_length"] += 1
                rejected_records.append({"source": source_tag, "filename": fname, "label": norm_lbl, "reason": f"invalid_label_length({len(no_space_lbl)})"})
                continue

            img = cv2.imread(img_path)
            # Nắn phối cảnh thẳng trước khi phân loại 1 hàng / 2 hàng để biển 1 hàng nghiêng không bị nhận nhầm là 2 hàng
            if img is not None and img.size > 0 and not is_generated:
                img = rectify_plate_if_tilted(img)

            is_ok, reason, is_two_line = check_image_quality(img, args, is_generated=is_generated)
            if not is_ok:
                reason_key = reason.split("(")[0]
                reason_stats[reason_key] += 1
                rejected_records.append({"source": source_tag, "filename": fname, "label": norm_lbl, "reason": reason})
                continue

            # Chuẩn hóa ảnh đầu ra theo kiểu stitch (kiểm định đường cắt 2 hàng trước khi ghép)
            base_name, _ = os.path.splitext(fname)
            if is_two_line:
                split_y, is_valid_split, vr = find_two_line_split_y(img, max_valley_ratio=args.max_valley_ratio)
                if not is_generated and not is_valid_split:
                    reason_stats["bad_two_line_split"] += 1
                    rejected_records.append({
                        "source": source_tag,
                        "filename": fname,
                        "label": norm_lbl,
                        "reason": f"bad_two_line_split(vr={vr:.2f})"
                    })
                    continue
                out_img = stitch_two_line_to_one(img, split_y=split_y, target_h=48)
                layout = "2line_stitched"
            else:
                out_img = img
                layout = "1line"

            # Kiểm tra chéo OCR trên ảnh ĐẦU RA (sau khi stitch) để bắt cả lỗi sai nhãn lẫn lỗi cắt hỏng
            if ocr_engine is not None and not is_generated:
                if not verify_label_with_ocr(ocr_engine, out_img, no_space_lbl):
                    reason_stats["ocr_label_mismatch"] += 1
                    rejected_records.append({"source": source_tag, "filename": fname, "label": norm_lbl, "reason": "ocr_label_mismatch"})
                    continue

            out_name = f"{source_tag}_{base_name}.jpg"
            out_path = os.path.join(out_img_dir, out_name)
            cv2.imwrite(out_path, out_img)
            valid_records.append({
                "image": os.path.join("images", out_name).replace("\\", "/"),
                "label": no_space_lbl,
                "source": source_tag,
                "type": plate_type,
                "layout": layout
            })

    # Ghi nhận ảnh mồ côi nằm trên ổ đĩa nhưng thiếu nhãn trong CSV
    orphan_files = sorted(disk_files - seen_files)
    for orphan in orphan_files:
        reason_stats["orphan_image_no_label"] += 1
        rejected_records.append({"source": source_tag, "filename": orphan, "label": "", "reason": "orphan_image_no_label"})

    return valid_records, rejected_records, reason_stats


def main():
    args = parse_args()
    random.seed(args.seed)

    out_img_dir = os.path.join(args.out_dir, "images")
    os.makedirs(out_img_dir, exist_ok=True)
    # Dọn sạch ảnh cũ từ lần chạy trước để thư mục images/ khớp 100% với all_clean.csv
    for old_name in os.listdir(out_img_dir):
        old_path = os.path.join(out_img_dir, old_name)
        if os.path.isfile(old_path):
            os.remove(old_path)

    ocr_engine = None
    if args.ocr_verify:
        print("Đang khởi tạo PaddleOCR để kiểm tra chéo nhãn lỗi trên ảnh thật...")
        ocr_engine = init_optional_ocr()

    subsets = [
        ("cropped", os.path.join(args.data_dir, "labels", "crop_labels.csv"), os.path.join(args.data_dir, "cropped")),
        ("generated", os.path.join(args.data_dir, "labels", "gen_labels.csv"), os.path.join(args.data_dir, "generated")),
    ]

    all_valid = []
    all_rejected = []
    cropped_valid = []
    generated_valid = []

    print(f"Bắt đầu tiền xử lý dataset '{args.data_dir}' -> '{args.out_dir}' (stitch)...")
    for tag, csv_path, img_dir in subsets:
        valid, rejected, stats = process_subset(csv_path, img_dir, tag, out_img_dir, args, ocr_engine=ocr_engine)
        all_valid.extend(valid)
        all_rejected.extend(rejected)
        if tag == "cropped":
            cropped_valid = valid
        else:
            generated_valid = valid

        print(f"\n--- Thống kê [{tag}] ---")
        print(f"  Hợp lệ & đã lưu : {len(valid)}")
        print(f"  Đã loại bỏ      : {len(rejected)}")
        if stats:
            for k, v in stats.most_common():
                print(f"    - {k}: {v}")

    # Chia tập Train / Val chuẩn ML: Validation CHỈ lấy từ ảnh thật (cropped) để tránh ảo điểm
    random.shuffle(cropped_valid)
    val_count = int(len(cropped_valid) * args.val_ratio)
    val_records = cropped_valid[:val_count]
    train_records = cropped_valid[val_count:] + generated_valid
    random.shuffle(train_records)

    fieldnames = ["image", "label", "source", "type", "layout"]
    for out_csv, data in [
        (os.path.join(args.out_dir, "train.csv"), train_records),
        (os.path.join(args.out_dir, "val.csv"), val_records),
        (os.path.join(args.out_dir, "all_clean.csv"), all_valid),
    ]:
        with open(out_csv, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(data)

    # Lưu nhật ký toàn bộ ảnh/nhãn bị loại để dễ đối chiếu
    rejected_csv = os.path.join(args.out_dir, "rejected_log.csv")
    with open(rejected_csv, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["source", "filename", "label", "reason"])
        writer.writeheader()
        writer.writerows(all_rejected)

    # Xuất bảng ký tự (charset.txt) dùng trực tiếp cho mô hình CRNN + CTC
    vocab = sorted({ch for rec in all_valid for ch in rec["label"]})
    charset_path = os.path.join(args.out_dir, "charset.txt")
    with open(charset_path, mode="w", encoding="utf-8") as f:
        f.write("".join(vocab))

    print("\n================ TỔNG KẾT ================")
    print(f"Tổng mẫu sạch     : {len(all_valid)}")
    print(f"  - train.csv     : {len(train_records)} (gồm {len(cropped_valid) - val_count} thật + {len(generated_valid)} tổng hợp)")
    print(f"  - val.csv       : {len(val_records)} (100% ảnh thật cropped)")
    print(f"Tổng mẫu đã loại  : {len(all_rejected)} (chi tiết tại {rejected_csv})")
    print(f"Bảng ký tự ({len(vocab):2d})   : {''.join(vocab)} -> {charset_path}")


if __name__ == "__main__":
    main()
