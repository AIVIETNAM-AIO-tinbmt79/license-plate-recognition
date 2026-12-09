"""
Tiền xử lý ảnh biển số bằng kỹ thuật Xử lý ảnh số cổ điển (OpenCV) cho Tesseract OCR.
Hỗ trợ đầy đủ 4 màu biển số Việt Nam (trắng, vàng, xanh, đỏ) và cả biển 1 dòng / 2 dòng.
"""

from pathlib import Path
import cv2
import numpy as np

# ===================== THÔNG SỐ TIỀN XỬ LÝ CHUẨN (CHỈNH TẠI ĐÂY) =====================
MARGIN_RATIO = 0.03          # Đệm 3% mỗi cạnh khi cắt ROI từ YOLO
TWO_LINE_AR_THRESH = 2.2     # W/H < 2.2 -> biển vuông 2 dòng; >= 2.2 -> biển dài 1 dòng
TARGET_H_1LINE = 100         # Chiều cao chuẩn hóa cho biển 1 dòng (px)
TARGET_H_2LINE = 180         # Chiều cao chuẩn hóa cho biển 2 dòng (px)
MAX_H_CAP = 220              # Trần chiều cao tối đa (px)
CLAHE_CLIP = 2.0             # Cân bằng tương phản cục bộ CLAHE
BILATERAL_D = 9              # Lọc song phương giữ cạnh chữ
MAX_SKEW_DEG = 18.0          # Giới hạn góc xoay Deskew (tránh xoay nhầm theo nét chéo chữ)
ADAPTIVE_BLOCK = 25          # Kích thước cửa sổ phân ngưỡng thích nghi (số lẻ)
ADAPTIVE_C = 8               # Hằng số bù ngưỡng Adaptive Gaussian
STRETCH_2LINE_X = 1.35       # Giãn ngang nhẹ cho biển xe máy 2 dòng phông chữ hẹp
WHITE_BORDER_PX = 20         # Viền trắng đệm (Quiet Zone) bắt buộc cho Tesseract
# =====================================================================================


def crop_roi(image_bgr: np.ndarray, bbox: list[float], margin: float = MARGIN_RATIO) -> np.ndarray:
    """Cắt vùng biển số ROI từ khung hình gốc kèm biên đệm an toàn."""
    h, w = image_bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    px, py = (x2 - x1) * margin, (y2 - y1) * margin
    ix1, iy1 = max(0, int(round(x1 - px))), max(0, int(round(y1 - py)))
    ix2, iy2 = min(w, int(round(x2 + px))), min(h, int(round(y2 + py)))
    return image_bgr[iy1:iy2, ix1:ix2].copy() if ix2 > ix1 and iy2 > iy1 else image_bgr.copy()


def resize_bicubic(roi_bgr: np.ndarray, is_two_line: bool) -> np.ndarray:
    """Chuẩn hóa chiều cao ảnh biển số bằng nội suy Bicubic."""
    h, w = roi_bgr.shape[:2]
    target_h = TARGET_H_2LINE if is_two_line else TARGET_H_1LINE
    if h < target_h:
        return cv2.resize(roi_bgr, (max(1, int(round(w * target_h / h))), target_h), interpolation=cv2.INTER_CUBIC)
    if h > MAX_H_CAP:
        return cv2.resize(roi_bgr, (max(1, int(round(w * MAX_H_CAP / h))), MAX_H_CAP), interpolation=cv2.INTER_AREA)
    return roi_bgr.copy()


def extract_plate_gray_hsv(roi_bgr: np.ndarray) -> tuple[str, np.ndarray]:
    """
    Phân loại màu nền biển VN bằng không gian HSV trên 60% vùng lõi (bỏ qua cản xe đen)
    và tách kênh ảnh xám tối ưu sao cho kết quả luôn là CHỮ TỐI trên NỀN SÁNG:
      - Biển xanh (nền xanh, chữ trắng)  -> lấy kênh 0.75R + 0.25G rồi đảo cực
      - Biển đỏ (nền đỏ, chữ trắng)      -> lấy kênh 0.5B + 0.5G rồi đảo cực
      - Biển vàng (nền vàng, chữ đen)    -> lấy kênh 0.5R + 0.5G (không đảo cực)
      - Biển trắng (nền trắng, chữ đen)  -> dùng ảnh xám chuẩn
    """
    h, w = roi_bgr.shape[:2]
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    if h < 10 or w < 10:
        return "white", gray

    b, g, r = cv2.split(roi_bgr)
    inner = roi_bgr[int(0.18 * h) : int(0.82 * h), int(0.14 * w) : int(0.86 * w)]
    hsv = cv2.cvtColor(inner, cv2.COLOR_BGR2HSV)
    H, S, V = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    mb, mg, mr = float(np.median(inner[:, :, 0])), float(np.median(inner[:, :, 1])), float(np.median(inner[:, :, 2]))

    if float(np.mean((H >= 95) & (H <= 138) & (S >= 60) & (V >= 40))) >= 0.28 and mb > mr + 18:
        return "blue", cv2.bitwise_not(cv2.addWeighted(r, 0.75, g, 0.25, 0))
    if float(np.mean(((H <= 12) | (H >= 165)) & (S >= 70) & (V >= 40))) >= 0.28 and mr > mb + 25 and mr > mg + 20:
        return "red", cv2.bitwise_not(cv2.addWeighted(b, 0.5, g, 0.5, 0))
    if float(np.mean((H >= 14) & (H <= 42) & (S >= 45) & (V >= 40))) >= 0.28 and mr > mb + 15 and mg > mb + 12:
        return "yellow", cv2.addWeighted(r, 0.5, g, 0.5, 0)

    # Dự phòng trường hợp ảnh xám chụp biển nền tối chữ sáng
    inner_g = gray[int(0.20 * h) : int(0.80 * h), int(0.15 * w) : int(0.85 * w)]
    med = float(np.median(inner_g))
    if med < 85.0 and (np.percentile(inner_g, 95) - med) > (med - np.percentile(inner_g, 5)) + 35.0:
        return "dark", cv2.bitwise_not(gray)
    return "white", gray


def deskew_plate(gray: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    """Ước lượng góc nghiêng bằng Canny + Hough Transform và xoay thẳng bằng Affine."""
    edges = cv2.Canny(gray, 50, 150)
    h, w = edges.shape[:2]
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180.0, 30, minLineLength=max(15, int(0.25 * w)), maxLineGap=10)
    if lines is None or len(lines) == 0:
        return gray.copy(), 0.0, edges

    angles, weights = [], []
    for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
        length = float(np.hypot(x2 - x1, y2 - y1))
        angle = float(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
        if length >= 1.0 and abs(angle) <= MAX_SKEW_DEG:
            angles.append(angle)
            weights.append(length)
    if not angles:
        return gray.copy(), 0.0, edges

    order = np.argsort(angles)
    cum_w = np.cumsum(np.asarray(weights)[order])
    angle = float(np.asarray(angles)[order][min(int(np.searchsorted(cum_w, 0.5 * cum_w[-1])), len(angles) - 1)])
    if abs(angle) < 1.0:
        return gray.copy(), 0.0, edges

    rot = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    rotated = cv2.warpAffine(gray, rot, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return rotated, angle, edges


def clean_border_cca(binary: np.ndarray, is_two_line: bool) -> np.ndarray:
    """Lọc thành phần liên thông (CCA) 2 lượt: xóa khung viền biển số, đinh ốc và cắt sát vùng chữ."""
    h, w = binary.shape[:2]
    fg = cv2.bitwise_not(binary)
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)

    min_h = (0.12 if is_two_line else 0.20) * h
    max_h = (0.48 if is_two_line else 0.90) * h
    min_area = max(15, int(0.0015 * w * h))

    cands = []
    for lbl in range(1, n_lbl):
        x, y, cw, ch, area = [int(stats[lbl, k]) for k in range(5)]
        fill = area / float(max(1, cw * ch))
        cx = x + cw / 2.0
        if cw > 0.32 * w or area < min_area or ch < min_h or ch > max_h or (cw / max(1, ch)) > 1.75:
            continue
        touch_lr, touch_tb = (x <= 3 or x + cw >= w - 3), (y <= 3 or y + ch >= h - 3)
        if (touch_lr and touch_tb) or (touch_lr and (cw < 0.08 * w or fill < 0.30)) or (touch_tb and fill < 0.25):
            continue
        if (cx < 0.10 * w or cx > 0.90 * w) and (cw < 0.055 * w or cw / max(1, ch) < 0.18):
            continue
        if (y + ch) < 0.14 * h or y > 0.86 * h:
            continue
        cands.append((lbl, ch))

    if not cands:
        return binary

    ref_h = float(np.percentile([ch for _, ch in cands], 75))
    kept = np.zeros_like(fg)
    for lbl, ch in cands:
        if 0.55 * ref_h <= ch <= 1.48 * ref_h:
            kept[labels == lbl] = 255

    if float(np.mean(kept > 0)) < 0.015:
        return binary
    ys, xs = np.where(kept > 0)
    return cv2.bitwise_not(kept[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1])


def add_white_border(img: np.ndarray, px: int = WHITE_BORDER_PX) -> np.ndarray:
    """Thêm viền trắng Quiet Zone bao quanh ảnh giúp Tesseract không bỏ sót ký tự đầu/cuối."""
    val = (255, 255, 255) if img.ndim == 3 else 255
    return cv2.copyMakeBorder(img, px, px, px, px, cv2.BORDER_CONSTANT, value=val)


def preprocess_plate(roi_bgr: np.ndarray, stage: str = "F", collect_steps: bool = False) -> dict:
    """
    Chạy chuỗi tiền xử lý theo giai đoạn Ablation (A..F):
      A: Raw ROI | B: +Bicubic & CLAHE | C: +Bilateral | D: +Deskew | E/F: +Adaptive & CCA & Quiet Zone
    """
    stage = stage.upper()
    h0, w0 = roi_bgr.shape[:2]
    ar = w0 / float(max(1, h0))
    is_two_line = ar < TWO_LINE_AR_THRESH

    # Bước B: Nội suy Bicubic + Tách kênh HSV 4 màu VN + CLAHE
    up = resize_bicubic(roi_bgr, is_two_line)
    plate_color, gray = extract_plate_gray_hsv(up)
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=(8, 8)).apply(gray)

    # Bước C: Khử nhiễu bảo toàn cạnh (Bilateral)
    denoised = cv2.bilateralFilter(clahe, BILATERAL_D, 75.0, 75.0)

    # Bước D: Hiệu chỉnh góc nghiêng (Canny + Hough + Affine)
    roi_enh, skew_deg, edges = deskew_plate(denoised)

    # Bước E: Phân ngưỡng thích nghi -> Lọc viền CCA -> Giãn ngang biển 2 dòng -> Viền trắng đệm
    bin_raw = cv2.adaptiveThreshold(
        roi_enh, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, ADAPTIVE_BLOCK, ADAPTIVE_C
    )
    if float(np.mean(bin_raw > 127)) < 0.45:
        bin_raw = cv2.bitwise_not(bin_raw)

    bin_clean = clean_border_cca(bin_raw, is_two_line)
    if is_two_line and STRETCH_2LINE_X > 1.01:
        sx = STRETCH_2LINE_X if ar < 1.28 else min(1.15, STRETCH_2LINE_X)
        bh, bw = bin_clean.shape[:2]
        st = cv2.resize(bin_clean, (max(1, int(round(bw * sx))), bh), interpolation=cv2.INTER_CUBIC)
        _, bin_clean = cv2.threshold(st, 127, 255, cv2.THRESH_BINARY)

    roi_bin = add_white_border(bin_clean)

    stage_map = {
        "A": roi_bgr.copy(),
        "B": add_white_border(clahe),
        "C": add_white_border(denoised),
        "D": add_white_border(roi_enh),
    }
    ocr_input = stage_map.get(stage, roi_bin)

    steps = {}
    if collect_steps:
        steps = {
            "1. Raw ROI": roi_bgr,
            "2. Bicubic + CLAHE": clahe,
            "3. Bilateral": denoised,
            "4. Canny Edges": edges,
            "5. Deskew (ROI_enh)": roi_enh,
            "6. Adaptive Thresh": bin_raw,
            "7. Clean CCA": bin_clean,
            "8. Final ROI_bin": roi_bin,
        }

    return {
        "ocr_input": ocr_input,
        "is_two_line": is_two_line,
        "plate_color": plate_color,
        "skew_deg": skew_deg,
        "steps": steps,
    }


def save_steps_grid(steps: dict[str, np.ndarray], out_path: Path, title: str) -> None:
    """Ghép 8 bước tiền xử lý thành 1 ảnh lưới 2x4 gọn đẹp để kiểm tra hoặc chèn Báo cáo."""
    if not steps:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cw, ch, hh, th, pad = 250, 115, 30, 38, 10
    canvas = np.full((th + 2 * (ch + hh) + 3 * pad, 4 * cw + 5 * pad, 3), 245, dtype=np.uint8)
    cv2.putText(canvas, title[:90], (pad, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (25, 25, 25), 2, cv2.LINE_AA)

    for idx, (label, img) in enumerate(steps.items()):
        r, c = divmod(idx, 4)
        x0, y0 = pad + c * (cw + pad), th + pad + r * (ch + hh + pad)
        cv2.rectangle(canvas, (x0, y0), (x0 + cw, y0 + hh + ch), (255, 255, 255), -1)
        cv2.rectangle(canvas, (x0, y0), (x0 + cw, y0 + hh + ch), (185, 185, 185), 1)
        cv2.putText(canvas, label, (x0 + 8, y0 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (20, 45, 125), 1, cv2.LINE_AA)

        bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img
        ih, iw = bgr.shape[:2]
        sc = min((cw - 12) / max(1, iw), (ch - 12) / max(1, ih))
        nw, nh = max(1, int(round(iw * sc))), max(1, int(round(ih * sc)))
        rs = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA if sc < 1 else cv2.INTER_CUBIC)
        ox, oy = x0 + (cw - nw) // 2, y0 + hh + (ch - nh) // 2
        canvas[oy : oy + nh, ox : ox + nw] = rs

    cv2.imwrite(str(out_path), canvas)
