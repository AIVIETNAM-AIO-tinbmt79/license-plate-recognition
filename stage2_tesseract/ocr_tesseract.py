"""
Mô-đun Tesseract OCR chuẩn cho nhận dạng biển số xe Việt Nam.
Tự động tách 2 dòng bằng hình chiếu ngang + chạy --psm 7 từng dòng + hậu xử lý định dạng biển VN.
"""

import re
import shutil
from pathlib import Path
import cv2
import numpy as np
import pytesseract
from pytesseract import Output

# ===================== CẤU HÌNH TESSERACT CHUẨN (CHỈNH TẠI ĐÂY) =====================
TESSERACT_CANDIDATES = [
    shutil.which("tesseract"),
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
]
TESS_OEM = 3         # 3: BiLSTM + CTC mặc định trên Tesseract v5
TESS_DPI = 300       # Khai báo mật độ điểm ảnh chuẩn cho ảnh OpenCV
TESS_LANG = "eng"    # Tập ký tự 0-9, A-Z không dấu
# =====================================================================================

LETTER_TO_DIGIT = {"O": "0", "D": "0", "Q": "0", "I": "1", "L": "1", "Z": "2", "S": "5", "G": "6", "B": "8"}
DIGIT_TO_LETTER = {"0": "O", "1": "I", "2": "Z", "4": "A", "5": "S", "6": "G", "8": "B"}
SYMBOL_MAP = {"£": "E", "€": "E", "$": "S", "§": "9", "@": "0"}


def init_tesseract() -> str:
    """Tự động định vị tesseract.exe trên Windows và trả về đường dẫn thực thi."""
    for cand in TESSERACT_CANDIDATES:
        if cand and Path(cand).is_file():
            pytesseract.pytesseract.tesseract_cmd = str(cand)
            return str(cand)
    raise FileNotFoundError("Không tìm thấy tesseract.exe. Hãy cài đặt UB-Mannheim Tesseract-OCR.")


def normalize_alnum(raw_text: str) -> str:
    """Đổi ký hiệu đồng dạng (£->E, $->S, Pl->P1), viết hoa và chỉ giữ [0-9A-Z]."""
    s = raw_text
    for sym, rep in SYMBOL_MAP.items():
        s = s.replace(sym, rep)
    s = re.sub(r"(?<=[A-Z0-9])[li|!](?=\s|[0-9]|$)", "1", s)
    return re.sub(r"[^0-9A-Z]", "", s.upper())


def is_valid_vn_plate(text: str) -> bool:
    """Kiểm tra chuỗi có khớp cấu trúc biển số Việt Nam phổ biến (7–9 ký tự, mã tỉnh 11–99)."""
    return (
        len(text) in (7, 8, 9)
        and text[:2].isdigit()
        and 11 <= int(text[:2]) <= 99
        and text[2].isalpha()
        and sum(c.isdigit() for c in text) >= 5
    )


def _format_vn_chars(chars: list[str]) -> str | None:
    """Chuẩn hóa mảng 7–9 ký tự theo vị trí số/chữ của biển số ô tô & xe máy Việt Nam."""
    n = len(chars)
    if n not in (7, 8, 9):
        return None
    p0, p1 = LETTER_TO_DIGIT.get(chars[0], chars[0]), LETTER_TO_DIGIT.get(chars[1], chars[1])
    if not (p0.isdigit() and p1.isdigit() and 11 <= int(p0 + p1) <= 99):
        return None
    fix_forb = lambda s: s.replace("I", "1").replace("O", "0").replace("Q", "0")

    # Mẫu ô tô (7–8 ký tự): NN + L + NNNN(N)
    if n in (7, 8) and (chars[2].isalpha() or chars[2] in DIGIT_TO_LETTER):
        if all(c.isdigit() or c in LETTER_TO_DIGIT for c in chars[3:]):
            c2 = DIGIT_TO_LETTER.get(chars[2], chars[2])
            if c2 not in ("I", "O", "Q"):
                return fix_forb("".join([p0, p1, c2] + [LETTER_TO_DIGIT.get(c, c) for c in chars[3:]]))

    # Mẫu xe máy / biển đặc biệt (8–9 ký tự): NN + L + (N|L) + NNNN(N)
    if n in (8, 9) and (chars[2].isalpha() or chars[2] in DIGIT_TO_LETTER):
        if all(c.isdigit() or c in LETTER_TO_DIGIT for c in chars[4:]):
            c2 = DIGIT_TO_LETTER.get(chars[2], chars[2])
            c3 = fix_forb(chars[3])
            if c2 not in ("I", "O", "Q") and (c3.isdigit() or c3.isalpha()):
                return fix_forb("".join([p0, p1, c2, c3] + [LETTER_TO_DIGIT.get(c, c) for c in chars[4:]]))
    return None


def postprocess_vn_plate(raw_text: str, apply_vn_regex: bool = True) -> str:
    """Hậu xử lý chuỗi biển số VN: sửa nhầm theo vị trí và cắt ký tự ma nếu dài thành 10 ký tự."""
    norm = normalize_alnum(raw_text)
    if not apply_vn_regex or not norm:
        return norm

    direct = _format_vn_chars(list(norm))
    if direct:
        return direct

    # Biển số VN tối đa 9 ký tự -> khôi phục nếu dư 1 ký tự (do nhân đôi CTC 'O0' hoặc nhiễu rìa)
    if len(norm) == 10:
        for i in range(9):
            a, b = norm[i], norm[i + 1]
            if a != b and (a.isalpha() != b.isalpha()) and LETTER_TO_DIGIT.get(a, a) == LETTER_TO_DIGIT.get(b, b):
                fixed = _format_vn_chars(list(norm[:i] + norm[i + 1 :]))
                if fixed:
                    return fixed
        drop_head = _format_vn_chars(list(norm[1:]))
        drop_tail = _format_vn_chars(list(norm[:-1]))
        if drop_tail and not drop_head:
            return drop_tail
        if drop_head:
            return drop_head

    return norm


def split_two_line_plate(img: np.ndarray, pad: int = 20) -> tuple[np.ndarray, np.ndarray] | None:
    """Tách ảnh nhị phân 2 dòng thành (dòng trên, dòng dưới) tại hàng ít mực đen nhất ở giữa."""
    if img.ndim != 2 or float(np.mean((img <= 15) | (img >= 240))) < 0.92:
        return None
    ys, xs = np.where(img < 128)
    if len(xs) == 0:
        return None
    tight = img[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    h, w = tight.shape[:2]
    if h < 30 or w < 20:
        return None

    proj = (tight < 128).astype(np.float32).sum(axis=1)
    y1, y2 = int(0.34 * h), int(0.66 * h)
    sub = proj[y1:y2]
    if proj.max() <= 0 or sub.min() > 0.30 * proj.max():
        return None
    idxs = np.where(sub <= sub.min() + 1e-3)[0] + y1
    mid = int(idxs[np.argmin(np.abs(idxs - h // 2))])

    def _clean_row(part: np.ndarray) -> np.ndarray | None:
        fg = cv2.bitwise_not(part)
        n, lbls, st, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
        if n > 2:
            valid = [i for i in range(1, n) if int(st[i, cv2.CC_STAT_AREA]) >= 10]
            if valid:
                ref_h = float(np.percentile([st[i, cv2.CC_STAT_HEIGHT] for i in valid], 75))
                med_a = float(np.median([st[i, cv2.CC_STAT_AREA] for i in valid]))
                clean_fg = np.zeros_like(fg)
                for i in range(1, n):
                    if not (st[i, cv2.CC_STAT_HEIGHT] < 0.38 * ref_h and st[i, cv2.CC_STAT_AREA] < 0.25 * med_a):
                        clean_fg[lbls == i] = 255
                if np.any(clean_fg > 0):
                    part = cv2.bitwise_not(clean_fg)
        py, px = np.where(part < 128)
        if len(px) == 0:
            return None
        crop = part[py.min() : py.max() + 1, px.min() : px.max() + 1]
        if crop.shape[0] < 12 or crop.shape[1] < 8:
            return None
        return cv2.copyMakeBorder(crop, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)

    top, bot = _clean_row(tight[:mid, :]), _clean_row(tight[mid:, :])
    return (top, bot) if (top is not None and bot is not None) else None


def _call_tesseract(img: np.ndarray, psm: int) -> tuple[str, float]:
    """Gọi Tesseract một lần và trả về (raw_text, avg_confidence)."""
    cfg = f"--oem {TESS_OEM} --psm {psm} --dpi {TESS_DPI} -c load_system_dawg=0 -c load_freq_dawg=0"
    rgb = img[:, :, ::-1] if img.ndim == 3 else img
    data = pytesseract.image_to_data(rgb, lang=TESS_LANG, config=cfg, output_type=Output.DICT)
    tokens, confs = [], []
    for txt, cf in zip(data.get("text", []), data.get("conf", [])):
        t = str(txt).strip()
        if t:
            tokens.append(t)
            try:
                if float(cf) >= 0:
                    confs.append(float(cf) / 100.0)
            except (ValueError, TypeError):
                pass
    return " ".join(tokens).strip(), (float(np.mean(confs)) if confs else 0.0)


def recognize_plate(plate_img: np.ndarray, is_two_line: bool = False, apply_vn_regex: bool = True) -> dict:
    """Nhận dạng chuỗi biển số bằng Tesseract (tự tách 2 dòng chạy --psm 7 nếu là ảnh nhị phân 2 dòng)."""
    if is_two_line:
        parts = split_two_line_plate(plate_img)
        if parts is not None:
            raw_top, conf_top = _call_tesseract(parts[0], psm=7)
            raw_bot, conf_bot = _call_tesseract(parts[1], psm=7)
            # Sửa trường hợp biển vuông ô tô (3 ký tự trên) bị dấu chấm làm hàng dưới thành 6 số
            if apply_vn_regex and len(normalize_alnum(raw_top)) == 3 and len(normalize_alnum(raw_bot)) == 6:
                toks = [normalize_alnum(t) for t in raw_bot.split() if normalize_alnum(t)]
                if len(toks) == 2 and len(toks[0]) == 3 and len(toks[1]) == 3:
                    raw_bot = toks[0] + toks[1][1:]
                elif len(toks) == 2 and len(toks[0]) == 4 and len(toks[1]) == 2:
                    raw_bot = toks[0][1:] + toks[1]
            raw = f"{raw_top} {raw_bot}".strip()
            confs = [c for c in (conf_top, conf_bot) if c > 0]
            return {
                "text": postprocess_vn_plate(raw, apply_vn_regex),
                "raw": raw,
                "conf": float(np.mean(confs)) if confs else 0.0,
                "psm": 7,
            }

    psm = 6 if is_two_line else 7
    raw, conf = _call_tesseract(plate_img, psm=psm)
    return {"text": postprocess_vn_plate(raw, apply_vn_regex), "raw": raw, "conf": conf, "psm": psm}
