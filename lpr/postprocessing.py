"""
Mô-đun hậu xử lý chuỗi ký tự biển số xe (Format-Aware Post-Processing).

Chức năng:
    1. Làm sạch chuỗi đầu ra từ OCR (chỉ giữ ký tự A-Z, 0-9 viết hoa).
    2. Hiệu chỉnh lỗi nhầm lẫn hình thái theo vị trí quy ước của biển số:
       - Vị trí bắt buộc là chữ số: O/D/Q -> 0, I/L -> 1, Z -> 2, A -> 4, S -> 5, G -> 6, B -> 8
       - Vị trí bắt buộc là chữ cái: 0 -> O, 1 -> I, 2 -> Z, 4 -> A, 5 -> S, 6 -> G, 8 -> B
"""

from __future__ import annotations

import re

TO_DIGIT_MAP: dict[str, str] = {
    "O": "0",
    "D": "0",
    "Q": "0",
    "I": "1",
    "L": "1",
    "Z": "2",
    "A": "4",
    "S": "5",
    "G": "6",
    "B": "8",
}

TO_ALPHA_MAP: dict[str, str] = {
    "0": "O",
    "1": "I",
    "2": "Z",
    "4": "A",
    "5": "S",
    "6": "G",
    "8": "B",
}

# Các mẫu biển số Việt Nam phổ biến (sau khi bỏ dấu '-', '.'):
# - Ô tô / dân sự 8 ký tự: 2 số tỉnh + 1 chữ seri + 5 số (VD: 29A12345, 30G99999)
# - Ô tô cũ 7 ký tự:       2 số tỉnh + 1 chữ seri + 4 số (VD: 29X1234)
# - Xe máy 9 ký tự:        2 số tỉnh + 1 chữ + 1 số/chữ + 5 số (VD: 59X112345, 29MD12345)
# - Xe máy cũ 8 ký tự:     2 số tỉnh + 1 chữ + 1 số/chữ + 4 số (VD: 59X11234)
_VN_PLATE_TEMPLATES: dict[int, list[str]] = {
    7: ["DDADDDD"],
    8: ["DDADDDDD", "DDAADDDD"],
    9: ["DDADDDDDD", "DDAADDDDD"],
}


def clean_plate_text(text: str) -> str:
    """Chuẩn hóa in hoa và loại bỏ ký tự ngoài tập chữ/số dùng trên biển số."""
    return re.sub(r"[^0-9A-ZĐ]", "", text.upper())


def _apply_template(chars: list[str], template: str) -> tuple[str, int]:
    """Áp mẫu vị trí ('D'=chữ số, 'A'=chữ cái) và đếm số ký tự phải sửa."""
    out: list[str] = []
    changes = 0
    for ch, expected in zip(chars, template):
        if expected == "D":
            if ch.isdigit():
                out.append(ch)
            elif ch in TO_DIGIT_MAP:
                out.append(TO_DIGIT_MAP[ch])
                changes += 1
            else:
                return "", 999
        else:  # expected == "A"
            if ch.isalpha():
                out.append(ch)
            elif ch in TO_ALPHA_MAP:
                out.append(TO_ALPHA_MAP[ch])
                changes += 1
            else:
                return "", 999
    return "".join(out), changes


def _looks_like_vietnam_plate(cleaned: str) -> bool:
    """
    Kiểm tra nhanh chuỗi có cấu trúc gần biển số Việt Nam (2 mã vùng số + 1 seri chữ ở đầu).
    Giúp tránh áp nhầm luật VN lên các biển số quốc tế (ví dụ biển EU/US bắt đầu bằng 3 chữ).
    """
    if len(cleaned) not in _VN_PLATE_TEMPLATES:
        return False

    c0 = cleaned[0].isdigit() or cleaned[0] in TO_DIGIT_MAP
    c1 = cleaned[1].isdigit() or cleaned[1] in TO_DIGIT_MAP
    c2 = cleaned[2].isalpha() or cleaned[2] in TO_ALPHA_MAP
    if not (c0 and c1 and c2):
        return False

    # Yêu cầu tối thiểu đa số phần đuôi là chữ số để phân biệt với biển toàn chữ
    tail = cleaned[4:]
    digit_like = sum(1 for ch in tail if ch.isdigit() or ch in TO_DIGIT_MAP)
    return digit_like >= max(3, len(tail) - 1)


def format_aware_postprocess(
    raw_text: str,
    enable_vn_correction: bool = True,
) -> str:
    """
    Làm sạch và hiệu chỉnh ký tự nhầm lẫn theo định dạng biển số.

    Nếu enable_vn_correction=True và chuỗi phù hợp cấu trúc biển số Việt Nam,
    sẽ hiệu chỉnh theo mẫu vị trí (số/chữ) có số phép sửa ít nhất.
    """
    cleaned = clean_plate_text(raw_text)
    if not enable_vn_correction or not _looks_like_vietnam_plate(cleaned):
        return cleaned

    chars = list(cleaned)
    templates = _VN_PLATE_TEMPLATES.get(len(chars), [])

    best_str = cleaned
    best_changes = 999
    for tpl in templates:
        candidate, changes = _apply_template(chars, tpl)
        if candidate and changes < best_changes:
            best_changes = changes
            best_str = candidate

    return best_str
