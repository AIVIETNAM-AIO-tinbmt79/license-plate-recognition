"""
Mô-đun tiền xử lý ảnh vùng biển số (Classical Image Processing Module).

Cài đặt chuỗi biến đổi xử lý ảnh số cổ điển theo đề cương hệ thống:
    1. Cắt ROI kèm biên đệm an toàn (tránh mất ký tự sát mép)
    2. Nội suy Bicubic cho vùng biển số kích thước nhỏ
    3. Cân bằng sáng cục bộ CLAHE (tăng cường tương phản chữ - nền)
    4. Lọc song phương Bilateral Filter (khử nhiễu nhưng bảo toàn cạnh nét chữ)
    5. Hiệu chỉnh góc nghiêng Deskewing (biên Canny + biến đổi Hough + xoay Affine)
    6. Đệm viền an toàn cho mạng CRAFT của EasyOCR (tránh sót chữ đầu/cuối)
    7. Nhị phân hóa thích nghi + Hình thái học tạo ROI_bin (phục vụ đối chứng / Tesseract / CCA)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import cv2
import numpy as np


@dataclass
class PreprocessConfig:
    """Cấu hình bật/tắt từng bước tiền xử lý phục vụ chạy thực nghiệm và Ablation Study."""

    margin_ratio: float = 0.04
    use_bicubic: bool = True
    min_height_single: int = 64
    min_height_two_line: int = 96
    two_line_aspect_threshold: float = 2.2

    use_clahe: bool = True
    clahe_clip_limit: float = 2.0
    clahe_tile_grid: tuple[int, int] = (8, 8)

    use_bilateral: bool = True
    bilateral_d: int = 9
    bilateral_sigma_color: float = 75.0
    bilateral_sigma_space: float = 75.0

    use_deskew: bool = True
    canny_low: int = 50
    canny_high: int = 150
    max_skew_angle: float = 35.0
    min_skew_angle: float = 1.0

    use_border_pad: bool = True
    border_pad_px: int = 14

    use_binarize: bool = True
    adaptive_block_size: int = 19
    adaptive_c: int = 5
    morph_kernel_size: int = 3


@dataclass
class PreprocessResult:
    """Lưu đầy đủ ảnh đầu ra và các ảnh trung gian phục vụ trực quan hóa & OCR."""

    roi_raw: np.ndarray
    roi_enh: np.ndarray
    roi_ocr_input: np.ndarray
    roi_bin: np.ndarray | None
    skew_angle: float
    is_two_line_candidate: bool
    step_images: dict[str, np.ndarray] = field(default_factory=dict)


def crop_with_margin(
    image: np.ndarray,
    bbox_xyxy: Sequence[float | int],
    margin_ratio: float = 0.04,
) -> np.ndarray:
    """Cắt vùng biển số từ ảnh gốc kèm biên đệm tỷ lệ margin_ratio để tránh cụt nét chữ."""
    img_h, img_w = image.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
    box_w = max(1.0, x2 - x1)
    box_h = max(1.0, y2 - y1)

    pad_x = box_w * margin_ratio
    pad_y = box_h * margin_ratio

    cx1 = max(0, int(np.floor(x1 - pad_x)))
    cy1 = max(0, int(np.floor(y1 - pad_y)))
    cx2 = min(img_w, int(np.ceil(x2 + pad_x)))
    cy2 = min(img_h, int(np.ceil(y2 + pad_y)))

    if cx2 <= cx1 or cy2 <= cy1:
        return image[0:0, 0:0].copy()
    return image[cy1:cy2, cx1:cx2].copy()


def upscale_bicubic(
    roi: np.ndarray,
    min_height_single: int = 64,
    min_height_two_line: int = 96,
    two_line_aspect_threshold: float = 2.2,
) -> tuple[np.ndarray, bool]:
    """Phóng đại vùng biển số nhỏ bằng nội suy Bicubic và dự đoán dạng 1 hay 2 dòng."""
    h, w = roi.shape[:2]
    if h <= 0 or w <= 0:
        return roi, False

    aspect = w / float(h)
    is_two_line = aspect < two_line_aspect_threshold
    target_min_h = min_height_two_line if is_two_line else min_height_single

    if h < target_min_h:
        scale = target_min_h / float(h)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        roi = cv2.resize(roi, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
    return roi, is_two_line


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Chuyển ảnh BGR/BGRA sang ảnh mức xám 1 kênh."""
    if image.ndim == 2:
        return image
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def apply_clahe_gray(
    gray: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Cân bằng lược đồ xám cục bộ CLAHE giúp làm rõ chữ ở vùng tối hoặc ngược sáng."""
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    return clahe.apply(gray)


def estimate_skew_angle(
    gray: np.ndarray,
    canny_low: int = 50,
    canny_high: int = 150,
    max_abs_angle: float = 35.0,
    min_abs_angle: float = 1.0,
) -> tuple[float, np.ndarray]:
    """Ước lượng góc nghiêng biển số (độ) qua biên Canny và biến đổi Hough đường thẳng."""
    edges = cv2.Canny(gray, canny_low, canny_high)
    h, w = gray.shape[:2]
    min_line_len = max(16, int(w * 0.28))
    max_line_gap = max(6, int(w * 0.06))

    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180.0,
        threshold=max(20, int(w * 0.18)),
        minLineLength=min_line_len,
        maxLineGap=max_line_gap,
    )
    if lines is None or len(lines) == 0:
        return 0.0, edges

    angles: list[float] = []
    weights: list[float] = []
    for line in np.asarray(lines).reshape(-1, 4):
        x1, y1, x2, y2 = line
        dx = float(x2 - x1)
        dy = float(y2 - y1)
        length = float(np.hypot(dx, dy))
        if length < min_line_len or abs(dx) < 1e-6:
            continue
        angle = float(np.degrees(np.arctan2(dy, dx)))
        # Chuẩn hóa góc về [-90, 90] rồi lọc các đoạn gần phương ngang
        if angle > 90.0:
            angle -= 180.0
        elif angle < -90.0:
            angle += 180.0
        if abs(angle) <= max_abs_angle:
            angles.append(angle)
            weights.append(length)

    if not angles:
        return 0.0, edges

    # Lấy trung vị có lọc trọng số đơn giản (ưu tiên cạnh dài của khung biển số)
    order = np.argsort(angles)
    sorted_angles = np.array(angles)[order]
    sorted_weights = np.array(weights)[order]
    cum_w = np.cumsum(sorted_weights)
    median_idx = int(np.searchsorted(cum_w, 0.5 * cum_w[-1]))
    median_angle = float(sorted_angles[min(median_idx, len(sorted_angles) - 1)])

    if abs(median_angle) < min_abs_angle:
        return 0.0, edges
    return median_angle, edges


def deskew_affine(image: np.ndarray, angle_deg: float) -> np.ndarray:
    """Xoay chuẩn hóa ảnh quanh tâm bằng biến đổi Affine, giữ biên tự nhiên."""
    if abs(angle_deg) < 1e-3:
        return image.copy()
    h, w = image.shape[:2]
    center = (w / 2.0, h / 2.0)
    rot_mat = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    cos_a = abs(rot_mat[0, 0])
    sin_a = abs(rot_mat[0, 1])
    out_w = int(np.ceil(h * sin_a + w * cos_a))
    out_h = int(np.ceil(h * cos_a + w * sin_a))
    rot_mat[0, 2] += out_w / 2.0 - center[0]
    rot_mat[1, 2] += out_h / 2.0 - center[1]
    return cv2.warpAffine(
        image,
        rot_mat,
        (out_w, out_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def rectify_perspective(
    image: np.ndarray,
    corners: Sequence[Sequence[float]],
) -> np.ndarray:
    """Rectify an ROI using its four corners; input points may be in any order."""
    points = np.asarray(corners, dtype=np.float32)
    if points.shape != (4, 2) or not np.isfinite(points).all():
        raise ValueError("corners must contain four finite (x, y) points.")

    ordered = np.empty((4, 2), dtype=np.float32)
    sums = points.sum(axis=1)
    deltas = points[:, 1] - points[:, 0]
    ordered[0] = points[np.argmin(sums)]
    ordered[1] = points[np.argmin(deltas)]
    ordered[2] = points[np.argmax(sums)]
    ordered[3] = points[np.argmax(deltas)]
    if len(np.unique(ordered, axis=0)) != 4 or not cv2.isContourConvex(
        ordered.astype(np.int32).reshape(-1, 1, 2)
    ):
        raise ValueError("corners must describe a convex quadrilateral.")

    top_left, top_right, bottom_right, bottom_left = ordered
    width = max(
        int(round(np.linalg.norm(bottom_right - bottom_left))),
        int(round(np.linalg.norm(top_right - top_left))),
    )
    height = max(
        int(round(np.linalg.norm(top_right - bottom_right))),
        int(round(np.linalg.norm(top_left - bottom_left))),
    )
    if width < 2 or height < 2:
        raise ValueError("corners must form a quadrilateral at least 2 pixels wide and high.")

    destination = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(ordered, destination)
    return cv2.warpPerspective(
        image,
        matrix,
        (width, height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def split_and_join_two_line(
    image: np.ndarray,
    *,
    two_line: bool | None = None,
    aspect_threshold: float = 2.2,
    gap_px: int = 5,
) -> tuple[np.ndarray, bool]:
    """Join a two-row plate into one row, preserving top-to-bottom reading order."""
    if image.size == 0:
        raise ValueError("Cannot split an empty plate image.")
    gray = to_grayscale(image)
    height, width = gray.shape
    if two_line is None:
        two_line = width / float(max(1, height)) < aspect_threshold
    if not two_line or height < 4:
        return gray.copy(), False

    binary = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU
    )[1]
    projection = binary.mean(axis=1).astype(np.float32)
    projection = np.convolve(projection, np.ones(5, dtype=np.float32) / 5.0, mode="same")
    first = max(1, int(round(height * 0.35)))
    last = min(height - 1, int(round(height * 0.65)))
    split_y = (
        first + int(np.argmin(projection[first:last]))
        if first < last
        else height // 2
    )
    if split_y <= 0 or split_y >= height:
        split_y = height // 2

    top = gray[:split_y]
    bottom = gray[split_y:]
    part_height = max(top.shape[0], bottom.shape[0])

    def resize_height(part: np.ndarray) -> np.ndarray:
        part_width = max(1, int(round(part.shape[1] * part_height / part.shape[0])))
        interpolation = cv2.INTER_CUBIC if part_height > part.shape[0] else cv2.INTER_AREA
        return cv2.resize(part, (part_width, part_height), interpolation=interpolation)

    gap = np.full((part_height, max(0, gap_px)), 255, dtype=np.uint8)
    return np.hstack((resize_height(top), gap, resize_height(bottom))), True


def binarize_and_morph(
    gray: np.ndarray,
    block_size: int = 19,
    c_val: int = 5,
    kernel_size: int = 3,
) -> np.ndarray:
    """Nhị phân hóa thích nghi Gaussian và làm sạch bằng phép toán hình thái học."""
    valid_block = block_size if block_size % 2 == 1 else block_size + 1
    valid_block = max(3, valid_block)

    bin_raw = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        valid_block,
        c_val,
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
    opened = cv2.morphologyEx(bin_raw, cv2.MORPH_OPEN, kernel)
    return cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel)


def add_ocr_border(image: np.ndarray, pad_px: int = 14) -> np.ndarray:
    """
    Đệm viền an toàn quanh ảnh biển số trước khi đưa vào EasyOCR.

    Mạng CRAFT thường bỏ sót ký tự nằm sát mép ảnh cắt; đệm viền bằng
    giá trị trung vị vùng biên giúp bảo toàn ký tự đầu và cuối biển số.
    """
    if pad_px <= 0:
        return image
    border_val = int(np.median(image))
    return cv2.copyMakeBorder(
        image,
        pad_px,
        pad_px,
        pad_px,
        pad_px,
        borderType=cv2.BORDER_CONSTANT,
        value=border_val,
    )


def preprocess_plate(
    roi: np.ndarray,
    config: PreprocessConfig | None = None,
    corners: Sequence[Sequence[float]] | None = None,
) -> PreprocessResult:
    """Thực thi toàn bộ chuỗi tiền xử lý ảnh biển số và lưu lại các bước trung gian."""
    if roi.size == 0:
        raise ValueError("ROI rỗng, không thể tiền xử lý.")

    cfg = config or PreprocessConfig()
    step_images: dict[str, np.ndarray] = {"01_raw": roi.copy()}

    work = roi.copy()
    if corners is not None:
        work = rectify_perspective(work, corners)
        step_images["02_perspective"] = work.copy()
    is_two_line = (work.shape[1] / float(max(1, work.shape[0]))) < cfg.two_line_aspect_threshold
    if cfg.use_bicubic:
        work, is_two_line = upscale_bicubic(
            work,
            min_height_single=cfg.min_height_single,
            min_height_two_line=cfg.min_height_two_line,
            two_line_aspect_threshold=cfg.two_line_aspect_threshold,
        )
        step_images["03_bicubic"] = work.copy()

    gray = to_grayscale(work)
    step_images["04_gray"] = gray.copy()

    if cfg.use_clahe:
        gray = apply_clahe_gray(
            gray,
            clip_limit=cfg.clahe_clip_limit,
            tile_grid=cfg.clahe_tile_grid,
        )
        step_images["05_clahe"] = gray.copy()

    if cfg.use_bilateral:
        gray = cv2.bilateralFilter(
            gray,
            d=cfg.bilateral_d,
            sigmaColor=cfg.bilateral_sigma_color,
            sigmaSpace=cfg.bilateral_sigma_space,
        )
        step_images["06_bilateral"] = gray.copy()

    skew_angle = 0.0
    if cfg.use_deskew:
        skew_angle, edges = estimate_skew_angle(
            gray,
            canny_low=cfg.canny_low,
            canny_high=cfg.canny_high,
            max_abs_angle=cfg.max_skew_angle,
            min_abs_angle=cfg.min_skew_angle,
        )
        step_images["07_canny_edges"] = edges
        roi_enh = deskew_affine(gray, skew_angle)
    else:
        roi_enh = gray.copy()

    step_images["08_roi_enh"] = roi_enh.copy()

    roi_ocr_input = (
        add_ocr_border(roi_enh, pad_px=cfg.border_pad_px)
        if cfg.use_border_pad
        else roi_enh.copy()
    )
    step_images["09_roi_ocr_input"] = roi_ocr_input.copy()

    roi_bin: np.ndarray | None = None
    if cfg.use_binarize:
        roi_bin = binarize_and_morph(
            roi_enh,
            block_size=cfg.adaptive_block_size,
            c_val=cfg.adaptive_c,
            kernel_size=cfg.morph_kernel_size,
        )
        step_images["10_roi_bin"] = roi_bin.copy()

    return PreprocessResult(
        roi_raw=roi,
        roi_enh=roi_enh,
        roi_ocr_input=roi_ocr_input,
        roi_bin=roi_bin,
        skew_angle=skew_angle,
        is_two_line_candidate=is_two_line,
        step_images=step_images,
    )
