"""
Mô-đun nhận dạng chuỗi ký tự biển số bằng EasyOCR (Giai đoạn 2B).

Kiến trúc mặc định của EasyOCR gồm 2 mạng nối tiếp:
    - CRAFT (Character Region Awareness for Text Detection): phát hiện vùng chữ
    - CRNN (CNN + BiLSTM + CTC): giải mã chuỗi ký tự không cần tách từng chữ rời

Tính năng tối ưu cho dự án:
    1. Khởi tạo Reader 1 lần duy nhất (hỗ trợ tự nhận GPU CUDA hoặc fallback CPU).
    2. Chỉ nạp ngôn ngữ 'en' + allowlist='0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ'.
    3. Tinh chỉnh tham số cho ảnh biển số nhỏ/nghiêng (min_size=8, low_text=0.3, paragraph=False).
    4. Sắp xếp hộp chữ thông minh cho cả biển 1 dòng và biển 2 dòng (phân cụm theo trục y, sắp xếp theo trục x).
    5. Hỗ trợ thêm chế độ nhanh 'recognize' (chạy thẳng CRNN, bỏ qua CRAFT) cho video 1 dòng.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import torch

from lpr.postprocessing import clean_plate_text, format_aware_postprocess

OCRMode = Literal["readtext", "recognize"]


@dataclass
class OCRBox:
    """Thông tin một vùng chữ do EasyOCR phát hiện và nhận dạng."""

    polygon: list[list[float]]
    text: str
    cleaned_text: str
    confidence: float


@dataclass
class OCRResult:
    """Kết quả chuẩn hóa đầu ra cho bộ nhận dạng EasyOCR."""

    raw_text: str
    clean_text: str
    confidence: float
    inference_ms: float
    boxes: list[OCRBox] = field(default_factory=list)
    line_count: int = 0
    mode: str = "readtext"


def _box_geometry(polygon: list[list[float]]) -> tuple[float, float, float, float]:
    """Trả về (cx, cy, width, height) từ đa giác 4 đỉnh của EasyOCR."""
    pts = np.asarray(polygon, dtype=np.float32)
    x_min, y_min = float(pts[:, 0].min()), float(pts[:, 1].min())
    x_max, y_max = float(pts[:, 0].max()), float(pts[:, 1].max())
    cx = 0.5 * (x_min + x_max)
    cy = 0.5 * (y_min + y_max)
    return cx, cy, max(1.0, x_max - x_min), max(1.0, y_max - y_min)


def sort_ocr_boxes_reading_order(boxes: list[OCRBox]) -> tuple[list[OCRBox], int]:
    """
    Sắp xếp các hộp chữ theo thứ tự đọc tự nhiên (từ trên xuống dưới, trái sang phải).
    Hỗ trợ chính xác cả biển số 1 dòng và biển số vuông 2 dòng (xe máy / ô tô VN).
    """
    if not boxes:
        return [], 0
    if len(boxes) == 1:
        return boxes, 1

    geoms = [_box_geometry(b.polygon) for b in boxes]
    heights = [g[3] for g in geoms]
    median_h = float(np.median(heights))
    row_threshold = max(8.0, 0.45 * median_h)

    # Sắp xếp sơ bộ theo cy từ trên xuống dưới rồi gom thành từng dòng
    indexed = sorted(zip(boxes, geoms), key=lambda item: item[1][1])
    rows: list[list[tuple[OCRBox, tuple[float, float, float, float]]]] = []

    for item in indexed:
        _, (_, cy, _, _) = item
        placed = False
        for row in rows:
            row_cy = float(np.mean([g[1] for _, g in row]))
            if abs(cy - row_cy) <= row_threshold:
                row.append(item)
                placed = True
                break
        if not placed:
            rows.append([item])

    # Sắp xếp các dòng từ trên xuống dưới, và trong mỗi dòng từ trái sang phải
    rows.sort(key=lambda r: float(np.mean([g[1] for _, g in r])))
    ordered: list[OCRBox] = []
    for row in rows:
        row.sort(key=lambda item: item[1][0])
        ordered.extend(b for b, _ in row)

    return ordered, len(rows)


class EasyOCRRecognizer:
    """Bộ nhận dạng biển số dùng EasyOCR tối ưu cho bài toán ALPR."""

    ALLOWLIST = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"

    def __init__(
        self,
        gpu: bool | None = None,
        languages: list[str] | None = None,
        allowlist: str = ALLOWLIST,
        min_size: int = 8,
        text_threshold: float = 0.7,
        low_text: float = 0.3,
        link_threshold: float = 0.4,
        mag_ratio: float = 1.0,
        min_box_conf: float = 0.10,
        disable_internal_contrast: bool = True,
        model_storage_directory: str | None = None,
        user_network_directory: str | None = None,
        verbose: bool = False,
    ) -> None:
        import easyocr

        self.use_gpu = torch.cuda.is_available() if gpu is None else bool(gpu)
        self.languages = languages or ["en"]
        self.allowlist = allowlist
        self.min_size = min_size
        self.text_threshold = text_threshold
        self.low_text = low_text
        self.link_threshold = link_threshold
        self.mag_ratio = mag_ratio
        self.min_box_conf = min_box_conf
        self.disable_internal_contrast = disable_internal_contrast

        default_easyocr_root = Path(__file__).resolve().parent.parent / "pretrained" / "easyocr"
        model_dir = Path(model_storage_directory) if model_storage_directory else (default_easyocr_root / "model")
        user_net_dir = Path(user_network_directory) if user_network_directory else (default_easyocr_root / "user_network")
        model_dir.mkdir(parents=True, exist_ok=True)
        user_net_dir.mkdir(parents=True, exist_ok=True)

        self.reader = easyocr.Reader(
            lang_list=self.languages,
            gpu=self.use_gpu,
            model_storage_directory=str(model_dir),
            user_network_directory=str(user_net_dir),
            verbose=verbose,
        )

    def warm_up(self) -> None:
        """Chạy nháp 1 ảnh giả để làm nóng PyTorch/CUDA trước khi đo thời gian thực."""
        dummy = np.full((64, 192), 180, dtype=np.uint8)
        cv2.putText(dummy, "29A12345", (12, 46), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 20, 2)
        self.recognize_plate(dummy, mode="readtext", enable_vn_correction=False)

    def _filter_noise_boxes(
        self,
        raw_detections: list,
        img_height: int,
    ) -> list[OCRBox]:
        """Loại bỏ các hộp rỗng, độ tin cậy quá thấp hoặc ký tự phụ quá nhỏ."""
        candidates: list[tuple[OCRBox, float]] = []
        for poly, text, conf in raw_detections:
            cleaned = clean_plate_text(str(text))
            conf_f = float(conf)
            if not cleaned or conf_f < self.min_box_conf:
                continue
            _, _, _, box_h = _box_geometry(poly)
            if box_h < max(6.0, img_height * 0.12):
                continue
            candidates.append(
                (
                    OCRBox(
                        polygon=[[float(p[0]), float(p[1])] for p in poly],
                        text=str(text),
                        cleaned_text=cleaned,
                        confidence=conf_f,
                    ),
                    box_h,
                )
            )

        if len(candidates) <= 1:
            return [b for b, _ in candidates]

        # Nếu có hộp chữ chính đủ cao, loại bỏ hộp chữ quá nhỏ (ví dụ chữ trang trí dưới khung biển)
        max_h = max(h for _, h in candidates)
        return [b for b, h in candidates if h >= 0.42 * max_h]

    def recognize_plate(
        self,
        roi_image: np.ndarray,
        mode: OCRMode = "readtext",
        enable_vn_correction: bool = True,
    ) -> OCRResult:
        """
        Nhận dạng chuỗi biển số trên ảnh ROI (khuyến nghị truyền ROI_ocr_input hoặc ROI_enh).

        Args:
            roi_image: Ảnh biển số (mức xám 2D hoặc BGR 3D).
            mode: 'readtext' (CRAFT + CRNN, hỗ trợ 1 & 2 dòng) hoặc 'recognize' (chỉ CRNN, nhanh hơn).
            enable_vn_correction: Bật/tắt hiệu chỉnh cặp ký tự nhầm lẫn theo mẫu biển số VN.
        """
        if roi_image is None or roi_image.size == 0:
            return OCRResult(
                raw_text="",
                clean_text="",
                confidence=0.0,
                inference_ms=0.0,
                boxes=[],
                line_count=0,
                mode=mode,
            )

        img_h, img_w = roi_image.shape[:2]
        contrast_ths = 0.0 if self.disable_internal_contrast else 0.1
        adjust_contrast = 0.0 if self.disable_internal_contrast else 0.5

        t0 = time.perf_counter()
        if mode == "recognize":
            raw_detections = self.reader.recognize(
                roi_image,
                detail=1,
                allowlist=self.allowlist,
                contrast_ths=contrast_ths,
                adjust_contrast=adjust_contrast,
            )
            # recognize() có thể trả về poly dạng [x_min, x_max, y_min, y_max] hoặc 4 điểm
            normalized = []
            for item in raw_detections:
                poly, text, conf = item
                if len(poly) == 4 and isinstance(poly[0], (int, float)):
                    x1, x2, y1, y2 = poly
                    poly = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
                elif not poly:
                    poly = [[0, 0], [img_w, 0], [img_w, img_h], [0, img_h]]
                normalized.append((poly, text, conf))
            raw_detections = normalized
        else:
            raw_detections = self.reader.readtext(
                roi_image,
                allowlist=self.allowlist,
                detail=1,
                paragraph=False,
                min_size=self.min_size,
                text_threshold=self.text_threshold,
                low_text=self.low_text,
                link_threshold=self.link_threshold,
                mag_ratio=self.mag_ratio,
                contrast_ths=contrast_ths,
                adjust_contrast=adjust_contrast,
            )
        infer_ms = (time.perf_counter() - t0) * 1000.0

        valid_boxes = self._filter_noise_boxes(raw_detections, img_h)
        ordered_boxes, line_count = sort_ocr_boxes_reading_order(valid_boxes)

        if not ordered_boxes:
            return OCRResult(
                raw_text="",
                clean_text="",
                confidence=0.0,
                inference_ms=infer_ms,
                boxes=[],
                line_count=0,
                mode=mode,
            )

        raw_joined = "".join(b.cleaned_text for b in ordered_boxes)
        total_chars = sum(len(b.cleaned_text) for b in ordered_boxes)
        weighted_conf = (
            sum(b.confidence * len(b.cleaned_text) for b in ordered_boxes) / total_chars
            if total_chars > 0
            else 0.0
        )
        final_text = format_aware_postprocess(
            raw_joined,
            enable_vn_correction=enable_vn_correction,
        )

        return OCRResult(
            raw_text=raw_joined,
            clean_text=final_text,
            confidence=float(weighted_conf),
            inference_ms=infer_ms,
            boxes=ordered_boxes,
            line_count=line_count,
            mode=mode,
        )


def draw_ocr_boxes(image: np.ndarray, boxes: list[OCRBox]) -> np.ndarray:
    """Vẽ các khung chữ và nhãn nhận dạng của EasyOCR lên ảnh ROI để minh họa báo cáo."""
    vis = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image.copy()
    for box in boxes:
        pts = np.array(box.polygon, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(vis, [pts], isClosed=True, color=(0, 220, 0), thickness=2)
        x0, y0 = int(pts[0, 0, 0]), max(14, int(pts[0, 0, 1]) - 4)
        cv2.putText(
            vis,
            f"{box.cleaned_text} ({box.confidence:.2f})",
            (x0, y0),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (0, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return vis
