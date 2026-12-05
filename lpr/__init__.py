"""Gói xử lý ảnh số và nhận dạng biển số xe (Giai đoạn 2)."""

from lpr.ocr_easyocr import EasyOCRRecognizer, OCRBox, OCRResult
from lpr.postprocessing import clean_plate_text, format_aware_postprocess
from lpr.preprocessing import PreprocessConfig, PreprocessResult, preprocess_plate

__all__ = [
    "EasyOCRRecognizer",
    "OCRBox",
    "OCRResult",
    "PreprocessConfig",
    "PreprocessResult",
    "clean_plate_text",
    "format_aware_postprocess",
    "preprocess_plate",
]
