"""Gói xử lý ảnh số và nhận dạng biển số xe (Giai đoạn 2)."""

from lpr.crnn import CRNN, CRNNRecognizer, prepare_crnn_input
from lpr.ocr_easyocr import EasyOCRRecognizer, OCRBox, OCRResult
from lpr.postprocessing import clean_plate_text, format_aware_postprocess
from lpr.preprocessing import (
    PreprocessConfig,
    PreprocessResult,
    preprocess_plate,
    rectify_perspective,
    split_and_join_two_line,
)

__all__ = [
    "CRNN",
    "CRNNRecognizer",
    "EasyOCRRecognizer",
    "OCRBox",
    "OCRResult",
    "PreprocessConfig",
    "PreprocessResult",
    "clean_plate_text",
    "format_aware_postprocess",
    "prepare_crnn_input",
    "preprocess_plate",
    "rectify_perspective",
    "split_and_join_two_line",
]
