r"""
Script kiểm thử toàn trình Giai đoạn 1 (YOLO) + Tiền xử lý ảnh + Giai đoạn 2B (EasyOCR).

Hỗ trợ 3 chế độ đầu vào:
    1. Ảnh tĩnh hoặc thư mục ảnh (--source path/to/img_or_dir)
    2. Tệp video .mp4 / .avi / .mov (--source path/to/video.mp4)
    3. Webcam trực tiếp (--source 0)

Cách chạy mẫu (trong .venv):
    python test_easyocr.py --source "path/to/image.jpg" --save-steps
    python test_easyocr.py --source "path/to/folder_images" --save-steps
    python test_easyocr.py --source "path/to/video.mp4" --ocr-interval 5
    python test_easyocr.py --source 0 --ocr-mode recognize
"""

from __future__ import annotations

import argparse
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from lpr.ocr_easyocr import EasyOCRRecognizer, draw_ocr_boxes
from lpr.preprocessing import PreprocessConfig, crop_with_margin, preprocess_plate

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

SHORT_MODEL_ALIASES = {
    "8s": "yolo8s",
    "yolov8s": "yolo8s",
    "yolo8s": "yolo8s",
    "8n": "yolo8n",
    "yolov8n": "yolo8n",
    "yolo8n": "yolo8n",
    "11s": "yolo11s",
    "yolov11s": "yolo11s",
    "yolo11s": "yolo11s",
    "11n": "yolo11n",
    "yolov11n": "yolo11n",
    "yolo11n": "yolo11n",
    "12n": "yolo12n",
    "yolov12n": "yolo12n",
    "yolo12n": "yolo12n",
    "12s": "yolo12s",
    "yolov12s": "yolo12s",
    "yolo12s": "yolo12s",
}


def resolve_model_path(project_dir: Path, model_arg: str) -> tuple[Path, str]:
    """Ánh xạ tên model ngắn của dự án sang đường dẫn file best.pt."""
    alias = SHORT_MODEL_ALIASES.get(model_arg.strip().lower())
    if alias:
        return project_dir / "experiments" / alias / "01_weights" / "best.pt", alias

    p = Path(model_arg)
    if not p.is_absolute():
        p = project_dir / p
    return p, p.stem


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Kiểm thử nhận dạng biển số xe YOLO + Tiền xử lý XLAS + EasyOCR"
    )
    parser.add_argument(
        "--source",
        type=str,
        required=True,
        help="Đường dẫn ảnh, thư mục ảnh, file video hoặc '0' cho webcam.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolo11s",
        help="Model YOLO (mặc định: yolo11s — mô hình chính của dự án).",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.316,
        help="Ngưỡng tin cậy phát hiện biển số (mặc định 0.316 tối ưu cho yolo11s).",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Kích thước đầu vào YOLO (mặc định: 640).",
    )
    parser.add_argument(
        "--ocr-mode",
        type=str,
        choices=["readtext", "recognize"],
        default="readtext",
        help="readtext (CRAFT+CRNN chuẩn, hỗ trợ 1 & 2 dòng) | recognize (chỉ CRNN, nhanh hơn cho 1 dòng).",
    )
    parser.add_argument(
        "--no-preprocess",
        action="store_true",
        help="Tắt khối tiền xử lý XLAS (dùng ROI thô) để đối chứng Ablation.",
    )
    parser.add_argument(
        "--no-vn-fix",
        action="store_true",
        help="Tắt hiệu chỉnh cặp ký tự nhầm lẫn theo mẫu biển số VN.",
    )
    parser.add_argument(
        "--save-steps",
        action="store_true",
        help="Lưu ảnh trung gian (raw, clahe, bilateral, deskew, ocr_boxes) vào experiments/<model>/08_easyocr_tests/.",
    )
    parser.add_argument(
        "--save-vis",
        action="store_true",
        help="Lưu ảnh/video kết quả cuối có gắn khung biển số và chuỗi OCR.",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Không mở cửa sổ hiển thị (phù hợp chạy batch hoặc headless).",
    )
    parser.add_argument(
        "--ocr-interval",
        type=int,
        default=4,
        help="Trên video: chạy OCR lại mỗi N frame cho mỗi track_id (mặc định: 4).",
    )
    parser.add_argument(
        "--min-blur-var",
        type=float,
        default=25.0,
        help="Ngưỡng độ nét Laplacian tối thiểu trên video để chạy OCR (mặc định: 25.0).",
    )
    return parser.parse_args()


def build_preprocess_config(disable_preprocess: bool) -> PreprocessConfig:
    """Tạo cấu hình tiền xử lý đầy đủ hoặc cấu hình đối chứng không tiền xử lý."""
    if not disable_preprocess:
        return PreprocessConfig()
    return PreprocessConfig(
        margin_ratio=0.0,
        use_bicubic=False,
        use_clahe=False,
        use_bilateral=False,
        use_deskew=False,
        use_border_pad=False,
        use_binarize=False,
    )


def save_intermediate_steps(
    out_dir: Path,
    prefix: str,
    step_images: dict[str, np.ndarray],
    ocr_input: np.ndarray,
    boxes: list,
) -> None:
    """Lưu các bước tiền xử lý và khung chữ EasyOCR ra file ảnh để phục vụ báo cáo."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for step_name, img in step_images.items():
        cv2.imwrite(str(out_dir / f"{prefix}_{step_name}.jpg"), img)
    if boxes:
        ocr_vis = draw_ocr_boxes(ocr_input, boxes)
        cv2.imwrite(str(out_dir / f"{prefix}_10_easyocr_boxes.jpg"), ocr_vis)


def draw_plate_overlay(
    canvas: np.ndarray,
    bbox: tuple[int, int, int, int],
    det_conf: float,
    plate_text: str,
    ocr_conf: float,
) -> None:
    """Vẽ hộp giới hạn và nhãn biển số đã nhận dạng lên ảnh kết quả."""
    x1, y1, x2, y2 = bbox
    cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 220, 0), 2)
    label = f"{plate_text or '?'} ({ocr_conf:.2f} | det:{det_conf:.2f})"
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2)
    bg_y1 = max(0, y1 - th - 10)
    cv2.rectangle(canvas, (x1, bg_y1), (x1 + tw + 10, y1), (0, 180, 0), -1)
    cv2.putText(
        canvas,
        label,
        (x1 + 5, max(th + 2, y1 - 5)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )


def run_on_images(
    image_paths: list[Path],
    detector: YOLO,
    recognizer: EasyOCRRecognizer,
    args: argparse.Namespace,
    out_base: Path,
    device: int | str,
) -> None:
    """Chạy kiểm thử End-to-End trên 1 ảnh hoặc danh sách ảnh tĩnh."""
    pp_cfg = build_preprocess_config(args.no_preprocess)
    steps_dir = out_base / "steps"
    vis_dir = out_base / "visualizations"
    if args.save_vis:
        vis_dir.mkdir(parents=True, exist_ok=True)

    total_plates = 0
    total_det_ms = 0.0
    total_ocr_ms = 0.0

    for img_path in image_paths:
        frame = cv2.imread(str(img_path))
        if frame is None:
            print(f"[CẢNH BÁO] Không đọc được ảnh: {img_path}")
            continue

        t0 = time.perf_counter()
        results = detector.predict(
            frame,
            imgsz=args.imgsz,
            conf=args.conf,
            device=device,
            verbose=False,
        )
        det_ms = (time.perf_counter() - t0) * 1000.0
        total_det_ms += det_ms

        boxes = results[0].boxes
        vis = frame.copy()
        num_det = len(boxes) if boxes is not None else 0
        print(f"\n[Ảnh] {img_path.name} | Det: {det_ms:.1f} ms | Số biển: {num_det}")

        if boxes is not None and num_det > 0:
            for idx, box in enumerate(boxes):
                x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                det_conf = float(box.conf[0])
                roi = crop_with_margin(frame, (x1, y1, x2, y2), margin_ratio=pp_cfg.margin_ratio)
                if roi.size == 0:
                    continue

                prep = preprocess_plate(roi, pp_cfg)
                ocr_res = recognizer.recognize_plate(
                    prep.roi_ocr_input,
                    mode=args.ocr_mode,
                    enable_vn_correction=not args.no_vn_fix,
                )
                total_plates += 1
                total_ocr_ms += ocr_res.inference_ms

                print(
                    f"  - Biển #{idx + 1}: text='{ocr_res.clean_text}' "
                    f"(raw='{ocr_res.raw_text}', conf={ocr_res.confidence:.3f}, "
                    f"lines={ocr_res.line_count}, skew={prep.skew_angle:+.1f}°, "
                    f"ocr={ocr_res.inference_ms:.1f} ms)"
                )

                draw_plate_overlay(
                    vis,
                    (max(0, x1), max(0, y1), min(frame.shape[1], x2), min(frame.shape[0], y2)),
                    det_conf,
                    ocr_res.clean_text,
                    ocr_res.confidence,
                )

                if args.save_steps:
                    save_intermediate_steps(
                        steps_dir,
                        f"{img_path.stem}_p{idx + 1}",
                        prep.step_images,
                        prep.roi_ocr_input,
                        ocr_res.boxes,
                    )

        if args.save_vis:
            cv2.imwrite(str(vis_dir / f"{img_path.stem}_ocr.jpg"), vis)

        if not args.no_show:
            disp = vis
            if disp.shape[1] > 1280:
                scale = 1280.0 / disp.shape[1]
                disp = cv2.resize(disp, (1280, int(disp.shape[0] * scale)))
            cv2.imshow("ALPR EasyOCR Preview (nhan phim bat ky de tiep tuc, ESC de thoat)", disp)
            key = cv2.waitKey(0) & 0xFF
            if key == 27:
                break

    if not args.no_show:
        cv2.destroyAllWindows()

    print("\n" + "=" * 68)
    print(f"TỔNG KẾT ({len(image_paths)} ảnh, {total_plates} biển số):")
    if image_paths:
        print(f"  - Trung bình Detection : {total_det_ms / len(image_paths):.1f} ms/ảnh")
    if total_plates > 0:
        print(f"  - Trung bình EasyOCR   : {total_ocr_ms / total_plates:.1f} ms/biển ({args.ocr_mode})")
    if args.save_steps:
        print(f"  - Ảnh trung gian lưu tại: {steps_dir}")
    if args.save_vis:
        print(f"  - Ảnh kết quả lưu tại   : {vis_dir}")
    print("=" * 68)


def run_on_video(
    source: str | int,
    detector: YOLO,
    recognizer: EasyOCRRecognizer,
    args: argparse.Namespace,
    out_base: Path,
    device: int | str,
) -> None:
    """Chạy kiểm thử video/webcam kết hợp tracking theo ID và bỏ phiếu đa khung hình."""
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Không mở được nguồn video: {source}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    if not src_fps or src_fps <= 0 or src_fps > 240:
        src_fps = 30.0

    writer = None
    out_video_path = None
    if args.save_vis:
        out_base.mkdir(parents=True, exist_ok=True)
        stem = f"webcam_{source}" if isinstance(source, int) else Path(source).stem
        out_video_path = out_base / f"{stem}_easyocr.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_video_path), fourcc, src_fps, (width, height))

    pp_cfg = build_preprocess_config(args.no_preprocess)
    track_votes: dict[int, Counter[str]] = defaultdict(Counter)
    track_best_conf: dict[int, float] = {}
    track_last_ocr_frame: dict[int, int] = {}

    frame_idx = 0
    t_start = time.perf_counter()
    win_name = "ALPR Video [YOLO + EasyOCR] | SPACE: Pause | Q/ESC: Quit"
    paused = False

    try:
        while True:
            if paused and not args.no_show:
                key = cv2.waitKey(30) & 0xFF
                if key == ord(" "):
                    paused = False
                elif key in (ord("q"), ord("Q"), 27):
                    break
                continue

            ret, frame = cap.read()
            if not ret:
                break
            frame_idx += 1

            results = detector.track(
                frame,
                imgsz=args.imgsz,
                conf=args.conf,
                device=device,
                persist=True,
                verbose=False,
            )
            res = results[0]
            vis = frame.copy()

            boxes = res.boxes
            if boxes is not None and len(boxes) > 0:
                ids = boxes.id.int().tolist() if boxes.id is not None else list(range(len(boxes)))
                for box, tid in zip(boxes, ids):
                    x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                    x1c, y1c = max(0, x1), max(0, y1)
                    x2c, y2c = min(width, x2), min(height, y2)
                    det_conf = float(box.conf[0])
                    box_w, box_h = x2c - x1c, y2c - y1c

                    last_f = track_last_ocr_frame.get(tid, -9999)
                    need_ocr = (tid not in track_votes) or ((frame_idx - last_f) >= max(1, args.ocr_interval))

                    if need_ocr and box_w >= 35 and box_h >= 14:
                        roi = crop_with_margin(frame, (x1c, y1c, x2c, y2c), margin_ratio=pp_cfg.margin_ratio)
                        if roi.size > 0:
                            gray_chk = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
                            blur_var = float(cv2.Laplacian(gray_chk, cv2.CV_64F).var())
                            if blur_var >= args.min_blur_var or tid not in track_votes:
                                prep = preprocess_plate(roi, pp_cfg)
                                ocr_res = recognizer.recognize_plate(
                                    prep.roi_ocr_input,
                                    mode=args.ocr_mode,
                                    enable_vn_correction=not args.no_vn_fix,
                                )
                                track_last_ocr_frame[tid] = frame_idx
                                if ocr_res.clean_text:
                                    # Trọng số phiếu bầu tỷ lệ với confidence của OCR
                                    track_votes[tid][ocr_res.clean_text] += max(1, int(round(ocr_res.confidence * 10)))
                                    prev_c = track_best_conf.get(tid, 0.0)
                                    track_best_conf[tid] = max(prev_c, ocr_res.confidence)

                    best_text = track_votes[tid].most_common(1)[0][0] if track_votes[tid] else ""
                    best_conf = track_best_conf.get(tid, 0.0)
                    draw_plate_overlay(vis, (x1c, y1c, x2c, y2c), det_conf, best_text, best_conf)

            elapsed = time.perf_counter() - t_start
            avg_fps = frame_idx / elapsed if elapsed > 0 else 0.0
            cv2.putText(
                vis,
                f"FPS: {avg_fps:.1f} | Mode: {args.ocr_mode}",
                (14, 34),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

            if writer is not None:
                writer.write(vis)

            if not args.no_show:
                disp = vis
                if width > 1280:
                    scale = 1280.0 / width
                    disp = cv2.resize(vis, (1280, int(height * scale)))
                cv2.imshow(win_name, disp)
                key = cv2.waitKey(1) & 0xFF
                if key == ord(" "):
                    paused = True
                elif key in (ord("q"), ord("Q"), 27):
                    break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if not args.no_show:
            cv2.destroyAllWindows()

    if out_video_path:
        print(f"Video kết quả đã lưu tại: {out_video_path}")


def main() -> None:
    args = parse_args()
    project_dir = Path(__file__).resolve().parent
    model_path, model_label = resolve_model_path(project_dir, args.model)
    if not model_path.exists():
        raise FileNotFoundError(f"Không tìm thấy trọng số YOLO: {model_path}")

    device: int | str = 0 if torch.cuda.is_available() else "cpu"
    print("=" * 68)
    print(f"YOLO Model : {model_label} ({model_path.name})")
    print(f"Device     : {'GPU - ' + torch.cuda.get_device_name(0) if device == 0 else 'CPU'}")
    print(f"EasyOCR    : mode={args.ocr_mode}, preprocess={not args.no_preprocess}, vn_fix={not args.no_vn_fix}")
    print("=" * 68)

    detector = YOLO(str(model_path))
    recognizer = EasyOCRRecognizer(
        gpu=(device == 0),
        disable_internal_contrast=(not args.no_preprocess),
    )
    recognizer.warm_up()

    out_base = project_dir / "experiments" / model_label / "08_easyocr_tests"

    if args.source.isdigit():
        run_on_video(int(args.source), detector, recognizer, args, out_base, device)
        return

    src_path = Path(args.source)
    if not src_path.exists():
        raise FileNotFoundError(f"Không tìm thấy nguồn đầu vào: {src_path}")

    if src_path.is_dir():
        images = sorted(p for p in src_path.iterdir() if p.suffix.lower() in IMAGE_EXTS)
        if not images:
            raise FileNotFoundError(f"Thư mục không chứa tệp ảnh hợp lệ: {src_path}")
        run_on_images(images, detector, recognizer, args, out_base, device)
    elif src_path.suffix.lower() in IMAGE_EXTS:
        run_on_images([src_path], detector, recognizer, args, out_base, device)
    else:
        run_on_video(str(src_path), detector, recognizer, args, out_base, device)


if __name__ == "__main__":
    main()
