"""Run YOLO plate detection followed by the trained standalone CRNN."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

from lpr.crnn import CRNNRecognizer
from lpr.preprocessing import crop_with_margin

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".wmv", ".webm"}
MODEL_ALIASES = {
    name: f"yolo{version}{size}"
    for version, size in (("8", "s"), ("8", "n"), ("11", "s"), ("11", "n"), ("12", "n"), ("12", "s"))
    for name in (f"yolo{version}{size}", f"yolov{version}{size}", f"{version}{size}")
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detect plates with YOLO and read them with the trained CRNN."
    )
    parser.add_argument(
        "--source",
        required=True,
        help="Image, image directory, video file, or webcam index (for example 0).",
    )
    parser.add_argument("--checkpoint", required=True, help="Trained CRNN checkpoint from train_crnn.py.")
    parser.add_argument("--model", default="yolo11s", help="YOLO alias or path to detector .pt weights.")
    parser.add_argument("--conf", type=float, default=0.316)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--margin", type=float, default=0.08, help="Crop margin ratio around each detected plate.")
    parser.add_argument(
        "--ocr-interval",
        type=int,
        default=5,
        help="For videos, rerun CRNN every N frames per tracked plate.",
    )
    parser.add_argument("--no-show", action="store_true", help="Do not open preview windows.")
    parser.add_argument("--save-dir", help="Optional directory for annotated output images.")
    parser.add_argument(
        "--save-video",
        action="store_true",
        help="Save an annotated video to --save-dir (default: output_crnn).",
    )
    return parser.parse_args()


def resolve_model_path(project_dir: Path, model_arg: str) -> Path:
    alias = MODEL_ALIASES.get(model_arg.strip().lower())
    if alias:
        return project_dir / "experiments" / alias / "01_weights" / "best.pt"
    model_path = Path(model_arg).expanduser()
    return model_path if model_path.is_absolute() else project_dir / model_path


def recognize_image(
    image_path: Path,
    detector: YOLO,
    recognizer: CRNNRecognizer,
    device: int | str,
    args: argparse.Namespace,
) -> tuple[cv2.Mat, int]:
    frame = cv2.imread(str(image_path))
    if frame is None:
        raise ValueError(f"Could not read input image: {image_path}")
    result = detector.predict(
        frame,
        imgsz=args.imgsz,
        conf=args.conf,
        device=device,
        verbose=False,
    )[0]
    annotated = frame.copy()
    boxes = result.boxes
    count = 0
    if boxes is None:
        return annotated, count

    for index, box in enumerate(boxes):
        x1, y1, x2, y2 = [int(value) for value in box.xyxy[0].tolist()]
        confidence = float(box.conf[0])
        plate = crop_with_margin(
            frame,
            (x1, y1, x2, y2),
            margin_ratio=args.margin,
        )
        if plate.size == 0:
            continue
        text = recognizer.recognize(plate)
        count += 1
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 220, 0), 2)
        label = f"{text or '?'} ({confidence:.2f})"
        cv2.putText(
            annotated,
            label,
            (x1, max(20, y1 - 8 - index * 2)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 220, 0),
            2,
            cv2.LINE_AA,
        )
        print(f"{image_path.name}: detection {index + 1}: {text or '<empty>'} (YOLO {confidence:.3f})")
    return annotated, count


def run_on_video(
    source: str | int,
    detector: YOLO,
    recognizer: CRNNRecognizer,
    detector_device: int | str,
    args: argparse.Namespace,
    project_dir: Path,
) -> tuple[int, int]:
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open video source: {source}")

    is_webcam = isinstance(source, int)
    if args.save_video:
        output_dir = Path(args.save_dir).expanduser() if args.save_dir else project_dir / "output_crnn"
        output_dir.mkdir(parents=True, exist_ok=True)
        stem = f"webcam_{source}" if is_webcam else Path(source).stem
        output_path = output_dir / f"{stem}_crnn.mp4"
    else:
        output_path = None

    source_fps = cap.get(cv2.CAP_PROP_FPS)
    if not source_fps or source_fps <= 0 or source_fps > 240:
        source_fps = 30.0
    writer = None
    track_text: dict[int, str] = {}
    track_last_ocr: dict[int, int] = {}
    track_last_seen: dict[int, int] = {}
    frame_index = 0
    processed_frames = 0
    total_detections = 0
    started_at = time.perf_counter()
    last_log_at = started_at
    paused = False
    window_name = "YOLO + trained CRNN | SPACE: pause | Q/ESC: quit"

    print(f"Video source: {'webcam ' + str(source) if is_webcam else source}")
    print(f"Device: {detector_device} | OCR interval: {args.ocr_interval} frame(s)")
    if output_path is not None:
        print(f"Saving annotated video to: {output_path}")

    try:
        while True:
            if paused and not args.no_show:
                key = cv2.waitKey(30) & 0xFF
                if key == ord(" "):
                    paused = False
                elif key in (ord("q"), ord("Q"), 27):
                    break
                continue

            ok, frame = cap.read()
            if not ok:
                break
            frame_index += 1

            result = detector.track(
                frame,
                imgsz=args.imgsz,
                conf=args.conf,
                device=detector_device,
                persist=True,
                verbose=False,
            )[0]
            annotated = frame.copy()
            boxes = result.boxes
            count = len(boxes) if boxes is not None else 0
            total_detections += count

            if boxes is not None:
                track_ids = boxes.id.int().tolist() if boxes.id is not None else None
                for index, box in enumerate(boxes):
                    x1, y1, x2, y2 = [int(value) for value in box.xyxy[0].tolist()]
                    x1 = max(0, min(frame.shape[1], x1))
                    x2 = max(0, min(frame.shape[1], x2))
                    y1 = max(0, min(frame.shape[0], y1))
                    y2 = max(0, min(frame.shape[0], y2))
                    confidence = float(box.conf[0])

                    track_id = track_ids[index] if track_ids is not None else None
                    if track_id is None:
                        plate = crop_with_margin(
                            frame,
                            (x1, y1, x2, y2),
                            margin_ratio=args.margin,
                        )
                        plate_text = recognizer.recognize(plate) if plate.size else ""
                    else:
                        track_last_seen[track_id] = frame_index
                        needs_ocr = (
                            track_id not in track_text
                            or frame_index - track_last_ocr[track_id] >= args.ocr_interval
                        )
                        if needs_ocr and x2 > x1 and y2 > y1:
                            plate = crop_with_margin(
                                frame,
                                (x1, y1, x2, y2),
                                margin_ratio=args.margin,
                            )
                            if plate.size:
                                track_text[track_id] = recognizer.recognize(plate)
                                track_last_ocr[track_id] = frame_index
                        plate_text = track_text.get(track_id, "")

                    cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 220, 0), 2)
                    label = f"{plate_text or '?'} ({confidence:.2f})"
                    cv2.putText(
                        annotated,
                        label,
                        (x1, max(20, y1 - 8 - index * 2)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (0, 220, 0),
                        2,
                        cv2.LINE_AA,
                    )

            stale_ids = [
                track_id
                for track_id, last_seen in track_last_seen.items()
                if frame_index - last_seen > 300
            ]
            for track_id in stale_ids:
                track_last_seen.pop(track_id, None)
                track_last_ocr.pop(track_id, None)
                track_text.pop(track_id, None)

            processed_frames += 1
            elapsed = time.perf_counter() - started_at
            average_fps = processed_frames / elapsed if elapsed > 0 else 0.0
            cv2.putText(
                annotated,
                f"FPS: {average_fps:.1f} | Plates: {count}",
                (14, 34),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

            if output_path is not None and writer is None:
                height, width = frame.shape[:2]
                writer = cv2.VideoWriter(
                    str(output_path),
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    source_fps,
                    (width, height),
                )
                if not writer.isOpened():
                    raise OSError(f"Could not create output video: {output_path}")
            if writer is not None:
                writer.write(annotated)

            if not args.no_show:
                display = annotated
                if display.shape[1] > 1280:
                    scale = 1280.0 / display.shape[1]
                    display = cv2.resize(
                        display,
                        (1280, int(display.shape[0] * scale)),
                    )
                cv2.imshow(window_name, display)
                key = cv2.waitKey(1) & 0xFF
                if key == ord(" "):
                    paused = True
                elif key in (ord("q"), ord("Q"), 27):
                    break

            now = time.perf_counter()
            if now - last_log_at >= 2.0:
                last_log_at = now
                print(
                    f"Frames: {processed_frames} | FPS: {average_fps:.2f} | "
                    f"Total detections: {total_detections}"
                )
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if not args.no_show:
            cv2.destroyAllWindows()

    elapsed = time.perf_counter() - started_at
    average_fps = processed_frames / elapsed if elapsed > 0 else 0.0
    print(
        f"Finished: {processed_frames} frames, {total_detections} detections, "
        f"{average_fps:.2f} FPS."
    )
    if output_path is not None and writer is not None:
        print(f"Annotated video saved to: {output_path}")
    return processed_frames, total_detections


def main() -> None:
    args = parse_args()
    if args.margin < 0 or args.ocr_interval < 1:
        raise ValueError("--margin cannot be negative and --ocr-interval must be positive.")
    project_dir = Path(__file__).resolve().parent
    source_value = args.source.strip()
    is_webcam = source_value.isdecimal()
    source = int(source_value) if is_webcam else Path(source_value).expanduser()
    checkpoint = Path(args.checkpoint).expanduser()
    model_path = resolve_model_path(project_dir, args.model)
    if not is_webcam and not source.exists():
        raise FileNotFoundError(f"Input source does not exist: {source}")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"CRNN checkpoint does not exist: {checkpoint}")
    if not model_path.is_file():
        raise FileNotFoundError(f"YOLO weights do not exist: {model_path}")

    detector_device: int | str = 0 if torch.cuda.is_available() else "cpu"
    crnn_device = "cuda:0" if torch.cuda.is_available() else "cpu"
    detector = YOLO(str(model_path))
    recognizer = CRNNRecognizer(checkpoint, device=crnn_device)
    save_dir = Path(args.save_dir).expanduser() if args.save_dir else None
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)

    if is_webcam:
        run_on_video(
            source,
            detector,
            recognizer,
            detector_device,
            args,
            project_dir,
        )
        return

    if source.is_dir():
        image_paths = sorted(path for path in source.iterdir() if path.suffix.lower() in IMAGE_EXTS)
        if not image_paths:
            raise ValueError(f"Input directory contains no supported images: {source}")
    elif source.suffix.lower() in IMAGE_EXTS:
        image_paths = [source]
    elif source.suffix.lower() in VIDEO_EXTS:
        run_on_video(
            str(source),
            detector,
            recognizer,
            detector_device,
            args,
            project_dir,
        )
        return
    else:
        raise ValueError(
            f"Unsupported input source: {source}. Provide an image, image directory, video, or webcam index."
        )

    for image_path in image_paths:
        annotated, count = recognize_image(
            image_path,
            detector,
            recognizer,
            detector_device,
            args,
        )
        print(f"{image_path.name}: {count} plate(s)")
        if save_dir is not None:
            output_path = save_dir / f"{image_path.stem}_crnn.jpg"
            if not cv2.imwrite(str(output_path), annotated):
                raise OSError(f"Could not save annotated image: {output_path}")
        if not args.no_show:
            display = annotated
            if display.shape[1] > 1280:
                scale = 1280.0 / display.shape[1]
                display = cv2.resize(
                    display,
                    (1280, int(display.shape[0] * scale)),
                )
            cv2.imshow("YOLO + CRNN (press any key for next image, ESC to quit)", display)
            if cv2.waitKey(0) & 0xFF == 27:
                break

    if not args.no_show:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
