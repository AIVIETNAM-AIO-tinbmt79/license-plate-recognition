"""Run YOLO plate detection followed by the trained standalone CRNN."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

from lpr.crnn import CRNNRecognizer
from lpr.preprocessing import crop_with_margin

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MODEL_ALIASES = {
    name: f"yolo{version}{size}"
    for version, size in (("8", "s"), ("8", "n"), ("11", "s"), ("11", "n"), ("12", "n"), ("12", "s"))
    for name in (f"yolo{version}{size}", f"yolov{version}{size}", f"{version}{size}")
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Detect plates with YOLO and read them with CRNN.")
    parser.add_argument("--source", required=True, help="Image file or directory of images.")
    parser.add_argument("--checkpoint", required=True, help="Trained CRNN checkpoint from train_crnn.py.")
    parser.add_argument("--model", default="yolo11s", help="YOLO alias or path to detector .pt weights.")
    parser.add_argument("--conf", type=float, default=0.316)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--margin", type=float, default=0.08, help="Crop margin ratio around each detected plate.")
    parser.add_argument("--no-show", action="store_true", help="Do not open preview windows.")
    parser.add_argument("--save-dir", help="Optional directory for annotated output images.")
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


def main() -> None:
    args = parse_args()
    if args.margin < 0:
        raise ValueError("--margin cannot be negative.")
    project_dir = Path(__file__).resolve().parent
    source = Path(args.source).expanduser()
    checkpoint = Path(args.checkpoint).expanduser()
    model_path = resolve_model_path(project_dir, args.model)
    if not source.exists():
        raise FileNotFoundError(f"Input source does not exist: {source}")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"CRNN checkpoint does not exist: {checkpoint}")
    if not model_path.is_file():
        raise FileNotFoundError(f"YOLO weights do not exist: {model_path}")

    image_paths = (
        sorted(path for path in source.iterdir() if path.suffix.lower() in IMAGE_EXTS)
        if source.is_dir()
        else [source]
    )
    if not image_paths or any(path.suffix.lower() not in IMAGE_EXTS for path in image_paths):
        raise ValueError("--source must be an image or a directory containing images.")

    device: int | str = 0 if torch.cuda.is_available() else "cpu"
    detector = YOLO(str(model_path))
    recognizer = CRNNRecognizer(checkpoint, device=device)
    save_dir = Path(args.save_dir).expanduser() if args.save_dir else None
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)

    for image_path in image_paths:
        annotated, count = recognize_image(image_path, detector, recognizer, device, args)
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
