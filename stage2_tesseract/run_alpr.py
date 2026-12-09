"""
Pipeline 2 giai đoạn gọn sạch: YOLOv11n -> Tiền xử lý ảnh số -> Tesseract OCR.
Hỗ trợ chạy trực tiếp cho 1 ảnh, cả thư mục ảnh, video (.mp4) hoặc webcam ('0').

Cách chạy:
    .\\.venv\\Scripts\\python.exe stage2_tesseract/run_alpr.py --source stage2_tesseract/data/test_images
    .\\.venv\\Scripts\\python.exe stage2_tesseract/run_alpr.py --source "C:\\path\\video.mp4"
"""

import argparse
import math
import time
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from ocr_tesseract import init_tesseract, is_valid_vn_plate, recognize_plate
from preprocess import crop_roi, preprocess_plate, save_steps_grid

STAGE2_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = STAGE2_DIR.parent
DEFAULT_WEIGHTS = PROJECT_ROOT / "experiments" / "yolo11n" / "01_weights" / "best.pt"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class SimplePlateTracker:
    """Theo dõi biển số trên video bằng vận tốc + khoảng cách tâm và bỏ phiếu ổn định chữ."""

    def __init__(self, max_missed: int = 25):
        self.max_missed = max_missed
        self._next_id = 1
        self._tracks: dict[int, dict] = {}

    def update(self, bboxes: list[list[float]], frame_idx: int) -> list[dict]:
        matched, used = [], set()
        for box in bboxes:
            cx, cy = 0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])
            bw, bh = max(12.0, box[2] - box[0]), max(10.0, box[3] - box[1])
            diag = math.hypot(bw, bh)

            best_id, best_dist = None, 1.85 * diag
            for tid, tr in self._tracks.items():
                if tid in used:
                    continue
                dt = min(12, frame_idx - tr["last_seen"])
                px, py = tr["cx"] + tr["vx"] * dt, tr["cy"] + tr["vy"] * dt
                tbw = max(12.0, tr["bbox"][2] - tr["bbox"][0])
                if min(bw, tbw) / max(bw, tbw) < 0.55:
                    continue
                dist = math.hypot(cx - px, cy - py)
                if dist <= best_dist:
                    best_dist, best_id = dist, tid

            if best_id is not None:
                tr = self._tracks[best_id]
                dt = max(1, frame_idx - tr["last_seen"])
                if dt <= 8:
                    tr["vx"] = 0.65 * tr["vx"] + 0.35 * ((cx - tr["cx"]) / dt)
                    tr["vy"] = 0.65 * tr["vy"] + 0.35 * ((cy - tr["cy"]) / dt)
                tr.update({"bbox": box, "cx": cx, "cy": cy, "last_seen": frame_idx})
                used.add(best_id)
                matched.append(tr)
            else:
                tr = {
                    "id": self._next_id, "bbox": box, "cx": cx, "cy": cy, "vx": 0.0, "vy": 0.0,
                    "last_seen": frame_idx, "last_ocr": -999, "history": deque(maxlen=15),
                    "text": "", "conf": 0.0,
                }
                self._tracks[self._next_id] = tr
                used.add(self._next_id)
                self._next_id += 1
                matched.append(tr)

        for tid in [k for k, v in self._tracks.items() if frame_idx - v["last_seen"] > self.max_missed]:
            del self._tracks[tid]
        return matched

    @staticmethod
    def vote(tr: dict, text: str, conf: float, bw: float, frame_idx: int) -> None:
        tr["last_ocr"] = frame_idx
        digits = sum(c.isdigit() for c in text)
        if len(text) < 6 or (conf < 0.30 and digits < 5):
            return
        w = max(0.2, conf) * min(2.0, max(0.5, bw / 68.0)) * (2.0 if is_valid_vn_plate(text) else 0.8)
        tr["history"].append((text, conf, w))
        scores, confs = defaultdict(float), defaultdict(list)
        for t, c, wt in tr["history"]:
            scores[t] += wt
            confs[t].append(c)
        best = max(scores, key=scores.get)
        tr["text"], tr["conf"] = best, float(np.mean(confs[best]))


def draw_box(img: np.ndarray, bbox: list[float], label: str, color: tuple[int, int, int]) -> None:
    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    ty = max(th + 8, y1 - 6)
    cv2.rectangle(img, (x1, ty - th - 8), (x1 + tw + 8, ty + 2), color, -1)
    cv2.putText(img, label, (x1 + 4, ty - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)


def run_images(model: YOLO, device, paths: list[Path], args: argparse.Namespace) -> None:
    out_pred = STAGE2_DIR / "outputs" / "predictions"
    out_steps = STAGE2_DIR / "outputs" / "intermediate_steps"
    out_pred.mkdir(parents=True, exist_ok=True)
    out_steps.mkdir(parents=True, exist_ok=True)

    for p in paths:
        img = cv2.imread(str(p))
        if img is None:
            continue
        t0 = time.perf_counter()
        res = model.predict(img, conf=args.conf, imgsz=args.imgsz, device=device, verbose=False)[0]
        vis = img.copy()
        texts = []

        if res.boxes is not None:
            for idx, box in enumerate(res.boxes):
                bbox = box.xyxy[0].cpu().numpy().tolist()
                det_c = float(box.conf[0])
                roi = crop_roi(img, bbox, margin=0.0 if args.stage == "A" else 0.03)
                prep = preprocess_plate(roi, stage=args.stage, collect_steps=args.save_steps)
                ocr = recognize_plate(prep["ocr_input"], prep["is_two_line"], apply_vn_regex=(args.stage == "F"))
                texts.append(ocr["text"] or "[EMPTY]")

                draw_box(vis, bbox, f"{ocr['text'] or '[EMPTY]'} | det:{det_c:.2f} ocr:{ocr['conf']:.2f}", (0, 185, 55))
                if args.save_steps:
                    title = f"{p.name} | [{prep['plate_color']}] {ocr['text'] or 'EMPTY'} (conf={ocr['conf']:.2f}, PSM={ocr['psm']})"
                    save_steps_grid(prep["steps"], out_steps / f"{p.stem}_plate{idx + 1}_steps.png", title)

        ms = (time.perf_counter() - t0) * 1000.0
        cv2.imwrite(str(out_pred / f"{p.stem}_pred.jpg"), vis)
        print(f"[{p.name:18s}] Stage({args.stage}): {texts} | {ms:.0f} ms ({1000.0 / max(1, ms):.1f} FPS)")

    print(f"\nDa luu ket qua tai: {STAGE2_DIR / 'outputs'}")


def run_video(model: YOLO, device, source: str, args: argparse.Namespace) -> None:
    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if not cap.isOpened():
        raise RuntimeError(f"Không mở được nguồn video: {source}")

    tracker = SimplePlateTracker()
    frame_idx, paused = 0, False
    print("Dang chay video... Nhan [SPACE] tam dung, [Q] hoac [ESC] thoat.")

    while True:
        if not paused:
            ok, frame = cap.read()
            if not ok:
                break
            frame_idx += 1
            t0 = time.perf_counter()
            res = model.predict(frame, conf=args.conf, imgsz=args.imgsz, device=device, verbose=False)[0]
            bboxes, dets = [], []
            if res.boxes is not None:
                for b in res.boxes:
                    bboxes.append(b.xyxy[0].cpu().numpy().tolist())
                    dets.append(float(b.conf[0]))

            tracks = tracker.update(bboxes, frame_idx)
            vis, ocr_calls = frame.copy(), 0
            for tr, det_c in zip(tracks, dets):
                bw = tr["bbox"][2] - tr["bbox"][0]
                locked = len(tr["history"]) >= 4 and is_valid_vn_plate(tr["text"]) and tr["conf"] >= 0.70
                interval = 15 if locked else args.ocr_interval
                if bw >= args.min_ocr_width and (frame_idx - tr["last_ocr"]) >= interval and ocr_calls < 2:
                    prep = preprocess_plate(crop_roi(frame, tr["bbox"]), stage=args.stage)
                    ocr = recognize_plate(prep["ocr_input"], prep["is_two_line"], apply_vn_regex=(args.stage == "F"))
                    tracker.vote(tr, ocr["text"], ocr["conf"], bw, frame_idx)
                    ocr_calls += 1

                if tr["text"]:
                    draw_box(vis, tr["bbox"], f"#{tr['id']} {tr['text']} | det:{det_c:.2f} ocr:{tr['conf']:.2f}", (0, 185, 55))
                else:
                    tag = "[FAR]" if bw < args.min_ocr_width else "[...]"
                    draw_box(vis, tr["bbox"], f"#{tr['id']} {tag} det:{det_c:.2f}", (0, 170, 255))

            fps = 1000.0 / max(1.0, (time.perf_counter() - t0) * 1000.0)
            cv2.rectangle(vis, (8, 8), (430, 36), (20, 20, 20), -1)
            cv2.putText(vis, f"YOLOv11n + Tesseract | {fps:.1f} FPS | OCR calls: {ocr_calls}", (14, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imshow("ALPR Stage 2 - YOLOv11n + Tesseract OCR", vis)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            break
        if key == 32:
            paused = not paused

    cap.release()
    cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy nhận dạng biển số: YOLOv11n + Tesseract OCR")
    parser.add_argument("--source", required=True, help="Ảnh, thư mục ảnh, file video (.mp4) hoặc '0' (webcam)")
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS), help="Đường dẫn trọng số YOLO (mặc định: YOLOv11n)")
    parser.add_argument("--stage", default="F", choices=["A", "B", "C", "D", "E", "F"], help="Mức tiền xử lý A..F")
    parser.add_argument("--conf", type=float, default=None, help="Ngưỡng tin cậy YOLO (0.466 ảnh / 0.30 video)")
    parser.add_argument("--imgsz", type=int, default=None, help="Kích thước ảnh YOLO (640 ảnh / 960 video)")
    parser.add_argument("--ocr-interval", type=int, default=6, help="[Video] Số frame giữa 2 lần gọi OCR cho cùng 1 xe")
    parser.add_argument("--min-ocr-width", type=int, default=60, help="[Video] Bề rộng tối thiểu (px) mới đọc OCR")
    parser.add_argument("--save-steps", action="store_true", default=True, help="Lưu ảnh 8 bước tiền xử lý trung gian")
    args = parser.parse_args()

    init_tesseract()
    src = Path(args.source)
    is_video = args.source.isdigit() or (src.is_file() and src.suffix.lower() not in IMAGE_EXTS)
    args.conf = args.conf if args.conf is not None else (0.30 if is_video else 0.466)
    args.imgsz = args.imgsz if args.imgsz is not None else (960 if is_video else 640)

    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(args.weights)
    # Khởi động nóng GPU 1 lần để tốc độ đo chính xác ngay từ ảnh đầu tiên
    model.predict(np.zeros((args.imgsz, args.imgsz, 3), dtype=np.uint8), conf=args.conf, imgsz=args.imgsz, device=device, verbose=False)

    if is_video:
        run_video(model, device, args.source, args)
    elif src.is_dir():
        run_images(model, device, sorted(p for p in src.iterdir() if p.suffix.lower() in IMAGE_EXTS), args)
    elif src.is_file():
        run_images(model, device, [src], args)
    else:
        raise FileNotFoundError(f"Không tìm thấy nguồn: {args.source}")


if __name__ == "__main__":
    main()
