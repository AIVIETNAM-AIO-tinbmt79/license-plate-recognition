"""
Đánh giá định lượng nhánh Tesseract OCR trên tập kiểm thử có nhãn ground_truth.csv.
Chỉ in bảng số liệu (Exact Match, Char Acc, CER, FPS) và xuất 1 file CSV — không tự sửa file tài liệu.

Cách chạy:
    # 1. Tạo file nhãn mẫu ground_truth.csv từ thư mục ảnh:
    .\\.venv\\Scripts\\python.exe stage2_tesseract/evaluate.py --init-gt

    # 2. Chạy đánh giá Stage F (hoặc thêm --ablation để chạy đủ 6 cấu hình A -> F):
    .\\.venv\\Scripts\\python.exe stage2_tesseract/evaluate.py --ablation
"""

import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from ocr_tesseract import init_tesseract, normalize_alnum, recognize_plate
from preprocess import crop_roi, preprocess_plate

STAGE2_DIR = Path(__file__).resolve().parent
DEFAULT_WEIGHTS = STAGE2_DIR.parent / "experiments" / "yolo11n" / "01_weights" / "best.pt"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def levenshtein(a: str, b: str) -> int:
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, n + 1):
            cur = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (0 if a[i - 1] == b[j - 1] else 1))
            prev = cur
    return dp[n]


def init_gt_csv(img_dir: Path, gt_csv: Path) -> None:
    imgs = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    gt_csv.parent.mkdir(parents=True, exist_ok=True)
    with gt_csv.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["filename", "plate_text", "plate_type"])
        w.writeheader()
        for p in imgs:
            w.writerow({"filename": p.name, "plate_text": "", "plate_type": "auto"})
    print(f"Da tao file mau ({len(imgs)} anh): {gt_csv}")


def eval_stage(model: YOLO, device, img_dir: Path, rows: list[dict], stage: str) -> tuple[dict, list[dict]]:
    exact = ed_sum = ch_sum = 0
    total_ms = 0.0
    details = []

    for r in rows:
        gt = normalize_alnum(r["plate_text"])
        img = cv2.imread(str(img_dir / r["filename"]))
        if img is None or not gt:
            continue
        t0 = time.perf_counter()
        res = model.predict(img, conf=0.466, imgsz=640, device=device, verbose=False)[0]
        pred, conf = "", 0.0
        if res.boxes is not None and len(res.boxes) > 0:
            best_i = int(np.argmax(res.boxes.conf.cpu().numpy()))
            bbox = res.boxes.xyxy[best_i].cpu().numpy().tolist()
            prep = preprocess_plate(crop_roi(img, bbox, 0.0 if stage == "A" else 0.03), stage=stage)
            ocr = recognize_plate(prep["ocr_input"], prep["is_two_line"], apply_vn_regex=(stage == "F"))
            pred, conf = ocr["text"], ocr["conf"]

        ms = (time.perf_counter() - t0) * 1000.0
        ed = levenshtein(gt, pred)
        exact += int(ed == 0)
        ed_sum += ed
        ch_sum += len(gt)
        total_ms += ms
        details.append({"filename": r["filename"], "gt": gt, "pred": pred, "edit_dist": ed, "conf": round(conf, 3), "ms": round(ms, 1)})

    n = max(1, len(details))
    cer = 100.0 * ed_sum / max(1, ch_sum)
    summary = {
        "stage": stage,
        "n": len(details),
        "exact_pct": 100.0 * exact / n,
        "exact_cnt": exact,
        "char_acc_pct": max(0.0, 100.0 - cer),
        "cer_pct": cer,
        "avg_ms": total_ms / n,
        "fps": 1000.0 / max(1.0, total_ms / n),
    }
    return summary, details


def main() -> None:
    parser = argparse.ArgumentParser(description="Đánh giá nhánh Tesseract OCR (Exact Match, CER, FPS)")
    parser.add_argument("--images-dir", default=str(STAGE2_DIR / "data" / "test_images"))
    parser.add_argument("--gt", default=str(STAGE2_DIR / "data" / "ground_truth.csv"))
    parser.add_argument("--init-gt", action="store_true", help="Tạo file ground_truth.csv mẫu")
    parser.add_argument("--ablation", action="store_true", help="Chạy đủ 6 cấu hình Ablation Study (A -> F)")
    args = parser.parse_args()

    img_dir, gt_csv = Path(args.images_dir), Path(args.gt)
    if args.init_gt:
        init_gt_csv(img_dir, gt_csv)
        return
    if not gt_csv.is_file():
        raise FileNotFoundError(f"Chưa có {gt_csv}. Chạy --init-gt trước rồi điền cột plate_text.")

    with gt_csv.open("r", encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r.get("plate_text", "").strip()]
    if not rows:
        raise ValueError("Chưa có dòng nào được điền plate_text trong ground_truth.csv.")

    init_tesseract()
    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(str(DEFAULT_WEIGHTS))
    model.predict(np.zeros((640, 640, 3), dtype=np.uint8), conf=0.466, imgsz=640, device=device, verbose=False)

    stages = ["A", "B", "C", "D", "E", "F"] if args.ablation else ["F"]
    print(f"\n{'Stage':<7} | {'Exact Match':<16} | {'Char Acc':<10} | {'CER':<8} | {'Avg ms':<8} | {'FPS':<6}")
    print("-" * 70)

    final_details = []
    for st in stages:
        s, det = eval_stage(model, device, img_dir, rows, st)
        print(
            f"  {s['stage']:<5} | {s['exact_cnt']:>2}/{s['n']:<2} ({s['exact_pct']:5.1f}%)   "
            f"| {s['char_acc_pct']:6.2f}%   | {s['cer_pct']:5.2f}%  | {s['avg_ms']:6.1f}ms | {s['fps']:5.1f}"
        )
        if st == "F":
            final_details = det

    out_csv = STAGE2_DIR / "outputs" / "eval_details.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["filename", "gt", "pred", "edit_dist", "conf", "ms"])
        w.writeheader()
        w.writerows(final_details)
    print(f"\nDa luu chi tiet tung anh tai: {out_csv}")


if __name__ == "__main__":
    main()
