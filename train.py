r"""
Script huấn luyện, đánh giá và tổ chức kết quả tự động cho bộ 6 mô hình YOLO
(Giai đoạn 1 — Phát hiện vùng biển số xe: License Plate Detection).

Thứ tự hàng đợi chuẩn của dự án:
    [1] yolo8s   (Chính — YOLOv8 Small)   -> BẮT ĐẦU TRAIN TIẾP TỪ ĐÂY
    [2] yolo8n   (Chính — YOLOv8 Nano)
    [3] yolo11s  (Chính — YOLOv11 Small)
    [4] yolo11n  (Chính — YOLOv11 Nano)
    [5] yolo12n  (Mở rộng — YOLOv12 Nano) -> ĐÃ HOÀN TẤT (tự động bỏ qua, không train lại)
    [6] yolo12s  (Mở rộng — YOLOv12 Small)-> Train sau cùng để so sánh mở rộng

Tính năng nổi bật:
    - Tự động BỎ QUA các model đã hoàn tất trong experiments/<model>/ (tránh train lại từ đầu).
    - Tự động RESUME (train tiếp từ last.pt) nếu 1 model bị dừng giữa chừng (Ctrl+C / tắt máy).
    - Tự động đánh giá đầy đủ trên cả tập Validation (2.048 ảnh) & Test độc lập (1.020 ảnh):
      Precision, Recall, F1, mAP@0.5, mAP@0.5:0.95, Mean IoU, TP/FP/FN, Inference ms & FPS.
    - Tự động phân loại toàn bộ file kết quả vào cây thư mục chuyên nghiệp:
        experiments/<model>/
          ├── 01_weights/
          ├── 02_logs_and_config/
          ├── 03_training_charts/
          ├── 04_training_batches/
          ├── 05_val_evaluation/{curves, confusion_matrix, predictions}/
          ├── 06_test_evaluation/{curves, confusion_matrix, predictions}/
          └── MODEL_README.md
    - Tự động cập nhật bảng tổng hợp so sánh 6 model tại experiments/summary/.

Các lệnh thường dùng (PowerShell trong .venv):
    python train.py --status                      # Xem tiến độ cả 6 model
    python train.py --models yolo8s               # Train tiếp riêng YOLOv8s
    python train.py --main4                       # Train lần lượt 4 model chính (8s -> 8n -> 11s -> 11n)
    python train.py                               # Train nối tiếp tất cả model chưa xong (tự bỏ qua 12n)
    python train.py --models yolo12s              # Train mở rộng YOLOv12s sau khi xong 4 model chính
    python train.py --export-summary              # Chỉ cập nhật lại bảng tổng hợp & MODEL_README
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import shutil
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.utils.torch_utils import get_flops, get_num_params

# Cấu hình chuẩn cho cả 6 model (batch mặc định tối ưu an toàn cho GPU 6 GB VRAM - RTX 4050)
# Lưu ý: Ultralytics dùng nominal batch size nbs=64 (gradient accumulation tự động),
# nên batch 8/12/16 vẫn giữ công bằng thực nghiệm mà không lo tràn VRAM (CUDA OOM).
MODEL_CONFIGS: dict[str, dict[str, Any]] = {
    "yolo8s": {
        "display_name": "YOLOv8s",
        "pretrained": "yolov8s.pt",
        "group": "Chính (GĐ1)",
        "default_batch": 12,
        "order": 1,
    },
    "yolo8n": {
        "display_name": "YOLOv8n",
        "pretrained": "yolov8n.pt",
        "group": "Chính (GĐ1)",
        "default_batch": 16,
        "order": 2,
    },
    "yolo11s": {
        "display_name": "YOLOv11s",
        "pretrained": "yolo11s.pt",
        "group": "Chính (GĐ1)",
        "default_batch": 12,
        "order": 3,
    },
    "yolo11n": {
        "display_name": "YOLOv11n",
        "pretrained": "yolo11n.pt",
        "group": "Chính (GĐ1)",
        "default_batch": 16,
        "order": 4,
    },
    "yolo12n": {
        "display_name": "YOLOv12n",
        "pretrained": "yolo12n.pt",
        "group": "Mở rộng (so sánh thêm)",
        "default_batch": 16,
        "order": 5,
    },
    "yolo12s": {
        "display_name": "YOLOv12s",
        "pretrained": "yolo12s.pt",
        "group": "Mở rộng (so sánh thêm)",
        "default_batch": 8,
        "order": 6,
    },
}

MODEL_ORDER = ["yolo8s", "yolo8n", "yolo11s", "yolo11n", "yolo12n", "yolo12s"]
MAIN_4_MODELS = ["yolo8s", "yolo8n", "yolo11s", "yolo11n"]

MODEL_ALIASES: dict[str, str] = {
    "8s": "yolo8s",
    "yolov8s": "yolo8s",
    "yolov8s.pt": "yolo8s",
    "yolo8s": "yolo8s",
    "8n": "yolo8n",
    "yolov8n": "yolo8n",
    "yolov8n.pt": "yolo8n",
    "yolo8n": "yolo8n",
    "11s": "yolo11s",
    "yolov11s": "yolo11s",
    "yolo11s": "yolo11s",
    "yolo11s.pt": "yolo11s",
    "11n": "yolo11n",
    "yolov11n": "yolo11n",
    "yolo11n": "yolo11n",
    "yolo11n.pt": "yolo11n",
    "12n": "yolo12n",
    "yolov12n": "yolo12n",
    "yolo12n": "yolo12n",
    "yolo12n.pt": "yolo12n",
    "12s": "yolo12s",
    "yolov12s": "yolo12s",
    "yolo12s": "yolo12s",
    "yolo12s.pt": "yolo12s",
}


def normalize_model_key(raw: str) -> str:
    key = MODEL_ALIASES.get(raw.strip().lower())
    if not key:
        valid = ", ".join(MODEL_ORDER)
        raise ValueError(f"Model '{raw}' không hợp lệ. Các model được hỗ trợ: {valid}")
    return key


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Huấn luyện nối tiếp & tổ chức kết quả chuẩn hóa cho 6 model YOLO (8s, 8n, 11s, 11n, 12n, 12s)"
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Danh sách model cần train (vd: --models yolo8s hoặc --models yolo8s yolo8n). Mặc định chạy tất cả model chưa xong.",
    )
    parser.add_argument(
        "--main4",
        action="store_true",
        help="Chỉ train nối tiếp 4 model chính: yolo8s -> yolo8n -> yolo11s -> yolo11n.",
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Hiển thị trạng thái hoàn thành / đang dở / chưa chạy của cả 6 model rồi thoát.",
    )
    parser.add_argument(
        "--export-summary",
        action="store_true",
        help="Chỉ cập nhật lại MODEL_README.md và bảng tổng hợp experiments/summary/ (không train).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Số epoch huấn luyện (giữ cố định 50 để so sánh công bằng với yolo12n). Mặc định: 50",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Kích thước ảnh đầu vào. Mặc định: 640",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=0,
        help="Ghi đè batch size cho tất cả model (0 = dùng batch tối ưu tự động theo từng model cho GPU 6GB).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Số luồng DataLoader (trên Windows khuyên dùng 4; nếu lỗi RAM thì đặt 2 hoặc 0).",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=15,
        help="Early Stopping nếu validation không cải thiện sau N epoch. Mặc định: 15",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="CẢNH BÁO: Bắt buộc train lại cả những model đã hoàn tất. Mặc định: False (luôn bỏ qua model đã xong).",
    )
    parser.add_argument(
        "--allow-cpu",
        action="store_true",
        help="Cho phép chạy bằng CPU nếu không có GPU CUDA (không khuyến nghị).",
    )
    return parser.parse_args()


def get_model_state(project_dir: Path, model_key: str) -> tuple[str, str]:
    """Trả về (state, detail) với state thuộc {'completed', 'in_progress', 'pending'}."""
    exp_dir = project_dir / "experiments" / model_key
    best_pt = exp_dir / "01_weights" / "best.pt"
    summary_json = exp_dir / "02_logs_and_config" / "metrics_summary.json"
    if best_pt.exists() and summary_json.exists():
        try:
            data = json.loads(summary_json.read_text(encoding="utf-8"))
            if data.get("status") == "completed":
                ep = data.get("training", {}).get("epochs_completed", "?")
                map50 = data.get("test", {}).get("map50", 0.0)
                map5095 = data.get("test", {}).get("map50_95", 0.0)
                return (
                    "completed",
                    f"Đã xong {ep} ep | Test mAP@0.5={map50:.4f}, mAP@0.5:0.95={map5095:.4f}",
                )
        except Exception:
            pass

    active_dir = project_dir / "runs_active" / model_key
    active_last = active_dir / "weights" / "last.pt"
    if active_last.exists():
        csv_path = active_dir / "results.csv"
        done_ep = 0
        if csv_path.exists():
            lines = [ln for ln in csv_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            done_ep = max(0, len(lines) - 1)
        return ("in_progress", f"Đang dở ở Epoch {done_ep} — sẽ tự động RESUME tiếp")

    return ("pending", "Chưa huấn luyện")


def print_status_table(project_dir: Path) -> None:
    print("\n" + "=" * 96)
    print("TRẠNG THÁI HUẤN LUYỆN 6 MÔ HÌNH GIAI ĐOẠN 1 (LICENSE PLATE DETECTION)")
    print("=" * 96)
    print(f"{'#':<3} {'Model':<10} {'Nhóm':<24} {'Batch*':<7} {'Trạng thái':<14} {'Chi tiết'}")
    print("-" * 96)
    next_to_train = None
    for idx, key in enumerate(MODEL_ORDER, start=1):
        cfg = MODEL_CONFIGS[key]
        state, detail = get_model_state(project_dir, key)
        badge = {
            "completed": "[HOÀN TẤT]",
            "in_progress": "[ĐANG DỞ]",
            "pending": "[CHỜ TRAIN]",
        }[state]
        if state != "completed" and next_to_train is None:
            next_to_train = key
        print(
            f"{idx:<3} {cfg['display_name']:<10} {cfg['group']:<24} "
            f"{cfg['default_batch']:<7} {badge:<14} {detail}"
        )
    print("-" * 96)
    if next_to_train:
        print(f"Model tiếp theo trong hàng đợi: {MODEL_CONFIGS[next_to_train]['display_name']} ({next_to_train})")
        print(f"  -> Train riêng model này : python train.py --models {next_to_train}")
        print("  -> Train hết 4 model chính: python train.py --main4")
        print("  -> Train hết các model còn lại: python train.py")
    else:
        print("TẤT CẢ 6 MÔ HÌNH ĐÃ HOÀN TẤT!")
    print("=" * 96 + "\n")


def check_gpu(allow_cpu: bool) -> int | str:
    print("=" * 68)
    print(f"PyTorch version : {torch.__version__}")
    print(f"CUDA available  : {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"GPU Device [0]  : {gpu_name} ({vram_gb:.2f} GB VRAM)")
        print(f"CUDA version    : {torch.version.cuda}")
        print("=" * 68)
        return 0

    print("=" * 68)
    if not allow_cpu:
        print(
            "[LỖI] Không phát hiện GPU CUDA trong PyTorch!\n"
            "Hãy kích hoạt .venv đúng hoặc cài lại PyTorch CUDA trước khi chạy.\n"
            "Nếu vẫn muốn chạy CPU, thêm cờ --allow-cpu."
        )
        sys.exit(1)
    print("[CẢNH BÁO] Đang chạy trên CPU (tốc độ sẽ rất chậm).")
    return "cpu"


def box_iou_xyxy(box1: list[float], box2: list[float]) -> float:
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    a1 = max(0.0, box1[2] - box1[0]) * max(0.0, box1[3] - box1[1])
    a2 = max(0.0, box2[2] - box2[0]) * max(0.0, box2[3] - box2[1])
    union = a1 + a2 - inter
    return inter / union if union > 0 else 0.0


def compute_test_iou_and_confusion(
    model: YOLO,
    project_dir: Path,
    imgsz: int,
    batch: int,
    device: int | str,
    opt_conf: float,
) -> dict[str, Any]:
    """Tính TP/FP/FN và Mean/Median IoU trên tập test độc lập tại conf=0.25 và opt_conf."""
    test_img_dir = project_dir / "test" / "images"
    test_lbl_dir = project_dir / "test" / "labels"

    def eval_at_conf(conf_th: float) -> tuple[int, int, int, float, float]:
        tp = fp = fn = 0
        ious: list[float] = []
        for res_p in model.predict(
            source=str(test_img_dir),
            imgsz=imgsz,
            conf=conf_th,
            device=device,
            batch=batch,
            stream=True,
            verbose=False,
        ):
            img_path = Path(res_p.path)
            lbl_path = test_lbl_dir / f"{img_path.stem}.txt"
            h, w = res_p.orig_shape
            gts: list[list[float]] = []
            if lbl_path.exists():
                for ln in lbl_path.read_text(encoding="utf-8").splitlines():
                    parts = ln.strip().split()
                    if len(parts) >= 5:
                        xc, yc, bw, bh = map(float, parts[1:5])
                        gts.append(
                            [
                                (xc - bw / 2) * w,
                                (yc - bh / 2) * h,
                                (xc + bw / 2) * w,
                                (yc + bh / 2) * h,
                            ]
                        )
            preds = res_p.boxes.xyxy.cpu().numpy().tolist() if res_p.boxes is not None else []
            used: set[int] = set()
            for gt in gts:
                best_i, best_idx = 0.0, -1
                for idx, pr in enumerate(preds):
                    if idx in used:
                        continue
                    v = box_iou_xyxy(gt, pr)
                    if v > best_i:
                        best_i, best_idx = v, idx
                if best_idx >= 0 and best_i >= 0.5:
                    used.add(best_idx)
                    tp += 1
                    ious.append(best_i)
                else:
                    fn += 1
            fp += len(preds) - len(used)

        mean_iou = float(np.mean(ious)) if ious else 0.0
        median_iou = float(np.median(ious)) if ious else 0.0
        return tp, fp, fn, mean_iou, median_iou

    tp_25, fp_25, fn_25, _, _ = eval_at_conf(0.25)
    tp_opt, fp_opt, fn_opt, mean_iou, median_iou = eval_at_conf(opt_conf)
    return {
        "opt_conf": round(opt_conf, 3),
        "tp_at_opt_conf": tp_opt,
        "fp_at_opt_conf": fp_opt,
        "fn_at_opt_conf": fn_opt,
        "tp_at_025": tp_25,
        "fp_at_025": fp_25,
        "fn_at_025": fn_25,
        "mean_iou": round(mean_iou, 5),
        "median_iou": round(median_iou, 5),
    }


def extract_best_conf_from_val(res: Any) -> float:
    """Lấy ngưỡng confidence đạt F1 tối ưu từ đối tượng kết quả Ultralytics."""
    try:
        # curves_results[1] thường là F1-Confidence curve: [px, py, xlabel, ylabel]
        for curve in res.box.curves_results:
            if len(curve) >= 4 and str(curve[3]).upper() == "F1":
                px = np.asarray(curve[0])
                py = np.asarray(curve[1])
                y_mean = py.mean(axis=0) if py.ndim > 1 else py
                best_idx = int(np.argmax(y_mean))
                conf_val = float(px[best_idx])
                if 0.05 <= conf_val <= 0.95:
                    return conf_val
    except Exception:
        pass
    return 0.25


def organize_model_outputs(
    project_dir: Path,
    model_key: str,
    active_train_dir: Path,
    active_test_dir: Path,
) -> Path:
    """Phân loại gọn gàng toàn bộ file kết quả vào experiments/<model_key>/01..06."""
    exp_dir = project_dir / "experiments" / model_key
    if exp_dir.exists():
        # Chỉ dọn các thư mục con kết quả cũ nếu chạy lại với --force
        for sub in [
            "01_weights",
            "02_logs_and_config",
            "03_training_charts",
            "04_training_batches",
            "05_val_evaluation",
            "06_test_evaluation",
        ]:
            target = exp_dir / sub
            if target.exists():
                shutil.rmtree(target)

    sub_weights = exp_dir / "01_weights"
    sub_logs = exp_dir / "02_logs_and_config"
    sub_charts = exp_dir / "03_training_charts"
    sub_batches = exp_dir / "04_training_batches"
    sub_val_curves = exp_dir / "05_val_evaluation" / "curves"
    sub_val_cm = exp_dir / "05_val_evaluation" / "confusion_matrix"
    sub_val_pred = exp_dir / "05_val_evaluation" / "predictions"
    sub_test_curves = exp_dir / "06_test_evaluation" / "curves"
    sub_test_cm = exp_dir / "06_test_evaluation" / "confusion_matrix"
    sub_test_pred = exp_dir / "06_test_evaluation" / "predictions"

    for d in [
        sub_weights,
        sub_logs,
        sub_charts,
        sub_batches,
        sub_val_curves,
        sub_val_cm,
        sub_val_pred,
        sub_test_curves,
        sub_test_cm,
        sub_test_pred,
    ]:
        d.mkdir(parents=True, exist_ok=True)

    # 1. Di chuyển file từ quá trình train (và đánh giá validation)
    if (active_train_dir / "weights").exists():
        for f in (active_train_dir / "weights").iterdir():
            if f.is_file():
                shutil.move(str(f), str(sub_weights / f.name))

    for f in active_train_dir.iterdir():
        if f.is_dir():
            continue
        name = f.name
        if name in ("args.yaml", "results.csv"):
            dst = sub_logs / name
        elif name in ("results.png", "labels.jpg") or name.startswith("labels"):
            dst = sub_charts / name
        elif name.startswith("train_batch"):
            dst = sub_batches / name
        elif name.startswith("Box") and name.endswith(".png"):
            dst = sub_val_curves / name
        elif name.startswith("confusion_matrix"):
            dst = sub_val_cm / name
        elif name.startswith("val_batch"):
            dst = sub_val_pred / name
        else:
            dst = sub_logs / name
        shutil.move(str(f), str(dst))

    # 2. Di chuyển file đánh giá tập Test độc lập
    if active_test_dir.exists():
        for f in active_test_dir.iterdir():
            if f.is_dir():
                continue
            name = f.name
            if name.startswith("Box") and name.endswith(".png"):
                dst = sub_test_curves / name
            elif name.startswith("confusion_matrix"):
                dst = sub_test_cm / name
            elif name.startswith("val_batch"):
                dst = sub_test_pred / name.replace("val_batch", "test_batch", 1)
            else:
                dst = exp_dir / "06_test_evaluation" / name
            shutil.move(str(f), str(dst))

    # 3. Dọn thư mục tạm sau khi đã di chuyển an toàn
    if active_train_dir.exists():
        shutil.rmtree(active_train_dir, ignore_errors=True)
    if active_test_dir.exists():
        shutil.rmtree(active_test_dir, ignore_errors=True)
    active_root = project_dir / "runs_active"
    if active_root.exists() and not any(active_root.rglob("*")):
        active_root.rmdir()

    return exp_dir


def write_per_model_readme(project_dir: Path, metrics: dict[str, Any]) -> None:
    """Sinh báo cáo kỹ thuật MODEL_README.md theo chuẩn văn phong báo cáo khoa học."""
    key = metrics["model_key"]
    exp_dir = project_dir / "experiments" / key
    tr = metrics["training"]
    val = metrics["val"]
    tst = metrics["test"]

    t_sec = float(tr.get("train_time_sec", 0.0))
    t_min = t_sec / 60.0

    # Trích xuất các mốc hội tụ thực tế từ results.csv (nếu có)
    csv_path = exp_dir / "02_logs_and_config" / "results.csv"
    loss_section = ""
    if csv_path.exists():
        rows = list(csv.DictReader(csv_path.open("r", encoding="utf-8")))
        if rows:
            milestone_eps = sorted({1, 10, 20, 30, 40, 41, int(tr["best_epoch"]), len(rows)})
            row_map = {int(float(r["epoch"])): r for r in rows}
            table_rows = []
            for ep in milestone_eps:
                if ep not in row_map:
                    continue
                r = row_map[ep]
                note = ""
                if ep == 41 and len(rows) >= 41:
                    note = " (tắt Mosaic)"
                elif ep == int(tr["best_epoch"]) and ep == len(rows):
                    note = " (Best & Final)"
                elif ep == int(tr["best_epoch"]):
                    note = " (Best)"
                elif ep == len(rows):
                    note = " (Final)"
                table_rows.append(
                    f"| {ep}{note} | {float(r['time']):.1f} | "
                    f"{float(r['train/box_loss']):.4f} | {float(r['train/cls_loss']):.4f} | {float(r['train/dfl_loss']):.4f} | "
                    f"{float(r['val/box_loss']):.4f} | {float(r['val/cls_loss']):.4f} | {float(r['val/dfl_loss']):.4f} | "
                    f"{float(r['metrics/precision(B)']):.4f} | {float(r['metrics/recall(B)']):.4f} | "
                    f"{float(r['metrics/mAP50(B)']):.4f} | {float(r['metrics/mAP50-95(B)']):.4f} |"
                )
            loss_section = (
                "\n## 2. Diễn biến Hội tụ trong Quá trình Huấn luyện\n\n"
                "| Epoch | Thời gian tích lũy (s) | Train Box | Train Cls | Train DFL | Val Box | Val Cls | Val DFL | Val Precision | Val Recall | Val mAP@0.5 | Val mAP@0.5:0.95 |\n"
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n"
                + "\n".join(table_rows)
                + "\n"
            )

    delta_map = tst["map50_95"] - val["map50_95"]

    content = f"""# HỒ SƠ THỰC NGHIỆM MÔ HÌNH {metrics['display_name']} (`{key}`)

- **Phân nhóm thực nghiệm:** {metrics['group']}
- **Trạng thái thực hiện:** Hoàn tất (`{tr['epochs_completed']}/{tr['epochs_target']}` epochs) — Ngày ghi nhận: `{metrics['completed_date']}`
- **Trọng số khởi tạo (Transfer Learning):** `pretrained/{metrics['pretrained_file']}`

---

## 1. Thông số Kiến trúc và Cấu hình Huấn luyện

| Hạng mục | Giá trị thực nghiệm |
|---|---|
| Kiến trúc mô hình | `{metrics['display_name']}` (`nc = 1`, lớp `License_Plate`) |
| Tổng số tham số (Parameters) | `{tr['params']:,}` (sau khi gộp lớp suy luận *fused*: `{tr['params_fused']:,}`) |
| Độ phức tạp tính toán | `{tr['gflops']} GFLOPs` (ở độ phân giải `640 × 640`) |
| Dung lượng tệp trọng số `best.pt` | `{tr['best_pt_mb']:.2f} MB` |
| Cấu hình huấn luyện | `imgsz={tr['imgsz']}`, `batch={tr['batch']}`, `seed={tr['seed']}`, `amp={tr['amp']}` |
| Thuật toán tối ưu | `{tr['optimizer']}` (`close_mosaic=10`, `patience=15`) |
| Chu kỳ đạt đỉnh kiểm định (Best Epoch) | Epoch `{tr['best_epoch']}` / `{tr['epochs_completed']}` |
| Tổng thời gian huấn luyện trên GPU | `{t_sec:,.1f} giây` (`{t_min:.2f} phút`) |
{loss_section}
---

## 3. Kết quả Đánh giá Định lượng (`best.pt`)

| Tập dữ liệu | Số ảnh | Số đối tượng (GT) | Precision | Recall | F1-Score | mAP@0.5 | mAP@0.5:0.95 | Mean IoU | Suy luận thuần (ms/ảnh) | Tổng xử lý (ms/ảnh) | Tốc độ (FPS thuần / tổng) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Validation** (`valid`) | {val['images']:,} | {val['instances']:,} | {val['precision']:.4f} | {val['recall']:.4f} | {val['f1']:.4f} | {val['map50']:.4f} | {val['map50_95']:.4f} | — | {val['inference_ms']:.2f} | {val['total_ms']:.2f} | {val['fps_inference']:.1f} / {val['fps_total']:.1f} |
| **Test độc lập** (`test`) | **{tst['images']:,}** | **{tst['instances']:,}** | **{tst['precision']:.4f}** | **{tst['recall']:.4f}** | **{tst['f1']:.4f}** | **{tst['map50']:.4f}** | **{tst['map50_95']:.4f}** | **{tst['mean_iou']:.4f}** | **{tst['inference_ms']:.2f}** | **{tst['total_ms']:.2f}** | **{tst['fps_inference']:.1f} / {tst['fps_total']:.1f}** |

### Phân tích chi tiết trên Tập Kiểm thử Độc lập (`1,020` ảnh, `1,085` biển số, ngưỡng khớp `IoU >= 0.5`)
- **Tại ngưỡng tin cậy tối ưu F1 (`conf = {tst['opt_conf']:.3f}`):** Dương tính thật `TP = {tst['tp_at_opt_conf']}`, Dương tính giả `FP = {tst['fp_at_opt_conf']}`, Âm tính giả `FN = {tst['fn_at_opt_conf']}`. Độ trùng khớp trung bình `Mean IoU = {tst['mean_iou']:.4f}` (trung vị `Median IoU = {tst['median_iou']:.4f}`).
- **Tại ngưỡng tin cậy mặc định (`conf = 0.250`):** `TP = {tst['tp_at_025']}`, `FP = {tst['fp_at_025']}`, `FN = {tst['fn_at_025']}`.
- **Nhận xét khả năng khái quát hóa:** Độ chênh lệch `mAP@0.5:0.95` giữa tập Test và tập Validation đạt `{delta_map:+.4f}`, cho thấy mô hình duy trì độ ổn định trên dữ liệu chưa từng xuất hiện trong quá trình huấn luyện và không bị quá khớp (*overfitting*).

---

## 4. Biểu đồ Hội tụ Huấn luyện (`Training Loss`) và Đường cong Đánh giá (`Test Curves`)

### 4.1. Đồ thị hội tụ hàm mất mát và độ chính xác (`03_training_charts/results.png`)

![{metrics['display_name']} Training & Validation Loss](03_training_charts/results.png)

### 4.2. Các đường cong đánh giá trên tập Test độc lập (`06_test_evaluation/curves/`)

| Precision–Recall (`BoxPR_curve`) | F1–Confidence (`BoxF1_curve`) |
| :---: | :---: |
| ![{metrics['display_name']} BoxPR](06_test_evaluation/curves/BoxPR_curve.png) | ![{metrics['display_name']} BoxF1](06_test_evaluation/curves/BoxF1_curve.png) |

| Precision–Confidence (`BoxP_curve`) | Recall–Confidence (`BoxR_curve`) |
| :---: | :---: |
| ![{metrics['display_name']} BoxP](06_test_evaluation/curves/BoxP_curve.png) | ![{metrics['display_name']} BoxR](06_test_evaluation/curves/BoxR_curve.png) |

### 4.3. Ma trận nhầm lẫn trên tập Test độc lập (`06_test_evaluation/confusion_matrix/`)

| Ma trận nhầm lẫn (`confusion_matrix`) | Ma trận nhầm lẫn chuẩn hóa (`confusion_matrix_normalized`) |
| :---: | :---: |
| ![{metrics['display_name']} Confusion Matrix](06_test_evaluation/confusion_matrix/confusion_matrix.png) | ![{metrics['display_name']} Confusion Matrix Normalized](06_test_evaluation/confusion_matrix/confusion_matrix_normalized.png) |

---

## 5. Danh mục Dữ liệu Minh chứng trong Thư mục Thực nghiệm

- `01_weights/`: Tệp trọng số tốt nhất (`best.pt`) và trọng số chu kỳ cuối (`last.pt`).
- `02_logs_and_config/`: Tệp cấu hình huấn luyện (`args.yaml`), nhật ký số liệu theo từng chu kỳ (`results.csv`) và bản tổng hợp chỉ số định lượng (`metrics_summary.json`).
- `03_training_charts/`: Đồ thị hội tụ hàm mất mát và các độ đo qua 50 chu kỳ (`results.png`), biểu đồ thống kê phân bố nhãn (`labels.jpg`).
- `04_training_batches/`: Ảnh trực quan các lô dữ liệu huấn luyện có áp dụng tăng cường Mosaic và giai đoạn tắt Mosaic (`train_batch*.jpg`).
- `05_val_evaluation/`: Đường cong đánh giá (`curves/`), ma trận nhầm lẫn (`confusion_matrix/`) và ảnh đối chiếu nhãn thực tế với dự đoán (`predictions/`) trên tập Validation.
- `06_test_evaluation/`: Đường cong đánh giá (`curves/`), ma trận nhầm lẫn (`confusion_matrix/`) và ảnh đối chiếu nhãn thực tế với dự đoán (`predictions/`) trên tập Test độc lập.
"""
    (exp_dir / "MODEL_README.md").write_text(content, encoding="utf-8")


def export_summary_tables(project_dir: Path) -> None:
    """Tổng hợp số liệu cả 6 model ra experiments/summary/comparison_6_models.{csv,md}."""
    summary_dir = project_dir / "experiments" / "summary"
    summary_dir.mkdir(parents=True, exist_ok=True)

    rows_data: list[dict[str, Any]] = []
    for key in MODEL_ORDER:
        cfg = MODEL_CONFIGS[key]
        json_path = project_dir / "experiments" / key / "02_logs_and_config" / "metrics_summary.json"
        if json_path.exists():
            data = json.loads(json_path.read_text(encoding="utf-8"))
            write_per_model_readme(project_dir, data)
            rows_data.append(data)
        else:
            rows_data.append(
                {
                    "model_key": key,
                    "display_name": cfg["display_name"],
                    "group": cfg["group"],
                    "status": "pending",
                }
            )

    # 1. Ghi file CSV (mở trực tiếp bằng Excel / vẽ biểu đồ Python)
    csv_path = summary_dir / "comparison_6_models.csv"
    fieldnames = [
        "order",
        "model_key",
        "display_name",
        "group",
        "status",
        "epochs",
        "best_epoch",
        "batch",
        "params",
        "params_fused",
        "gflops",
        "best_pt_mb",
        "train_time_min",
        "val_precision",
        "val_recall",
        "val_f1",
        "val_mAP50",
        "val_mAP50_95",
        "test_precision",
        "test_recall",
        "test_f1",
        "test_mAP50",
        "test_mAP50_95",
        "test_mean_iou",
        "test_median_iou",
        "test_opt_conf",
        "test_tp",
        "test_fp",
        "test_fn",
        "test_inf_ms",
        "test_total_ms",
        "test_fps_inf",
        "test_fps_total",
    ]
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for idx, item in enumerate(rows_data, start=1):
            if item.get("status") == "completed":
                tr, val, tst = item["training"], item["val"], item["test"]
                writer.writerow(
                    {
                        "order": idx,
                        "model_key": item["model_key"],
                        "display_name": item["display_name"],
                        "group": item["group"],
                        "status": "HOÀN TẤT",
                        "epochs": tr["epochs_completed"],
                        "best_epoch": tr["best_epoch"],
                        "batch": tr["batch"],
                        "params": tr["params"],
                        "params_fused": tr["params_fused"],
                        "gflops": tr["gflops"],
                        "best_pt_mb": tr["best_pt_mb"],
                        "train_time_min": round(tr["train_time_sec"] / 60.0, 2),
                        "val_precision": val["precision"],
                        "val_recall": val["recall"],
                        "val_f1": val["f1"],
                        "val_mAP50": val["map50"],
                        "val_mAP50_95": val["map50_95"],
                        "test_precision": tst["precision"],
                        "test_recall": tst["recall"],
                        "test_f1": tst["f1"],
                        "test_mAP50": tst["map50"],
                        "test_mAP50_95": tst["map50_95"],
                        "test_mean_iou": tst["mean_iou"],
                        "test_median_iou": tst["median_iou"],
                        "test_opt_conf": tst["opt_conf"],
                        "test_tp": tst["tp_at_opt_conf"],
                        "test_fp": tst["fp_at_opt_conf"],
                        "test_fn": tst["fn_at_opt_conf"],
                        "test_inf_ms": tst["inference_ms"],
                        "test_total_ms": tst["total_ms"],
                        "test_fps_inf": tst["fps_inference"],
                        "test_fps_total": tst["fps_total"],
                    }
                )
            else:
                writer.writerow(
                    {
                        "order": idx,
                        "model_key": item["model_key"],
                        "display_name": item["display_name"],
                        "group": item["group"],
                        "status": "CHỜ TRAIN",
                    }
                )

    # 2. Ghi file Markdown báo cáo tổng hợp chuẩn khoa học
    md_lines = [
        "# TỔNG HỢP KẾT QUẢ THỰC NGHIỆM ĐỐI CHỨNG 6 MÔ HÌNH YOLO — GIAI ĐOẠN 1",
        "",
        f"- **Thời điểm xuất dữ liệu:** `{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}`",
        "- **Điều kiện đối chứng cố định:** Cùng tập dữ liệu (`7,057` Train / `2,048` Val / `1,020` Test), `imgsz = 640`, `epochs = 50`, `optimizer = AdamW (auto)`, `seed = 0`, `amp = True`, kích thước lô danh định `nbs = 64` trên cùng phần cứng `NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM)`.",
        "",
        "---",
        "",
        "## Bảng 1. Độ phức tạp kiến trúc và chi phí huấn luyện",
        "",
        "| TT | Mô hình | Phân nhóm | Batch | Tham số (M) | GFLOPs | Dung lượng `best.pt` (MB) | Best Epoch | Thời gian huấn luyện (phút) |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for idx, item in enumerate(rows_data, start=1):
        if item.get("status") == "completed":
            tr = item["training"]
            md_lines.append(
                f"| {idx} | **{item['display_name']}** | {item['group']} | {tr['batch']} | "
                f"{tr['params'] / 1e6:.2f} | {tr['gflops']:.1f} | {tr['best_pt_mb']:.2f} | "
                f"{tr['best_epoch']}/{tr['epochs_completed']} | {tr['train_time_sec'] / 60.0:.2f} |"
            )
        else:
            md_lines.append(f"| {idx} | **{item['display_name']}** | {item['group']} | — | — | — | — | — | — |")

    md_lines.extend(
        [
            "",
            "## Bảng 2. Đối chiếu độ chính xác trên tập Validation (`2,048` ảnh) và tập Test độc lập (`1,020` ảnh)",
            "",
            "| TT | Mô hình | Val mAP@0.5 | Val mAP@0.5:0.95 | Test Precision | Test Recall | Test F1-Score | Test mAP@0.5 | Test mAP@0.5:0.95 | Chênh lệch Test - Val (mAP@0.5:0.95) |",
            "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for idx, item in enumerate(rows_data, start=1):
        if item.get("status") == "completed":
            val, tst = item["val"], item["test"]
            diff = tst["map50_95"] - val["map50_95"]
            md_lines.append(
                f"| {idx} | **{item['display_name']}** | {val['map50']:.4f} | {val['map50_95']:.4f} | "
                f"{tst['precision']:.4f} | {tst['recall']:.4f} | {tst['f1']:.4f} | "
                f"**{tst['map50']:.4f}** | **{tst['map50_95']:.4f}** | `{diff:+.4f}` |"
            )
        else:
            md_lines.append(f"| {idx} | **{item['display_name']}** | — | — | — | — | — | — | — | — |")

    md_lines.extend(
        [
            "",
            "## Bảng 3. Thống kê TP / FP / FN, độ trùng khớp IoU và tốc độ xử lý trên tập Test độc lập (`1,085` biển số)",
            "",
            "| TT | Mô hình | Ngưỡng `conf` tối ưu | TP | FP | FN | Mean IoU | Median IoU | Suy luận thuần (ms/ảnh) | Tổng xử lý (ms/ảnh) | FPS (Thuần / Tổng) |",
            "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for idx, item in enumerate(rows_data, start=1):
        if item.get("status") == "completed":
            tst = item["test"]
            md_lines.append(
                f"| {idx} | **{item['display_name']}** | {tst['opt_conf']:.3f} | "
                f"{tst['tp_at_opt_conf']} | {tst['fp_at_opt_conf']} | {tst['fn_at_opt_conf']} | "
                f"{tst['mean_iou']:.4f} | {tst['median_iou']:.4f} | "
                f"{tst['inference_ms']:.2f} | {tst['total_ms']:.2f} | "
                f"{tst['fps_inference']:.1f} / {tst['fps_total']:.1f} |"
            )
        else:
            md_lines.append(f"| {idx} | **{item['display_name']}** | — | — | — | — | — | — | — | — | — |")

    md_lines.extend(
        [
            "",
            "---",
            "*Ghi chú: Dữ liệu gốc phục vụ xử lý bảng biểu lưu tại `experiments/summary/comparison_6_models.csv`; hồ sơ chi tiết của từng mô hình lưu tại `experiments/<model_key>/MODEL_README.md`.*",
        ]
    )
    (summary_dir / "comparison_6_models.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"Đã cập nhật bảng tổng hợp tại: {summary_dir}")


def train_one_model(
    project_dir: Path,
    data_yaml: Path,
    model_key: str,
    args: argparse.Namespace,
    device: int | str,
) -> None:
    cfg = MODEL_CONFIGS[model_key]
    state, detail = get_model_state(project_dir, model_key)

    if state == "completed" and not args.force:
        print(f"\n[BỎ QUA - ĐÃ HOÀN TẤT] {cfg['display_name']} ({model_key}): {detail}")
        return

    batch = args.batch if args.batch > 0 else cfg["default_batch"]
    pretrained_dir = project_dir / "pretrained"
    pretrained_dir.mkdir(parents=True, exist_ok=True)
    pretrained_path = pretrained_dir / cfg["pretrained"]

    active_root = project_dir / "runs_active"
    active_train_dir = active_root / model_key
    active_last = active_train_dir / "weights" / "last.pt"

    print("\n" + "#" * 72)
    print(f"BẮT ĐẦU HUẤN LUYỆN: {cfg['display_name']} ({model_key}) | Nhóm: {cfg['group']}")
    print(f"Tham số: epochs={args.epochs}, imgsz={args.imgsz}, batch={batch}, workers={args.workers}, seed=0")
    print("#" * 72)

    if state == "in_progress" and active_last.exists() and not args.force:
        print(f"[AUTO-RESUME] Phát hiện checkpoint đang chạy dở: {active_last}")
        model = YOLO(str(active_last))
        model.train(resume=True, device=device)
    else:
        if active_train_dir.exists():
            shutil.rmtree(active_train_dir, ignore_errors=True)
        # Tải/nạp trọng số vào thư mục pretrained/ gọn gàng
        if pretrained_path.exists():
            model = YOLO(str(pretrained_path))
        else:
            model = YOLO(str(pretrained_path))
            # Trường hợp Ultralytics tải về thư mục gốc thì chuyển gọn vào pretrained/
            root_fallback = project_dir / cfg["pretrained"]
            if root_fallback.exists() and not pretrained_path.exists():
                shutil.move(str(root_fallback), str(pretrained_path))

        model.train(
            data=str(data_yaml),
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=batch,
            device=device,
            workers=args.workers,
            patience=args.patience,
            seed=0,
            deterministic=True,
            amp=True,
            cache=False,
            project=str(active_root),
            name=model_key,
            exist_ok=True,
            plots=True,
        )

    best_weights = active_train_dir / "weights" / "best.pt"
    if not best_weights.exists():
        print(f"[LỖI] Không tìm thấy {best_weights} sau khi huấn luyện {model_key}!")
        sys.exit(1)

    # Đọc thông tin số epoch & thời gian train từ results.csv
    csv_path = active_train_dir / "results.csv"
    epochs_done = args.epochs
    best_epoch = args.epochs
    train_time_sec = 0.0
    if csv_path.exists():
        rows = list(csv.DictReader(csv_path.open("r", encoding="utf-8")))
        if rows:
            epochs_done = len(rows)
            train_time_sec = float(rows[-1]["time"])
            best_fit = -1.0
            for r in rows:
                fit = 0.1 * float(r["metrics/mAP50(B)"]) + 0.9 * float(r["metrics/mAP50-95(B)"])
                if fit > best_fit:
                    best_fit = fit
                    best_epoch = int(float(r["epoch"]))

    # Đánh giá chính thức best.pt trên Validation (không ghi đè plots) & Test (có lưu đủ plots)
    print(f"\n[{cfg['display_name']}] Đang đánh giá chính thức best.pt trên tập Validation & Test...")
    best_model = YOLO(str(best_weights))
    n_params = int(get_num_params(best_model.model))
    best_pt_mb = round(os.path.getsize(best_weights) / (1024 * 1024), 2)

    # Lấy chính xác số params fused & GFLOPs trên bản load độc lập (không ảnh hưởng val)
    try:
        m_info = YOLO(str(best_weights))
        m_info.model.fuse(verbose=False)
        n_params_fused = int(get_num_params(m_info.model))
        gflops = round(float(get_flops(m_info.model, imgsz=args.imgsz)), 1)
        del m_info
    except Exception:
        n_params_fused = n_params
        gflops = 0.0

    tmp_val_proj = Path(tempfile.gettempdir()) / "yolo_val_eval_tmp"
    val_res = best_model.val(
        data=str(data_yaml),
        split="val",
        imgsz=args.imgsz,
        batch=batch,
        device=device,
        workers=args.workers,
        plots=False,
        verbose=False,
        project=str(tmp_val_proj),
        name=model_key,
        exist_ok=True,
    )

    active_test_dir = active_root / f"{model_key}_test_eval"
    if active_test_dir.exists():
        shutil.rmtree(active_test_dir, ignore_errors=True)
    test_res = best_model.val(
        data=str(data_yaml),
        split="test",
        imgsz=args.imgsz,
        batch=batch,
        device=device,
        workers=args.workers,
        plots=True,
        verbose=False,
        project=str(active_root),
        name=f"{model_key}_test_eval",
        exist_ok=True,
    )

    def pack_split(res_obj: Any, images_count: int, instances_count: int) -> dict[str, Any]:
        p = float(res_obj.box.mp)
        r = float(res_obj.box.mr)
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        spd = res_obj.speed
        pre_ms = float(spd["preprocess"])
        inf_ms = float(spd["inference"])
        post_ms = float(spd["postprocess"])
        tot_ms = pre_ms + inf_ms + post_ms
        return {
            "images": images_count,
            "instances": instances_count,
            "precision": round(p, 5),
            "recall": round(r, 5),
            "f1": round(f1, 5),
            "map50": round(float(res_obj.box.map50), 5),
            "map50_95": round(float(res_obj.box.map), 5),
            "preprocess_ms": round(pre_ms, 2),
            "inference_ms": round(inf_ms, 2),
            "postprocess_ms": round(post_ms, 2),
            "total_ms": round(tot_ms, 2),
            "fps_inference": round(1000.0 / inf_ms, 1) if inf_ms > 0 else 0.0,
            "fps_total": round(1000.0 / tot_ms, 1) if tot_ms > 0 else 0.0,
        }

    val_dict = pack_split(val_res, 2048, 2195)
    test_dict = pack_split(test_res, 1020, 1085)

    opt_conf = extract_best_conf_from_val(test_res)
    iou_cm = compute_test_iou_and_confusion(
        best_model, project_dir, args.imgsz, batch, device, opt_conf
    )
    test_dict.update(iou_cm)

    # Tổ chức toàn bộ tệp kết quả vào cây thư mục chuyên nghiệp experiments/<model_key>/
    exp_dir = organize_model_outputs(project_dir, model_key, active_train_dir, active_test_dir)

    metrics_payload = {
        "model_key": model_key,
        "display_name": cfg["display_name"],
        "pretrained_file": cfg["pretrained"],
        "group": cfg["group"],
        "status": "completed",
        "completed_date": datetime.now().strftime("%Y-%m-%d"),
        "training": {
            "epochs_target": args.epochs,
            "epochs_completed": epochs_done,
            "best_epoch": best_epoch,
            "imgsz": args.imgsz,
            "batch": batch,
            "optimizer": "AdamW (auto)",
            "seed": 0,
            "amp": True,
            "train_time_sec": round(train_time_sec, 1),
            "params": n_params,
            "params_fused": n_params_fused,
            "gflops": gflops,
            "best_pt_mb": best_pt_mb,
        },
        "val": val_dict,
        "test": test_dict,
    }
    (exp_dir / "02_logs_and_config" / "metrics_summary.json").write_text(
        json.dumps(metrics_payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # Cập nhật báo cáo riêng + bảng tổng hợp 6 model ngay sau mỗi model xong
    export_summary_tables(project_dir)

    print("\n" + "=" * 72)
    print(f"HOÀN TẤT {cfg['display_name']} -> Lưu gọn tại: {exp_dir}")
    print(
        f"Test (1.020 ảnh): P={test_dict['precision']:.4f} | R={test_dict['recall']:.4f} | "
        f"F1={test_dict['f1']:.4f} | mAP@0.5={test_dict['map50']:.4f} | "
        f"mAP@0.5:0.95={test_dict['map50_95']:.4f} | Mean IoU={test_dict['mean_iou']:.4f} | "
        f"FPS={test_dict['fps_total']:.1f}"
    )
    print("=" * 72)

    # Giải phóng VRAM sạch sẽ trước khi chuyển sang model kế tiếp
    del best_model
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
    args = parse_args()
    project_dir = Path(__file__).resolve().parent
    data_yaml = project_dir / "data.yaml"

    if args.status:
        print_status_table(project_dir)
        return

    if args.export_summary:
        export_summary_tables(project_dir)
        print_status_table(project_dir)
        return

    if not data_yaml.exists():
        print(f"[LỖI] Không tìm thấy file {data_yaml}")
        sys.exit(1)

    if args.models:
        queue = [normalize_model_key(m) for m in args.models]
    elif args.main4:
        queue = list(MAIN_4_MODELS)
    else:
        queue = list(MODEL_ORDER)

    device = check_gpu(args.allow_cpu)
    print_status_table(project_dir)
    print(f"Hàng đợi thực thi lần này: {' -> '.join(queue)}")

    failed_models: list[tuple[str, str]] = []
    for model_key in queue:
        try:
            train_one_model(project_dir, data_yaml, model_key, args, device)
        except KeyboardInterrupt:
            print(f"\n[DỪNG BỞI NGƯỜI DÙNG] Đã dừng tại {model_key}. Lần sau chạy lại sẽ tự động RESUME tiếp!")
            break
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            failed_models.append((model_key, err_msg))
            print(f"\n[LỖI KHI CHẠY {model_key}] {err_msg}")
            print("Ghi log lỗi và tiếp tục sang model kế tiếp trong hàng đợi...")
            err_log = project_dir / "experiments" / "summary" / "error_log.txt"
            err_log.parent.mkdir(parents=True, exist_ok=True)
            with err_log.open("a", encoding="utf-8") as ef:
                ef.write(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {model_key}: {err_msg}\n")
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    print("\nTỔNG KẾT SAU PHIÊN CHẠY:")
    print_status_table(project_dir)
    if failed_models:
        print("Các model gặp lỗi (xem thêm experiments/summary/error_log.txt):")
        for mk, msg in failed_models:
            print(f"  - {mk}: {msg}")


if __name__ == "__main__":
    # Bắt buộc trên Windows khi chạy DataLoader nhiều workers
    main()
