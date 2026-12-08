import os
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import csv
import math
import time
from datetime import timedelta
from difflib import SequenceMatcher

import cv2
import numpy as np
import onnxruntime as ort
from ultralytics import YOLO

from model_crnn import resize_and_pad_for_crnn
from preprocess_images import (
    find_two_line_split_y,
    rectify_plate_if_tilted,
    stitch_two_line_to_one,
)

# ================= CẤU HÌNH =================
YOLO_WEIGHTS = "experiments/yolo11n/01_weights/best.onnx"
CRNN_ONNX_WEIGHTS = "experiments/crnn/best_crnn.onnx"
CHARSET_PATH = "data_crnn_clean/charset.txt"

VIDEO_SOURCE = "TestVN.mp4"
OUTPUT_CSV = "plates_crnn_cpu.csv"

SAVE_CROPS_DIR = "plate_images_crnn"
SAVE_PREPROCESSED_DIR = os.path.join(SAVE_CROPS_DIR, "preprocessed")

CONF_THRESHOLD = 0.25
IMGSZ = 640
FRAME_STRIDE = 2          # Xử lý mỗi 2 frame để giữ tốc độ mượt trên CPU và bắt đủ frame rõ của xe máy
SHOW_PREVIEW = True       # Đặt False để tắt cửa sổ hiển thị (chạy nhanh hơn ~15%)
PLAYBACK_DELAY_MS = 1

# Kích thước đầu vào phải khớp với lúc huấn luyện trong train_crnn.py
CRNN_IMG_H = 32
CRNN_IMG_W = 192
MAX_VALLEY_RATIO = 0.72   # Khớp với ngưỡng kiểm định cắt 2 hàng trong preprocess_images.py

# Vùng nhận diện (ROI)
ROI_TOP_RATIO = 0.25
ROI_BOTTOM_RATIO = 0.995
ROI_RIGHT_RATIO = 1.0
MIN_PLATE_WIDTH = 38

# Hệ số suy giảm nhẹ theo khoảng cách (kết hợp độ nét Laplacian)
DISTANCE_DECAY_ALPHA = 0.55

os.makedirs(SAVE_CROPS_DIR, exist_ok=True)
os.makedirs(SAVE_PREPROCESSED_DIR, exist_ok=True)


# ================= KHỞI TẠO MODEL ONNX TRÊN CPU =================
class CRNNOnnxRecognizer:
    """Bộ nhận dạng biển số CRNN chạy batch siêu nhanh bằng ONNX Runtime trên CPU."""

    def __init__(self, onnx_path: str, charset_path: str, num_threads: int = 4):
        if not os.path.exists(onnx_path):
            raise FileNotFoundError(f"Không tìm thấy model CRNN ONNX: {onnx_path}")
        if not os.path.exists(charset_path):
            raise FileNotFoundError(f"Không tìm thấy bảng ký tự: {charset_path}")

        with open(charset_path, mode="r", encoding="utf-8") as f:
            self.charset = f.read().strip()

        self.blank_idx = 0
        self.idx_to_char = {i + 1: ch for i, ch in enumerate(self.charset)}

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = num_threads
        sess_opts.inter_op_num_threads = 2
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.session = ort.InferenceSession(
            onnx_path,
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def predict_batch(self, batch_tensors: np.ndarray):
        """
        Nhận mảng float32 shape (B, 1, 32, 192) -> chạy ONNX Runtime -> giải mã Greedy CTC.
        Trả về danh sách [(text, avg_confidence), ...].
        """
        logits = self.session.run([self.output_name], {self.input_name: batch_tensors})[0]  # (T, B, C)

        # Softmax ổn định số học bằng NumPy
        shifted = logits - np.max(logits, axis=2, keepdims=True)
        exp_vals = np.exp(shifted)
        probs = exp_vals / np.sum(exp_vals, axis=2, keepdims=True)

        max_indices = np.argmax(probs, axis=2).T   # (B, T)
        max_probs = np.max(probs, axis=2).T        # (B, T)

        results = []
        for idx_seq, prob_seq in zip(max_indices, max_probs):
            chars = []
            confs = []
            prev = self.blank_idx
            for idx, p in zip(idx_seq, prob_seq):
                if idx != self.blank_idx and idx != prev:
                    chars.append(self.idx_to_char.get(int(idx), ""))
                    confs.append(float(p))
                prev = idx
            text = "".join(chars)
            avg_conf = float(np.mean(confs)) if confs else 0.0
            results.append((text, avg_conf))
        return results


print("Đang tải YOLO11n & CRNN (ONNX Runtime) trên CPU...")
detector = YOLO(YOLO_WEIGHTS, task="detect")
crnn_engine = CRNNOnnxRecognizer(CRNN_ONNX_WEIGHTS, CHARSET_PATH, num_threads=4)


# ================= TIỀN XỬ LÝ ĐỒNG NHẤT 100% VỚI LÚC TRAIN =================
def prepare_plate_for_crnn(plate_crop: np.ndarray):
    """
    Áp dụng đúng chuỗi tiền xử lý của preprocess_images.py & model_crnn.py:
    1. Nắn phối cảnh phẳng (rectify_plate_if_tilted)
    2. Phân loại 1 hàng / 2 hàng trên ảnh đã nắn (ar < 2.2)
    3. Nếu là biển 2 hàng: kiểm định khe cắt Sobel (find_two_line_split_y) -> cắt & ghép ngang (stitch_two_line_to_one)
    4. Chuẩn hóa kích thước (1, 32, 192) giữ nguyên tỷ lệ khung hình + đệm phải
    Trả về (tensor_np, visual_clean_img) hoặc (None, None) nếu frame cắt không đạt chuẩn.
    """
    rectified = rectify_plate_if_tilted(plate_crop)
    h, w = rectified.shape[:2]
    if h < 12 or w < 30:
        return None, None

    ar = w / float(max(1, h))
    if ar < 0.75 or ar > 6.5:
        return None, None

    is_two_line = ar < 2.2
    if is_two_line:
        split_y, is_valid_split, _ = find_two_line_split_y(rectified, max_valley_ratio=MAX_VALLEY_RATIO)
        if not is_valid_split:
            return None, None
        stitched = stitch_two_line_to_one(rectified, split_y=split_y, target_h=48)
    else:
        stitched = rectified

    tensor_np = resize_and_pad_for_crnn(stitched, img_h=CRNN_IMG_H, img_w=CRNN_IMG_W)
    return tensor_np, stitched


# ================= ĐO ĐỘ NÉT, CHẤM ĐIỂM & BẦU CHỌN ĐA KHUNG HÌNH =================
def measure_plate_sharpness(plate_img: np.ndarray) -> float:
    gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return min(1.0, 0.65 + 0.35 * (lap_var / (lap_var + 900.0)))


def compute_plate_score(ocr_conf: float, bottom_dist_px: int, frame_height: int, sharpness_factor: float = 1.0) -> float:
    norm_dist = max(0.0, bottom_dist_px / float(frame_height))
    distance_weight = 1.0 / math.exp(DISTANCE_DECAY_ALPHA * norm_dist)
    return ocr_conf * distance_weight * sharpness_factor


def vote_consensus_plate(votes):
    """Tổng hợp bầu chọn từng ký tự theo trọng số điểm qua nhiều frame liên tiếp của cùng 1 xe."""
    if not votes:
        return ""
    length_weights = {}
    for plate_str, weight in votes:
        length_weights[len(plate_str)] = length_weights.get(len(plate_str), 0.0) + weight
    best_len = max(length_weights.items(), key=lambda x: x[1])[0]

    same_len_votes = [(p, w) for p, w in votes if len(p) == best_len]
    consensus_chars = []
    for idx in range(best_len):
        char_scores = {}
        for p, w in same_len_votes:
            ch = p[idx]
            char_scores[ch] = char_scores.get(ch, 0.0) + w
        consensus_chars.append(max(char_scores.items(), key=lambda x: x[1])[0])
    return "".join(consensus_chars)


# ================= CHẠY PIPELINE =================
def run_pipeline():
    cap = cv2.VideoCapture(VIDEO_SOURCE)
    if not cap.isOpened():
        print(f"Lỗi: Không thể mở video {VIDEO_SOURCE}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    roi_y1 = int(height * ROI_TOP_RATIO)
    roi_y2 = int(height * ROI_BOTTOM_RATIO)
    roi_x2 = int(width * ROI_RIGHT_RATIO)

    active_cars = []
    finished_cars = []

    frame_idx = 0
    processed_frames = 0
    paused = False

    t_yolo_acc = 0.0
    t_pre_acc = 0.0
    t_crnn_acc = 0.0
    t_start = time.perf_counter()

    print(f"Đang chạy CRNN CPU trên '{VIDEO_SOURCE}'... Điều khiển: [SPACE] Tạm dừng/Tiếp tục | [Q] Thoát và lưu CSV")

    while True:
        if paused:
            key = cv2.waitKey(30) & 0xFF
            if key == ord(" "):
                paused = False
            elif key == ord("q"):
                break
            continue

        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1

        if frame_idx % FRAME_STRIDE != 0:
            continue
        processed_frames += 1

        # Dọn các xe đã đi khỏi khung hình
        still_active = []
        for car in active_cars:
            if (frame_idx - car["last_frame"]) > 25:
                if car["detected"]:
                    finished_cars.append(car)
            else:
                still_active.append(car)
        active_cars = still_active

        # 1. Cắt ROI và chạy YOLO11n (ONNX)
        t0 = time.perf_counter()
        roi_frame = frame[roi_y1:roi_y2, 0:roi_x2]
        results = detector.predict(
            roi_frame,
            imgsz=IMGSZ,
            conf=CONF_THRESHOLD,
            iou=0.45,
            device="cpu",
            verbose=False,
        )
        t1 = time.perf_counter()
        t_yolo_acc += (t1 - t0)

        if SHOW_PREVIEW:
            cv2.rectangle(frame, (0, roi_y1), (roi_x2, roi_y2), (0, 255, 255), 2)

        crnn_tasks = []
        batch_tensors = []
        draw_items = []

        res = results[0]
        if res.boxes is not None and len(res.boxes) > 0:
            boxes = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()

            for box, det_conf in zip(boxes, confs):
                x1, y1, x2, y2 = map(int, box)
                y1 += roi_y1
                y2 += roi_y1

                plate_w = x2 - x1
                plate_h = y2 - y1
                if plate_h < 12 or plate_w < MIN_PLATE_WIDTH:
                    if SHOW_PREVIEW:
                        draw_items.append(((x1, y1, x2, y2), (0, 165, 255), 1, ""))
                    continue

                center_x = (x1 + x2) / 2.0
                center_y = (y1 + y2) / 2.0
                bottom_dist = height - y2
                is_clipped = (bottom_dist < 12) or (x1 < 12) or (x2 > width - 12)

                matched_car = None
                min_center_dist = 90.0
                for car in active_cars:
                    dist = math.hypot(car["cx"] - center_x, car["cy"] - center_y)
                    if dist < min_center_dist:
                        min_center_dist = dist
                        matched_car = car

                if matched_car is None:
                    matched_car = {
                        "cx": center_x,
                        "cy": center_y,
                        "last_frame": frame_idx,
                        "detected": False,
                        "plate": "",
                        "conf": 0.0,
                        "bottom_dist": 9999,
                        "score": 0.0,
                        "raw_crop": None,
                        "clean_crop": None,
                        "time": "",
                        "votes": [],
                    }
                    active_cars.append(matched_car)
                else:
                    matched_car["cx"] = center_x
                    matched_car["cy"] = center_y
                    matched_car["last_frame"] = frame_idx

                # Khóa sớm khi đã có >= 3 frame đồng thuận với điểm rất cao
                if matched_car["detected"] and len(matched_car["votes"]) >= 3 and matched_car["score"] >= 0.90:
                    if SHOW_PREVIEW:
                        draw_items.append(((x1, y1, x2, y2), (0, 255, 0), 2, f"{matched_car['plate']} (S:{matched_car['score']:.2f})"))
                    continue

                if not is_clipped:
                    pad_x = int(plate_w * 0.05)
                    pad_y = int(plate_h * 0.06)
                    cx1, cy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
                    cx2, cy2 = min(width, x2 + pad_x), min(height, y2 + pad_y)

                    plate_crop = frame[cy1:cy2, cx1:cx2]
                    if plate_crop.size > 0:
                        tensor_np, clean_crop = prepare_plate_for_crnn(plate_crop)
                        if tensor_np is not None:
                            batch_tensors.append(tensor_np)
                            crnn_tasks.append((matched_car, bottom_dist, plate_crop, clean_crop))

                if SHOW_PREVIEW:
                    draw_items.append(((x1, y1, x2, y2), (0, 255, 0), 2, matched_car))

        t2 = time.perf_counter()
        t_pre_acc += (t2 - t1)

        # 2. Chạy Batch CRNN (ONNX Runtime) cho toàn bộ biển số trong frame
        if batch_tensors:
            batch_arr = np.stack(batch_tensors, axis=0).astype(np.float32)  # (B, 1, 32, 192)
            preds = crnn_engine.predict_batch(batch_arr)

            for (matched_car, bottom_dist, plate_crop, clean_crop), (pred_text, ocr_conf) in zip(crnn_tasks, preds):
                if 6 <= len(pred_text) <= 10 and ocr_conf >= 0.70:
                    sharpness_factor = measure_plate_sharpness(plate_crop)
                    current_score = compute_plate_score(ocr_conf, bottom_dist, height, sharpness_factor)
                    seconds = frame_idx / fps
                    time_str = str(timedelta(seconds=seconds))[:10]

                    matched_car["votes"].append((pred_text, current_score))
                    consensus_plate = vote_consensus_plate(matched_car["votes"])

                    if not matched_car["detected"] or current_score > matched_car["score"]:
                        matched_car.update({
                            "detected": True,
                            "plate": consensus_plate,
                            "conf": ocr_conf,
                            "bottom_dist": bottom_dist,
                            "score": current_score,
                            "raw_crop": plate_crop.copy(),
                            "clean_crop": clean_crop.copy(),
                            "time": matched_car["time"] or time_str,
                        })
                    else:
                        matched_car["plate"] = consensus_plate

        t3 = time.perf_counter()
        t_crnn_acc += (t3 - t2)

        if processed_frames % 30 == 0:
            avg_yolo = (t_yolo_acc / processed_frames) * 1000
            avg_pre = (t_pre_acc / processed_frames) * 1000
            avg_crnn = (t_crnn_acc / processed_frames) * 1000
            cur_eff_fps = frame_idx / max(1e-6, time.perf_counter() - t_start)
            print(f"[Frame {frame_idx}] Tốc độ video: {cur_eff_fps:.1f} FPS | YOLO: {avg_yolo:.1f}ms | Pre: {avg_pre:.1f}ms | CRNN: {avg_crnn:.1f}ms")

        if SHOW_PREVIEW:
            for (x1, y1, x2, y2), color, thickness, info in draw_items:
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
                if isinstance(info, dict):
                    lbl = f"{info['plate']} (S:{info['score']:.2f})" if info["detected"] else "Reading..."
                    cv2.putText(frame, lbl, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
                elif info:
                    cv2.putText(frame, info, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)

            disp = cv2.resize(frame, (1280, int(height * (1280 / width)))) if width > 1280 else frame
            cv2.imshow("LPR CRNN ONNX + YOLO11n CPU | SPACE: Pause | Q: Quit", disp)

            key = cv2.waitKey(PLAYBACK_DELAY_MS) & 0xFF
            if key == ord(" "):
                paused = True
            elif key == ord("q"):
                break

    for car in active_cars:
        if car["detected"]:
            finished_cars.append(car)

    cap.release()
    if SHOW_PREVIEW:
        cv2.destroyAllWindows()

    total_time = time.perf_counter() - t_start
    effective_fps = frame_idx / max(1e-6, total_time)

    # Lọc trùng xe theo độ tương đồng chuỗi biển số
    final_unique = []
    finished_cars.sort(key=lambda x: x["score"], reverse=True)
    for car in finished_cars:
        s1 = car["plate"].replace(" ", "")
        is_duplicate = any(
            SequenceMatcher(None, s1, existing["plate"].replace(" ", "")).ratio() >= 0.72
            for existing in final_unique
        )
        if not is_duplicate:
            final_unique.append(car)

    final_unique.sort(key=lambda x: x["time"])

    for folder in (SAVE_CROPS_DIR, SAVE_PREPROCESSED_DIR):
        for item in os.listdir(folder):
            item_path = os.path.join(folder, item)
            if os.path.isfile(item_path):
                os.remove(item_path)

    records = []
    for idx, data in enumerate(final_unique, start=1):
        filename = f"{idx:02d}_{data['plate'].replace(' ', '_')}.jpg"
        raw_path = os.path.join(SAVE_CROPS_DIR, filename).replace("\\", "/")
        clean_path = os.path.join(SAVE_PREPROCESSED_DIR, filename).replace("\\", "/")

        cv2.imwrite(raw_path, data["raw_crop"])
        cv2.imwrite(clean_path, data["clean_crop"])

        records.append({
            "image": raw_path,
            "preprocessed_image": clean_path,
            "information": data["plate"],
            "conf": round(data["conf"], 4),
            "bottom_dist_px": data["bottom_dist"],
            "score": round(data["score"], 4),
            "time": data["time"],
        })

    with open(OUTPUT_CSV, mode="w", newline="", encoding="utf-8") as f:
        fieldnames = ["image", "preprocessed_image", "information", "conf", "bottom_dist_px", "score", "time"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    print(f"\n[HOÀN TẤT] Đã lưu {len(records)} xe duy nhất vào {OUTPUT_CSV} | Thời gian: {total_time:.2f}s | Tốc độ video: {effective_fps:.1f} FPS")


if __name__ == "__main__":
    run_pipeline()
