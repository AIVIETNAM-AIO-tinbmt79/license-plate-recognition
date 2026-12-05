import os
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import cv2
import csv
import re
import math
import time
import numpy as np
from difflib import SequenceMatcher
from datetime import timedelta
from ultralytics import YOLO
from paddleocr import PaddleOCR

# ================= CẤU HÌNH =================
YOLO_ONNX_WEIGHTS = "experiments/yolo11n/01_weights/best.onnx"
VIDEO_SOURCE = "TEST.mp4"
OUTPUT_CSV = "plates_onnx_cpu.csv"

SAVE_CROPS_DIR = "plate_images_onnx"
SAVE_PREPROCESSED_DIR = os.path.join(SAVE_CROPS_DIR, "preprocessed")

CONF_THRESHOLD = 0.20
IMGSZ = 960
FRAME_STRIDE = 2          # Xử lý cách 1 frame để giữ tốc độ mượt trên CPU
PLAYBACK_DELAY_MS = 1     # Phím [SPACE] để Tạm dừng/Tiếp tục, [Q] để Thoát

# Vùng nhận diện bao phủ cả 2 làn đường
ROI_TOP_RATIO = 0.25
ROI_BOTTOM_RATIO = 0.995
ROI_RIGHT_RATIO = 1.0
MIN_PLATE_WIDTH = 40

# Hệ số suy giảm theo khoảng cách (chuẩn hóa theo chiều cao khung hình)
DISTANCE_DECAY_ALPHA = 1.2

os.makedirs(SAVE_CROPS_DIR, exist_ok=True)
os.makedirs(SAVE_PREPROCESSED_DIR, exist_ok=True)

# ================= KHỞI TẠO MODEL =================
print("Đang tải model ONNX trên CPU...")
detector = YOLO(YOLO_ONNX_WEIGHTS, task="detect")
ocr = PaddleOCR(use_angle_cls=False, lang='en', use_gpu=False, show_log=False)

# ================= NHÁNH 1: XỬ LÝ TĂNG NÉT TỰ NHIÊN =================
def enhance_natural_plate(plate_img):
    """Phóng to chuẩn 64px + Cân bằng sáng CLAHE + Khử nhiễu Bilateral + Tăng nét"""
    h, w = plate_img.shape[:2]
    target_h = 64
    scale = target_h / float(h)
    resized = cv2.resize(plate_img, (max(1, int(w * scale)), target_h), interpolation=cv2.INTER_CUBIC)

    lab = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    enhanced_bgr = cv2.cvtColor(cv2.merge((clahe.apply(l), a, b)), cv2.COLOR_LAB2BGR)

    denoised = cv2.bilateralFilter(enhanced_bgr, d=5, sigmaColor=35, sigmaSpace=35)
    gaussian = cv2.GaussianBlur(denoised, (0, 0), sigmaX=1.2)
    sharpened = cv2.addWeighted(denoised, 1.45, gaussian, -0.45, 0)
    return sharpened

# ================= NHÁNH 2: XÓA KHUNG VIỀN + CHỮ TRẮNG NỀN ĐEN + LOW-PASS =================
def preprocess_plate_image(plate_img):
    """
    1. Chuẩn hóa chiều cao 64px & cân bằng sáng CLAHE
    2. Phân ngưỡng thích nghi -> Chữ trắng nền đen
    3. Cắt biên & lọc thành phần liên thông theo hình học ký tự để xóa sạch khung viền
    4. Dùng Low-pass filter (Gaussian) nối liền các nét chữ bị đứt đoạn
    """
    h, w = plate_img.shape[:2]
    target_h = 64
    scale = target_h / float(h)
    resized = cv2.resize(plate_img, (max(1, int(w * scale)), target_h), interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

    # Cân bằng sáng cục bộ
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    norm_gray = clahe.apply(gray)

    # Phân ngưỡng thích nghi -> Chữ trắng nền đen
    binary = cv2.adaptiveThreshold(
        norm_gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, blockSize=19, C=8
    )
    if (np.count_nonzero(binary) / float(binary.size)) > 0.55:
        binary = cv2.bitwise_not(binary)

    # Xóa 3px sát mép ngoài cùng để ngắt kết nối giữa khung viền nhựa và chữ bên trong
    bh, bw = binary.shape
    binary[:3, :] = 0
    binary[bh-3:, :] = 0
    binary[:, :3] = 0
    binary[:, bw-3:] = 0

    # Lọc thành phần liên thông theo hình học ký tự chuẩn
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    clean_binary = np.zeros_like(binary)

    for i in range(1, num_labels):
        x, y, w_comp, h_comp, area = stats[i]

        # Loại bỏ mọi thành phần chạm sát vùng biên (khung viền biển số, ốc vít ở mép)
        touches_border = (x <= 3) or (y <= 3) or (x + w_comp >= bw - 3) or (y + h_comp >= bh - 3)

        # Kiểm tra kích thước hợp lệ của 1 ký tự
        valid_height = (bh * 0.35) <= h_comp <= (bh * 0.88)
        valid_width = (2 <= w_comp <= bw * 0.22)
        valid_area = area >= 30

        if not touches_border and valid_height and valid_width and valid_area:
            clean_binary[labels == i] = 255

    # Dùng Low-pass filter (Gaussian) nối liền các nét chữ bị đứt đoạn
    lowpass = cv2.GaussianBlur(clean_binary, (5, 5), sigmaX=1.05, sigmaY=1.05)
    _, connected_chars = cv2.threshold(lowpass, 110, 255, cv2.THRESH_BINARY)

    # Cắt gọn lại theo vùng chữ thực tế đã làm sạch và thêm viền đen chuẩn
    coords = cv2.findNonZero(connected_chars)
    if coords is not None:
        cx, cy, cw, ch = cv2.boundingRect(coords)
        connected_chars = connected_chars[cy:cy+ch, cx:cx+cw]

    padded_binary = cv2.copyMakeBorder(connected_chars, 8, 8, 10, 10, cv2.BORDER_CONSTANT, value=0)
    return cv2.cvtColor(padded_binary, cv2.COLOR_GRAY2BGR)

# ================= HÀM TÍNH ĐIỂM: CONF * (1 / e^dist) =================
def compute_plate_score(ocr_conf, bottom_dist_px, frame_height):
    norm_dist = max(0.0, bottom_dist_px / float(frame_height))
    distance_weight = 1.0 / math.exp(DISTANCE_DECAY_ALPHA * norm_dist)
    return ocr_conf * distance_weight

# ================= LÀM SẠCH CHUỖI BIỂN SỐ QUỐC TẾ =================
def clean_general_plate(raw_text):
    cleaned = re.sub(r'[^A-Z0-9]', '', raw_text.upper())
    if len(cleaned) < 5 or len(cleaned) > 9:
        return None
    if len(cleaned) == 7:
        return f"{cleaned[:4]} {cleaned[4:]}"
    return cleaned

# ================= XỬ LÝ ẢNH SONG SONG & ĐỌC OCR =================
def process_and_read_plate(plate_img):
    """Đọc cả 2 nhánh (Tự nhiên & Chữ trắng nền đen sạch viền) -> Chọn kết quả conf cao hơn"""
    h, w = plate_img.shape[:2]
    if h < 12 or w < MIN_PLATE_WIDTH:
        return "", 0.0, None

    # Cắt dải xanh cờ EU/UK ở 10% mép trái nếu có
    left_strip = plate_img[:, :max(1, int(w * 0.10))]
    hsv = cv2.cvtColor(left_strip, cv2.COLOR_BGR2HSV)
    blue_mask = cv2.inRange(hsv, np.array([95, 80, 50]), np.array([135, 255, 255]))
    crop_no_flag = plate_img[:, int(w * 0.08):] if (np.count_nonzero(blue_mask) / blue_mask.size) > 0.25 else plate_img

    # Nhánh 1: Ảnh tăng nét tự nhiên
    natural_crop = enhance_natural_plate(crop_no_flag)
    res_nat = ocr.ocr(natural_crop, det=False, rec=True, cls=False)
    txt_nat, conf_nat = (res_nat[0][0][0], float(res_nat[0][0][1])) if (res_nat and res_nat[0]) else ("", 0.0)

    # Nhánh 2: Ảnh chữ trắng nền đen sạch viền + Low-pass
    binary_crop = preprocess_plate_image(crop_no_flag)
    res_bin = ocr.ocr(binary_crop, det=False, rec=True, cls=False)
    txt_bin, conf_bin = (res_bin[0][0][0], float(res_bin[0][0][1])) if (res_bin and res_bin[0]) else ("", 0.0)

    valid_nat = clean_general_plate(txt_nat) is not None
    valid_bin = clean_general_plate(txt_bin) is not None

    if valid_bin and (not valid_nat or conf_bin > conf_nat + 0.02):
        return txt_bin, conf_bin, binary_crop
    return txt_nat, conf_nat, binary_crop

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
    t_start = time.perf_counter()

    print("Điều khiển: [SPACE] Tạm dừng/Tiếp tục | [Q] Thoát và lưu CSV")

    while True:
        if paused:
            key = cv2.waitKey(30) & 0xFF
            if key == ord(' '):
                paused = False
            elif key == ord('q'):
                break
            continue

        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1

        if frame_idx % FRAME_STRIDE != 0:
            continue
        processed_frames += 1

        still_active = []
        for car in active_cars:
            if (frame_idx - car["last_frame"]) > 25:
                if car["detected"]:
                    finished_cars.append(car)
            else:
                still_active.append(car)
        active_cars = still_active

        results = detector.predict(
            frame,
            imgsz=IMGSZ,
            conf=CONF_THRESHOLD,
            iou=0.45,
            device="cpu",
            verbose=False
        )

        cv2.rectangle(frame, (0, roi_y1), (roi_x2, roi_y2), (0, 255, 255), 2)

        res = results[0]
        if res.boxes is not None and len(res.boxes) > 0:
            boxes = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()

            for box, det_conf in zip(boxes, confs):
                x1, y1, x2, y2 = map(int, box)
                plate_w = x2 - x1
                plate_h = y2 - y1
                center_x = (x1 + x2) / 2
                center_y = (y1 + y2) / 2

                in_roi = (roi_y1 <= center_y <= roi_y2) and (center_x <= roi_x2) and (plate_w >= MIN_PLATE_WIDTH)
                if not in_roi:
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 165, 255), 1)
                    continue

                bottom_dist = height - y2
                is_clipped = (bottom_dist < 12) or (x1 < 12) or (x2 > width - 12)

                matched_car = None
                min_center_dist = 85.0
                for car in active_cars:
                    dist = np.hypot(car["cx"] - center_x, car["cy"] - center_y)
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
                        "time": ""
                    }
                    active_cars.append(matched_car)
                else:
                    matched_car["cx"] = center_x
                    matched_car["cy"] = center_y
                    matched_car["last_frame"] = frame_idx

                if matched_car["detected"] and (bottom_dist > matched_car["bottom_dist"]) and (matched_car["score"] >= 0.88):
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(frame, f"{matched_car['plate']} (S:{matched_car['score']:.2f})",
                                (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
                    continue

                pad_x = int(plate_w * 0.06)
                pad_y = int(plate_h * 0.08)
                cx1, cy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
                cx2, cy2 = min(width, x2 + pad_x), min(height, y2 + pad_y)

                plate_crop = frame[cy1:cy2, cx1:cx2]
                if plate_crop.size == 0:
                    continue

                raw_text, ocr_conf, clean_crop = process_and_read_plate(plate_crop)
                formatted_plate = clean_general_plate(raw_text)

                if formatted_plate and ocr_conf >= 0.70 and not is_clipped:
                    current_score = compute_plate_score(ocr_conf, bottom_dist, height)
                    seconds = frame_idx / fps
                    time_str = str(timedelta(seconds=seconds))[:10]

                    if not matched_car["detected"] or current_score > matched_car["score"]:
                        matched_car.update({
                            "detected": True,
                            "plate": formatted_plate,
                            "conf": ocr_conf,
                            "bottom_dist": bottom_dist,
                            "score": current_score,
                            "raw_crop": plate_crop.copy(),
                            "clean_crop": clean_crop.copy(),
                            "time": matched_car["time"] or time_str
                        })

                label = (
                    f"{matched_car['plate']} (S:{matched_car['score']:.2f})"
                    if matched_car["detected"]
                    else f"Det:{det_conf:.2f}"
                )
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)

        disp = cv2.resize(frame, (1280, int(height * (1280 / width)))) if width > 1280 else frame
        cv2.imshow("LPR - Dual Preprocessing + Exponential Score | SPACE: Pause | Q: Quit", disp)

        key = cv2.waitKey(PLAYBACK_DELAY_MS) & 0xFF
        if key == ord(' '):
            paused = True
        elif key == ord('q'):
            break

    for car in active_cars:
        if car["detected"]:
            finished_cars.append(car)

    cap.release()
    cv2.destroyAllWindows()

    total_time = time.perf_counter() - t_start
    avg_fps = processed_frames / total_time if total_time > 0 else 0

    final_unique = []
    finished_cars.sort(key=lambda x: x["score"], reverse=True)

    for car in finished_cars:
        s1 = car["plate"].replace(" ", "")
        is_duplicate = False
        for existing in final_unique:
            s2 = existing["plate"].replace(" ", "")
            if SequenceMatcher(None, s1, s2).ratio() >= 0.72:
                is_duplicate = True
                break
        if not is_duplicate:
            final_unique.append(car)

    final_unique.sort(key=lambda x: x["time"])

    for folder in [SAVE_CROPS_DIR, SAVE_PREPROCESSED_DIR]:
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
            "time": data["time"]
        })

    with open(OUTPUT_CSV, mode="w", newline="", encoding="utf-8") as f:
        fieldnames = ["image", "preprocessed_image", "information", "conf", "bottom_dist_px", "score", "time"]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    print(f"\n[HOÀN TẤT] Đã lưu {len(records)} xe duy nhất | Thời gian: {total_time:.2f}s | Tốc độ TB: {avg_fps:.1f} FPS")

if __name__ == "__main__":
    run_pipeline()