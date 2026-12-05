import cv2
import csv
import re
import os
import time
import torch
from datetime import timedelta
from ultralytics import YOLO
from paddleocr import PaddleOCR

# ================= CẤU HÌNH =================
YOLO_WEIGHTS = "experiments/yolo11n/01_weights/best.pt"
VIDEO_SOURCE = "TEST.mp4"
OUTPUT_CSV = "plates.csv"
SAVE_CROPS_DIR = "plate_images"

CONF_THRESHOLD = 0.18     # Hạ thấp ngưỡng để bắt cả biển số bị sát mép dưới như KR09 EUF
IMGSZ = 960               # Giữ 960 để giữ chi tiết cả biển số lớn ở đáy và nhỏ ở trên

# Khoanh vùng bắt tập trung ở 35% dưới cùng của màn hình
ROI_TOP_RATIO = 0.62      # Vạch vàng trên hạ thấp xuống vùng gần camera
ROI_BOTTOM_RATIO = 0.995  # Vạch vàng dưới sát mép đáy khung hình
MIN_PLATE_WIDTH = 60      # Chiều rộng tối thiểu (px)

os.makedirs(SAVE_CROPS_DIR, exist_ok=True)

# ================= KHỞI TẠO MODEL =================
has_gpu = torch.cuda.is_available()
yolo_device = 0 if has_gpu else "cpu"
print(f"Đang chạy trên {'GPU - ' + torch.cuda.get_device_name(0) if has_gpu else 'CPU'}...")

detector = YOLO(YOLO_WEIGHTS)
try:
    ocr = PaddleOCR(use_angle_cls=False, lang='en', use_gpu=has_gpu, show_log=False)
except Exception:
    ocr = PaddleOCR(use_angle_cls=False, lang='en', use_gpu=False, show_log=False)

def clean_plate_text(raw_text):
    cleaned = re.sub(r'[^A-Z0-9]', '', raw_text.upper())
    if len(cleaned) < 6 or len(cleaned) > 8:
        return None
    if len(cleaned) == 7:
        return f"{cleaned[:4]} {cleaned[4:]}"
    return cleaned

def read_plate_fast(plate_img):
    h, w = plate_img.shape[:2]
    if h < 12 or w < MIN_PLATE_WIDTH:
        return "", 0.0

    scale = 48.0 / h
    resized = cv2.resize(plate_img, (int(w * scale), 48), interpolation=cv2.INTER_CUBIC)

    res = ocr.ocr(resized, det=False, rec=True, cls=False)
    if res and res[0]:
        text, conf = res[0][0]
        return text, float(conf)
    return "", 0.0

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

    best_plates = {}
    frame_idx = 0
    t_start = time.perf_counter()

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1

        # Dùng predict() trực tiếp thay cho track() để không bị ByteTrack lọc mất box ở sát mép dưới
        results = detector.predict(
            frame,
            imgsz=IMGSZ,
            conf=CONF_THRESHOLD,
            iou=0.45,
            device=yolo_device,
            half=has_gpu,
            verbose=False
        )

        # Vẽ 2 vạch vàng giới hạn vùng cận cảnh sát đáy
        cv2.line(frame, (0, roi_y1), (width, roi_y1), (0, 255, 255), 2)
        cv2.line(frame, (0, roi_y2), (width, roi_y2), (0, 255, 255), 2)

        res = results[0]
        if res.boxes is not None and len(res.boxes) > 0:
            boxes = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()

            for box, det_conf in zip(boxes, confs):
                x1, y1, x2, y2 = map(int, box)
                plate_w = x2 - x1
                plate_h = y2 - y1
                center_y = (y1 + y2) / 2

                # Kiểm tra biển số nằm trong dải từ vạch vàng trên xuống sát đáy màn hình
                in_roi = (roi_y1 <= center_y <= roi_y2) and (plate_w >= MIN_PLATE_WIDTH)

                if not in_roi:
                    # Vẽ khung cam nhạt cho các xe ngoài vùng ROI để kiểm tra khả năng detect của YOLO
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 165, 255), 1)
                    continue

                # Padding rộng 10% để lấy trọn viền chữ khi biển ở gần
                pad_x = int(plate_w * 0.10)
                pad_y = int(plate_h * 0.12)
                cx1, cy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
                cx2, cy2 = min(width, x2 + pad_x), min(height, y2 + pad_y)

                plate_crop = frame[cy1:cy2, cx1:cx2]
                if plate_crop.size == 0:
                    continue

                raw_text, ocr_conf = read_plate_fast(plate_crop)
                formatted_plate = clean_plate_text(raw_text)

                if formatted_plate and ocr_conf >= 0.70:
                    seconds = frame_idx / fps
                    time_str = str(timedelta(seconds=seconds))[:10]

                    if formatted_plate not in best_plates:
                        best_plates[formatted_plate] = {
                            "conf": ocr_conf,
                            "crop": plate_crop.copy(),
                            "time": time_str
                        }
                    elif ocr_conf > best_plates[formatted_plate]["conf"]:
                        best_plates[formatted_plate]["conf"] = ocr_conf
                        best_plates[formatted_plate]["crop"] = plate_crop.copy()

                label = f"{formatted_plate} ({ocr_conf:.2f})" if (formatted_plate and ocr_conf >= 0.70) else f"Det:{det_conf:.2f}"
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(frame, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        disp = cv2.resize(frame, (1280, int(height * (1280 / width)))) if width > 1280 else frame
        cv2.imshow("LPR - Bottom Zone Detect", disp)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

    total_time = time.perf_counter() - t_start
    avg_fps = frame_idx / total_time if total_time > 0 else 0

    for old_file in os.listdir(SAVE_CROPS_DIR):
        os.remove(os.path.join(SAVE_CROPS_DIR, old_file))

    sorted_items = sorted(best_plates.items(), key=lambda x: x[1]["time"])
    records = []
    for idx, (plate_text, data) in enumerate(sorted_items, start=1):
        crop_path = os.path.join(SAVE_CROPS_DIR, f"{idx:02d}_{plate_text.replace(' ', '_')}.jpg").replace("\\", "/")
        cv2.imwrite(crop_path, data["crop"])
        records.append({
            "image": crop_path,
            "information": plate_text,
            "conf": round(data["conf"], 4),
            "time": data["time"]
        })

    with open(OUTPUT_CSV, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["image", "information", "conf", "time"])
        writer.writeheader()
        writer.writerows(records)

    print(f"\nHoàn tất! Đã lưu {len(records)} biển số | Thời gian: {total_time:.2f}s | Tốc độ TB: {avg_fps:.1f} FPS")

if __name__ == "__main__":
    run_pipeline()