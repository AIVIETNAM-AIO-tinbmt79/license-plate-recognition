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
from rapidocr_onnxruntime import RapidOCR

# ================= CẤU HÌNH =================
# Khuyên dùng thư mục OpenVINO ("experiments/yolo11n/01_weights/best_openvino_model") để đạt FPS cao nhất trên CPU
# Nếu chưa export OpenVINO, bạn vẫn giữ nguyên đường dẫn file .onnx cũ bình thường
YOLO_WEIGHTS = "experiments/yolo11n/01_weights/best.onnx"
VIDEO_SOURCE = "TestVN.mp4"
OUTPUT_CSV = "plates_fast_cpu.csv"

SAVE_CROPS_DIR = "plate_images_fast"
SAVE_PREPROCESSED_DIR = os.path.join(SAVE_CROPS_DIR, "preprocessed")

CONF_THRESHOLD = 0.25
IMGSZ = 640               # Giữ nguyên kích thước 640 theo yêu cầu
FRAME_STRIDE = 3          # Xử lý mỗi 3 frame
SHOW_PREVIEW = True       # Đặt False nếu muốn tắt cửa sổ hiển thị để chạy nhanh hơn ~15%
PLAYBACK_DELAY_MS = 1

# Vùng nhận diện bao phủ cả 2 làn đường
ROI_TOP_RATIO = 0.25
ROI_BOTTOM_RATIO = 0.995
ROI_RIGHT_RATIO = 1.0
MIN_PLATE_WIDTH = 38

# Hệ số suy giảm nhẹ theo khoảng cách (kết hợp độ nét Laplacian)
DISTANCE_DECAY_ALPHA = 0.55

os.makedirs(SAVE_CROPS_DIR, exist_ok=True)
os.makedirs(SAVE_PREPROCESSED_DIR, exist_ok=True)

# ================= KHỞI TẠO MODEL =================
print("Đang tải YOLO & RapidOCR (ONNX Runtime) trên CPU...")
detector = YOLO(YOLO_WEIGHTS, task="detect")

# Tắt hoàn toàn Detection và Classification của RapidOCR, chỉ giữ lại bộ Recognition siêu nhẹ
ocr_engine = RapidOCR(
    use_det=False,
    use_cls=False,
    use_rec=True,
    intra_op_num_threads=4,
    inter_op_num_threads=2
)

# ================= TIỀN XỬ LÝ ẢNH NHẸ & NHANH CHO CPU =================
def _order_quad_points(pts):
    """Sắp xếp 4 đỉnh tứ giác theo thứ tự: Top-Left, Top-Right, Bottom-Right, Bottom-Left."""
    idx = np.argsort(pts[:, 1])
    top2 = pts[idx[:2]]
    bot2 = pts[idx[2:]]
    tl, tr = top2[np.argsort(top2[:, 0])]
    bl, br = bot2[np.argsort(bot2[:, 0])]
    return np.array([tl, tr, br, bl], dtype=np.float32)

def rectify_and_enhance_plate(plate_img, is_two_line):
    """Nắn thẳng góc nghiêng phối cảnh + Cân bằng sáng cục bộ CLAHE."""
    h, w = plate_img.shape[:2]
    gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask_eroded = cv2.erode(mask, np.ones((3, 3), dtype=np.uint8), iterations=1)

    out_w = 220 if is_two_line else 280
    out_h = 160 if is_two_line else 72
    warped = None

    for cur_mask in (mask_eroded, mask):
        contours, _ = cv2.findContours(cur_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best_cnt = None
        best_area = 0.0
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 0.22 * w * h:
                continue
            if cv2.pointPolygonTest(cnt, (w * 0.5, h * 0.5), False) < 0:
                continue
            if area > best_area:
                best_area = area
                best_cnt = cnt

        if best_cnt is not None and best_area < 0.94 * w * h:
            rect = cv2.minAreaRect(best_cnt)
            quad = _order_quad_points(cv2.boxPoints(rect))
            rw = float(np.linalg.norm(quad[1] - quad[0]))
            rh = float(np.linalg.norm(quad[3] - quad[0]))
            tilt_deg = abs(math.degrees(math.atan2(quad[1][1] - quad[0][1], max(1e-3, quad[1][0] - quad[0][0]))))
            ar = rw / max(1.0, rh)

            if tilt_deg <= 20.0 and ((is_two_line and 0.95 <= ar <= 2.35) or (not is_two_line and ar >= 2.0)):
                center = np.mean(quad, axis=0, keepdims=True)
                scale_xy = np.array([[0.98, 1.00]], dtype=np.float32) if cur_mask is mask_eroded else np.array([[0.95, 0.97]], dtype=np.float32)
                quad_in = center + (quad - center) * scale_xy
                dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], dtype=np.float32)
                M = cv2.getPerspectiveTransform(quad_in.astype(np.float32), dst)
                warped = cv2.warpPerspective(
                    plate_img, M, (out_w, out_h),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE
                )
                break

    if warped is None:
        warped = cv2.resize(plate_img, (out_w, out_h), interpolation=cv2.INTER_LINEAR)

    lab = cv2.cvtColor(warped, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    l_enhanced = clahe.apply(l)
    return cv2.cvtColor(cv2.merge((l_enhanced, a, b)), cv2.COLOR_LAB2BGR)

def strip_blue_banner_if_needed(img_bgr):
    """Cắt bỏ dải xanh dương (biển EU/UK) ở 10% mép trái nếu có."""
    pw = img_bgr.shape[1]
    split_x = max(1, int(pw * 0.10))
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    blue_mask = cv2.inRange(hsv, np.array([95, 80, 50]), np.array([135, 255, 255]))
    left_blue_ratio = np.count_nonzero(blue_mask[:, :split_x]) / max(1, blue_mask[:, :split_x].size)
    body_blue_ratio = np.count_nonzero(blue_mask[:, split_x:]) / max(1, blue_mask[:, split_x:].size)

    if left_blue_ratio > 0.25 and body_blue_ratio < 0.15:
        return img_bgr[:, int(pw * 0.08):]
    return img_bgr

def split_two_rows_sobel(img_bgr):
    """Tách biển 2 hàng thành 2 ảnh riêng biệt dựa vào khe hở mật độ biên dọc Sobel."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    sobel_x = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    proj_y = np.mean(sobel_x[:, int(w * 0.06):int(w * 0.94)], axis=1)
    proj_smooth = cv2.GaussianBlur(proj_y.reshape(-1, 1), (1, 9), 0).ravel()

    y_start, y_end = int(h * 0.36), int(h * 0.64)
    split_y = y_start + int(np.argmin(proj_smooth[y_start:y_end]))

    bg_color = tuple(int(v) for v in np.percentile(img_bgr.reshape(-1, 3), 80, axis=0))
    top_img = cv2.copyMakeBorder(img_bgr[:min(h, split_y + 4), :], 8, 8, 12, 12, cv2.BORDER_CONSTANT, value=bg_color)
    bot_img = cv2.copyMakeBorder(img_bgr[max(0, split_y - 4):, :], 8, 8, 12, 12, cv2.BORDER_CONSTANT, value=bg_color)
    return top_img, bot_img

# ================= ĐO ĐỘ NÉT & TÍNH ĐIỂM =================
def measure_plate_sharpness(plate_img):
    gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return min(1.0, 0.65 + 0.35 * (lap_var / (lap_var + 900.0)))

def compute_plate_score(ocr_conf, bottom_dist_px, frame_height, sharpness_factor=1.0):
    norm_dist = max(0.0, bottom_dist_px / float(frame_height))
    distance_weight = 1.0 / math.exp(DISTANCE_DECAY_ALPHA * norm_dist)
    return ocr_conf * distance_weight * sharpness_factor

# ================= LÀM SẠCH & BẦU CHỌN BIỂN SỐ =================
def clean_general_plate(raw_text, is_two_line=False):
    if not raw_text:
        return None

    lines = [re.sub(r'[^A-Z0-9]', '', line.upper()) for line in raw_text.splitlines()]
    lines = [line for line in lines if line]
    if not lines:
        return None

    if len(lines) >= 2:
        top_row = lines[0]
        bottom_row = "".join(lines[1:])
        total_len = len(top_row) + len(bottom_row)
        if 2 <= len(top_row) <= 6 and 2 <= len(bottom_row) <= 6 and 5 <= total_len <= 10:
            return f"{top_row} {bottom_row}"
        return None

    cleaned = lines[0]
    if is_two_line and len(cleaned) < 6:
        return None

    if len(cleaned) < 5 or len(cleaned) > 10:
        return None

    if len(cleaned) == 7:
        return f"{cleaned[:4]} {cleaned[4:]}"
    return cleaned

def vote_consensus_plate(votes):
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

    # Biến đo thời gian chi tiết từng khâu (ms)
    t_yolo_acc = 0.0
    t_pre_acc = 0.0
    t_ocr_acc = 0.0
    t_start = time.perf_counter()

    print("Đang chạy... Điều khiển: [SPACE] Tạm dừng/Tiếp tục | [Q] Thoát và lưu CSV")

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

        # Dọn dẹp xe đã rời khỏi khung hình
        still_active = []
        for car in active_cars:
            if (frame_idx - car["last_frame"]) > 25:
                if car["detected"]:
                    finished_cars.append(car)
            else:
                still_active.append(car)
        active_cars = still_active

        # 1. Cắt ROI và chạy YOLO11n với IMGSZ = 640
        t0 = time.perf_counter()
        roi_frame = frame[roi_y1:roi_y2, 0:roi_x2]
        results = detector.predict(
            roi_frame,
            imgsz=IMGSZ,
            conf=CONF_THRESHOLD,
            iou=0.45,
            device="cpu",
            verbose=False
        )
        t1 = time.perf_counter()
        t_yolo_acc += (t1 - t0)

        if SHOW_PREVIEW:
            cv2.rectangle(frame, (0, roi_y1), (roi_x2, roi_y2), (0, 255, 255), 2)

        ocr_tasks = []
        batch_images = []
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
                        "votes": []
                    }
                    active_cars.append(matched_car)
                else:
                    matched_car["cx"] = center_x
                    matched_car["cy"] = center_y
                    matched_car["last_frame"] = frame_idx

                # Khóa sớm nếu đã đồng thuận >= 2 frame với điểm số cao
                if matched_car["detected"] and len(matched_car["votes"]) >= 2 and matched_car["score"] >= 0.88:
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
                        is_two_line = (plate_w / float(max(1, plate_h))) < 2.25
                        clean_crop = rectify_and_enhance_plate(plate_crop, is_two_line)
                        ocr_input = strip_blue_banner_if_needed(clean_crop)

                        if is_two_line:
                            top_img, bot_img = split_two_rows_sobel(ocr_input)
                            start_idx = len(batch_images)
                            batch_images.extend([top_img, bot_img])
                            ocr_tasks.append((matched_car, True, start_idx, bottom_dist, plate_crop, clean_crop))
                        else:
                            start_idx = len(batch_images)
                            batch_images.append(ocr_input)
                            ocr_tasks.append((matched_car, False, start_idx, bottom_dist, plate_crop, clean_crop))

                if SHOW_PREVIEW:
                    draw_items.append(((x1, y1, x2, y2), (0, 255, 0), 2, matched_car))

        t2 = time.perf_counter()
        t_pre_acc += (t2 - t1)

        # 2. Chạy RapidOCR Recognition siêu nhanh bằng ONNX Runtime
        if batch_images:
            # Gọi trực tiếp bộ text_rec của RapidOCR để chạy batch toàn bộ ảnh trong frame
            rec_results, _ = ocr_engine.text_rec(batch_images)

            for matched_car, is_two_line, idx, bottom_dist, plate_crop, clean_crop in ocr_tasks:
                if is_two_line:
                    top_txt, top_c = rec_results[idx]
                    bot_txt, bot_c = rec_results[idx + 1]
                    formatted_plate = clean_general_plate(f"{top_txt}\n{bot_txt}", is_two_line=True)
                    c1 = len(re.sub(r'[^A-Z0-9]', '', top_txt))
                    c2 = len(re.sub(r'[^A-Z0-9]', '', bot_txt))
                    ocr_conf = (float(top_c) * max(1, c1) + float(bot_c) * max(1, c2)) / max(1, c1 + c2)
                else:
                    txt, c = rec_results[idx]
                    formatted_plate = clean_general_plate(txt, is_two_line=False)
                    ocr_conf = float(c)

                if formatted_plate and ocr_conf >= 0.65:
                    sharpness_factor = measure_plate_sharpness(plate_crop)
                    current_score = compute_plate_score(ocr_conf, bottom_dist, height, sharpness_factor)
                    seconds = frame_idx / fps
                    time_str = str(timedelta(seconds=seconds))[:10]

                    matched_car["votes"].append((formatted_plate, current_score))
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
                            "time": matched_car["time"] or time_str
                        })
                    else:
                        matched_car["plate"] = consensus_plate

        t3 = time.perf_counter()
        t_ocr_acc += (t3 - t2)

        # In thông số đo tốc độ mỗi 30 frame xử lý để theo dõi điểm nghẽn
        if processed_frames % 30 == 0:
            avg_yolo = (t_yolo_acc / processed_frames) * 1000
            avg_pre = (t_pre_acc / processed_frames) * 1000
            avg_ocr = (t_ocr_acc / processed_frames) * 1000
            cur_eff_fps = frame_idx / (time.perf_counter() - t_start)
            print(f"[Frame {frame_idx}] Tốc độ video: {cur_eff_fps:.1f} FPS | YOLO: {avg_yolo:.1f}ms | Pre: {avg_pre:.1f}ms | RapidOCR: {avg_ocr:.1f}ms")

        if SHOW_PREVIEW:
            for (x1, y1, x2, y2), color, thickness, info in draw_items:
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
                if isinstance(info, dict):
                    lbl = f"{info['plate']} (S:{info['score']:.2f})" if info["detected"] else "Reading..."
                    cv2.putText(frame, lbl, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
                elif info:
                    cv2.putText(frame, info, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)

            disp = cv2.resize(frame, (1280, int(height * (1280 / width)))) if width > 1280 else frame
            cv2.imshow("LPR RapidOCR + YOLO640 | SPACE: Pause | Q: Quit", disp)

            key = cv2.waitKey(PLAYBACK_DELAY_MS) & 0xFF
            if key == ord(' '):
                paused = True
            elif key == ord('q'):
                break

    for car in active_cars:
        if car["detected"]:
            finished_cars.append(car)

    cap.release()
    if SHOW_PREVIEW:
        cv2.destroyAllWindows()

    total_time = time.perf_counter() - t_start
    effective_fps = frame_idx / total_time if total_time > 0 else 0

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

    print(f"\n[HOÀN TẤT] Đã lưu {len(records)} xe duy nhất | Thời gian: {total_time:.2f}s | Tốc độ video thực tế: {effective_fps:.1f} FPS")

if __name__ == "__main__":
    run_pipeline()