r"""
Script kiểm thử nhận diện biển số xe trực tiếp trên Video của bạn (hoặc Webcam) bằng GPU.
Hỗ trợ chọn nhanh theo tên 6 model của dự án (yolo8s, yolo8n, yolo11s, yolo11n, yolo12n, yolo12s)
hoặc truyền trực tiếp đường dẫn file .pt.

Mặc định CHỈ PHÁT TRỰC TIẾP kết quả lên màn hình (không tạo thêm file video mới tốn dung lượng).

Cách chạy:
    python test_video.py --source "D:\duong_dan\video_cua_ban.mp4"
    python test_video.py --source "D:\duong_dan\video_cua_ban.mp4" --model yolo8s
    python test_video.py --source 0 --model yolo12n

Điều khiển khi đang xem:
    - Phím SPACE     : Tạm dừng / Tiếp tục
    - Phím Q / ESC   : Dừng kiểm thử

Tùy chọn thêm (khi cần):
    --conf 0.4        : Tăng/giảm ngưỡng nhận diện (mặc định 0.288)
    --vid-stride 2    : Xử lý cách 1 frame để chạy nhanh hơn
    --save            : Lưu video kết quả vào experiments/<model>/07_video_tests/
    --save-crops      : Cắt lưu ảnh biển số vào experiments/<model>/07_video_tests/
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import torch
from ultralytics import YOLO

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
    alias = SHORT_MODEL_ALIASES.get(model_arg.strip().lower())
    if alias:
        return project_dir / "experiments" / alias / "01_weights" / "best.pt", alias

    p = Path(model_arg)
    if not p.is_absolute():
        p = project_dir / p
    return p, p.stem


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Test 1 trong 6 model nhận diện biển số xe trực tiếp trên video từ đường dẫn người dùng"
    )
    parser.add_argument(
        "--source",
        type=str,
        required=True,
        help="Đường dẫn tới file video của bạn (.mp4, .avi, .mov...) hoặc '0' để dùng webcam.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolo8s",
        help="Tên ngắn model (yolo8s, yolo8n, yolo11s, yolo11n, yolo12n, yolo12s) hoặc đường dẫn file .pt. Mặc định: yolo12n",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.288,
        help="Ngưỡng độ tin cậy (Confidence). Mặc định: 0.288",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=960,
        help="Kích thước ảnh đầu vào cho YOLO. Mặc định: 640",
    )
    parser.add_argument(
        "--vid-stride",
        type=int,
        default=1,
        help="Bước nhảy khung hình (1 = mọi frame; 2 = bỏ cách 1 frame để chạy nhanh hơn).",
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="Thêm cờ này nếu muốn xuất thêm file video kết quả (.mp4). Mặc định: KHÔNG lưu file video.",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Ẩn cửa sổ hiển thị (hữu ích khi chỉ muốn chạy nền cùng --save).",
    )
    parser.add_argument(
        "--save-crops",
        action="store_true",
        help="Thêm cờ này nếu muốn cắt lưu ảnh biển số để kiểm tra chất lượng cho bước OCR.",
    )
    parser.add_argument(
        "--crop-interval",
        type=int,
        default=15,
        help="Lưu crop mỗi N frame khi bật --save-crops. Mặc định: 15",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    project_dir = Path(__file__).resolve().parent

    model_path, model_label = resolve_model_path(project_dir, args.model)
    if not model_path.exists():
        print(f"[LỖI] Không tìm thấy file model: {model_path}")
        print("Hãy kiểm tra tiến độ model bằng lệnh: python train.py --status")
        sys.exit(1)

    is_webcam = args.source.isdigit()
    source = int(args.source) if is_webcam else str(Path(args.source))
    if not is_webcam and not Path(source).exists():
        print(f"[LỖI] Không tìm thấy file video: {source}")
        sys.exit(1)

    device = 0 if torch.cuda.is_available() else "cpu"
    print("=" * 68)
    print(f"Model      : {model_label} ({model_path})")
    print(f"Device     : {'GPU - ' + torch.cuda.get_device_name(0) if device == 0 else 'CPU'}")
    print(f"Source     : {'Webcam ' + str(source) if is_webcam else source}")
    print(f"Cấu hình   : conf={args.conf}, imgsz={args.imgsz}, vid_stride={args.vid_stride}")
    print("=" * 68)

    model = YOLO(str(model_path))

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[LỖI] Không mở được nguồn video: {source}")
        sys.exit(1)

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    if not src_fps or src_fps <= 0 or src_fps > 240:
        src_fps = 30.0
    out_fps = src_fps / max(1, args.vid_stride)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if not is_webcam else 0
    duration_s = total_frames / src_fps if total_frames > 0 else 0

    out_base = project_dir / "experiments" / model_label / "07_video_tests"
    writer = None
    out_path = None
    if args.save:
        out_base.mkdir(parents=True, exist_ok=True)
        stem = f"webcam_{source}" if is_webcam else Path(source).stem
        out_path = out_base / f"{stem}_{model_label}_detected.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_path), fourcc, out_fps, (width, height))

    crops_dir = None
    if args.save_crops:
        stem = f"webcam_{source}" if is_webcam else Path(source).stem
        crops_dir = out_base / f"{stem}_{model_label}_crops"
        crops_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"Video đầu vào: {width}x{height} @ {src_fps:.1f} FPS"
        + (f" | {total_frames} frames (~{duration_s / 60:.1f} phút)" if total_frames > 0 else " (Live)")
    )
    if out_path:
        print(f"Lưu video ra : {out_path}")
    else:
        print("Chế độ xem   : Phát trực tiếp (không tạo thêm file video)")
    if crops_dir:
        print(f"Lưu ảnh crop : {crops_dir}")
    if not args.no_show:
        print("Phím tắt     : [SPACE] Tạm dừng/Tiếp tục | [Q] hoặc [ESC] Thoát")

    frame_idx = 0
    processed_frames = 0
    frames_with_plate = 0
    total_detections = 0
    saved_crops = 0
    paused = False
    t_start = time.perf_counter()
    last_log_t = t_start
    window_name = f"License Plate Detection [{model_label}] | SPACE: Pause | Q: Quit"

    try:
        while True:
            if paused and not args.no_show:
                key = cv2.waitKey(30) & 0xFF
                if key == ord(" "):
                    paused = False
                elif key in (ord("q"), ord("Q"), 27):
                    print("\nĐã dừng theo yêu cầu người dùng.")
                    break
                continue

            ret, frame = cap.read()
            if not ret:
                break
            frame_idx += 1

            if args.vid_stride > 1 and (frame_idx - 1) % args.vid_stride != 0:
                continue

            t0 = time.perf_counter()
            results = model.predict(
                frame,
                imgsz=args.imgsz,
                conf=args.conf,
                device=device,
                verbose=False,
            )
            infer_ms = (time.perf_counter() - t0) * 1000.0
            res = results[0]

            boxes = res.boxes
            num_det = len(boxes) if boxes is not None else 0
            if num_det > 0:
                frames_with_plate += 1
                total_detections += num_det

                if crops_dir is not None and processed_frames % max(1, args.crop_interval) == 0:
                    for b_idx, box in enumerate(boxes):
                        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                        x1, y1 = max(0, x1), max(0, y1)
                        x2, y2 = min(width, x2), min(height, y2)
                        if x2 > x1 and y2 > y1:
                            crop = frame[y1:y2, x1:x2]
                            conf_val = float(box.conf[0])
                            crop_name = f"f{frame_idx:06d}_b{b_idx}_c{conf_val:.2f}.jpg"
                            cv2.imwrite(str(crops_dir / crop_name), crop)
                            saved_crops += 1

            annotated = res.plot()
            processed_frames += 1

            elapsed = time.perf_counter() - t_start
            avg_fps = processed_frames / elapsed if elapsed > 0 else 0.0
            overlay_text = f"[{model_label}] FPS: {avg_fps:.1f} ({infer_ms:.1f}ms) | Plates: {num_det}"
            cv2.rectangle(annotated, (10, 10), (520, 46), (0, 0, 0), -1)
            cv2.putText(
                annotated,
                overlay_text,
                (18, 36),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.72,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

            if writer is not None:
                writer.write(annotated)

            if not args.no_show:
                disp = annotated
                if width > 1280:
                    scale = 1280 / width
                    disp = cv2.resize(annotated, (1280, int(height * scale)))
                cv2.imshow(window_name, disp)
                key = cv2.waitKey(1) & 0xFF
                if key == ord(" "):
                    paused = True
                elif key in (ord("q"), ord("Q"), 27):
                    print("\nĐã dừng theo yêu cầu người dùng.")
                    break

            now = time.perf_counter()
            if now - last_log_t >= 2.0:
                last_log_t = now
                if total_frames > 0:
                    pct = (frame_idx / total_frames) * 100.0
                    rem_frames = max(0, (total_frames - frame_idx) / max(1, args.vid_stride))
                    eta_s = rem_frames / avg_fps if avg_fps > 0 else 0
                    print(
                        f"Tiến độ: {pct:5.1f}% ({frame_idx}/{total_frames}) | "
                        f"Tốc độ: {avg_fps:5.1f} FPS | Còn lại: ~{eta_s:4.0f}s | "
                        f"Tổng biển phát hiện: {total_detections}"
                    )
                else:
                    print(
                        f"Đã xử lý: {processed_frames} frames | "
                        f"Tốc độ: {avg_fps:5.1f} FPS | Tổng biển phát hiện: {total_detections}"
                    )
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if not args.no_show:
            cv2.destroyAllWindows()

    total_time = time.perf_counter() - t_start
    final_fps = processed_frames / total_time if total_time > 0 else 0.0
    print("\n" + "=" * 68)
    print(f"HOÀN TẤT KIỂM THỬ VIDEO [{model_label}]!")
    print(f"Số frame đã xử lý   : {processed_frames}")
    print(f"Frame có biển số    : {frames_with_plate} ({(frames_with_plate / max(1, processed_frames)) * 100:.1f}%)")
    print(f"Tổng lượt phát hiện : {total_detections}")
    print(f"Thời gian xử lý     : {total_time:.1f} giây (Trung bình {final_fps:.1f} FPS)")
    if out_path:
        print(f"Video kết quả lưu ở : {out_path}")
    if crops_dir:
        print(f"Ảnh crop đã lưu     : {saved_crops} ảnh tại {crops_dir}")
    print("=" * 68)


if __name__ == "__main__":
    main()
