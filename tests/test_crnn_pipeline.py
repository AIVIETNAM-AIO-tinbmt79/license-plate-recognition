import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import torch

from lpr.crnn import (
    ALPHABET,
    CRNN,
    CRNNRecognizer,
    PlateDataset,
    collate_plate_batch,
    decode_greedy,
    load_plate_samples,
    minimum_ctc_frames,
    prepare_crnn_input,
)
from lpr.postprocessing import format_aware_postprocess
from lpr.preprocessing import (
    deskew_affine,
    rectify_perspective,
    split_and_join_two_line,
)
from test_crnn import run_on_video
from train_crnn import split_by_label


class _FakeVideoCapture:
    def __init__(self) -> None:
        self.frames = [np.zeros((48, 96, 3), dtype=np.uint8) for _ in range(2)]
        self.released = False

    def isOpened(self) -> bool:
        return True

    def get(self, _property: int) -> float:
        return 30.0

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self.frames:
            return True, self.frames.pop(0)
        return False, None

    def release(self) -> None:
        self.released = True


class _FakeDetector:
    def track(self, *_args: object, **_kwargs: object) -> list:
        return [SimpleNamespace(boxes=None)]


class _FakeRecognizer:
    def recognize(self, _image: np.ndarray) -> str:
        return "12A3456"


class CRNNTests(unittest.TestCase):
    def test_ctc_decoder_collapses_repeats_and_blanks(self) -> None:
        self.assertEqual(decode_greedy([2, 2, 0, 2, 3, 3, 0]), "112")
        self.assertEqual(minimum_ctc_frames("1001"), 5)
        self.assertIn("Đ", ALPHABET)
        self.assertEqual(
            decode_greedy([ALPHABET.index("Đ") + 1]),
            "Đ",
        )
        self.assertEqual(format_aware_postprocess("28TĐ00067"), "28TĐ00067")

    def test_perspective_warp_orders_corners_and_rejects_invalid_quad(self) -> None:
        image = np.zeros((100, 180), dtype=np.uint8)
        corners = [[155, 12], [18, 8], [12, 78], [148, 83]]
        warped = rectify_perspective(image, corners)
        self.assertGreater(warped.shape[1], warped.shape[0])
        with self.assertRaises(ValueError):
            rectify_perspective(image, [[0, 0], [1, 1], [2, 2], [3, 3]])

    def test_rotation_expands_canvas_to_keep_plate_edges(self) -> None:
        image = np.zeros((40, 100), dtype=np.uint8)
        rotated = deskew_affine(image, 20.0)
        self.assertGreater(rotated.shape[0], image.shape[0])
        self.assertGreater(rotated.shape[1], image.shape[1])

    def test_two_line_plate_is_joined_into_one_row(self) -> None:
        image = np.full((100, 160), 255, dtype=np.uint8)
        cv2.putText(image, "12A", (15, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 0, 2)
        cv2.putText(image, "34567", (15, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.8, 0, 2)
        joined, was_split = split_and_join_two_line(image)
        self.assertTrue(was_split)
        self.assertEqual(joined.ndim, 2)
        self.assertGreater(joined.shape[1], image.shape[1])

    def test_crnn_input_has_fixed_canvas_and_normalized_values(self) -> None:
        image = np.full((48, 180, 3), 255, dtype=np.uint8)
        cv2.putText(image, "12A3456", (5, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        tensor, width = prepare_crnn_input(image, min_width=80)
        self.assertEqual(tuple(tensor.shape), (1, 32, 512))
        self.assertGreaterEqual(width, 80)
        self.assertLessEqual(float(tensor.min()), -0.9)
        self.assertLessEqual(float(tensor.max()), 1.0)

    def test_crnn_forward_has_time_major_logits(self) -> None:
        model = CRNN().eval()
        with torch.enable_grad():
            logits = model(torch.zeros(1, 1, 32, 128))
            loss = torch.nn.CTCLoss()(
                logits.log_softmax(dim=2),
                torch.tensor([1, 2]),
                torch.tensor([32]),
                torch.tensor([2]),
            )
            loss.backward()
        self.assertEqual(tuple(logits.shape), (32, 1, 38))
        self.assertTrue(torch.isfinite(loss))
        self.assertIsNotNone(model.classifier.weight.grad)

    def test_checkpoint_round_trip_supports_plate_inference(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            checkpoint = Path(temp_dir) / "crnn.pt"
            torch.save(
                {
                    "model_state": CRNN().state_dict(),
                    "alphabet": ALPHABET,
                    "input_height": 32,
                    "max_width": 512,
                    "hidden_size": 256,
                    "num_classes": len(ALPHABET) + 1,
                },
                checkpoint,
            )
            recognizer = CRNNRecognizer(checkpoint, device="cpu")
            image = np.full((48, 180, 3), 255, dtype=np.uint8)
            self.assertIsInstance(recognizer.recognize(image), str)

    def test_video_pipeline_reads_frames_and_releases_capture(self) -> None:
        capture = _FakeVideoCapture()
        args = SimpleNamespace(
            save_video=False,
            save_dir=None,
            no_show=True,
            imgsz=640,
            conf=0.316,
            margin=0.08,
            ocr_interval=5,
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            with patch("test_crnn.cv2.VideoCapture", return_value=capture):
                stats = run_on_video(
                    "sample.mp4",
                    _FakeDetector(),
                    _FakeRecognizer(),
                    "cpu",
                    args,
                    Path(temp_dir),
                )
        self.assertEqual(stats, (2, 0))
        self.assertTrue(capture.released)

    def test_validation_split_keeps_each_plate_label_in_one_partition(self) -> None:
        from lpr.crnn import PlateSample

        samples = [
            PlateSample("a.jpg", "12A12345"),
            PlateSample("b.jpg", "12A12345"),
            PlateSample("c.jpg", "34B67890"),
            PlateSample("d.jpg", "56C12345"),
            PlateSample("e.jpg", "78D56789"),
        ]
        train_indices, val_indices = split_by_label(samples, 0.25, 7)
        train_labels = {samples[i].label for i in train_indices}
        val_labels = {samples[i].label for i in val_indices}
        self.assertTrue(train_labels.isdisjoint(val_labels))

    def test_dataset_reads_labeled_images_directly_from_zip(self) -> None:
        plate = np.full((48, 180, 3), 255, dtype=np.uint8)
        cv2.putText(plate, "12A3456", (5, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        ok, encoded = cv2.imencode(".jpg", plate)
        self.assertTrue(ok)
        annotations = "Name,Label,Type\nplate.jpg,12A 3456,0\n"

        with tempfile.TemporaryDirectory() as temp_dir:
            archive_path = Path(temp_dir) / "data_crnn.zip"
            with zipfile.ZipFile(archive_path, "w") as archive:
                for folder, csv_name in (
                    ("cropped", "crop_labels.csv"),
                    ("generated", "gen_labels.csv"),
                ):
                    archive.writestr(
                        f"data_crnn/labels/{csv_name}",
                        annotations,
                    )
                    archive.writestr(
                        f"data_crnn/{folder}/plate.jpg",
                        encoded.tobytes(),
                    )

            samples, archive = load_plate_samples(archive_path)
            self.assertEqual(len(samples), 2)
            dataset = PlateDataset(samples, archive)
            image, target, width = dataset[0]
            self.assertEqual(tuple(image.shape), (1, 32, ((width + 3) // 4) * 4))
            self.assertEqual(target.numel(), 7)
            self.assertGreater(width, 0)
            cached_image, _, cached_width = dataset[0]
            self.assertEqual(width, cached_width)
            self.assertTrue(torch.allclose(image, cached_image, atol=1e-3))
            dataset.close()

    def test_batch_padding_uses_widest_sample_not_fixed_canvas(self) -> None:
        image_1 = torch.full((1, 32, 80), -1.0)
        image_2 = torch.full((1, 32, 128), -1.0)
        batch, _, input_lengths, _ = collate_plate_batch(
            [
                (image_1, torch.tensor([1, 2]), 79),
                (image_2, torch.tensor([3, 4]), 127),
            ]
        )
        self.assertEqual(tuple(batch.shape), (2, 1, 32, 128))
        self.assertEqual(input_lengths.tolist(), [19, 31])


if __name__ == "__main__":
    unittest.main()
