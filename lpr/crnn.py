"""A small grayscale CRNN with CTC decoding for license-plate recognition."""

from __future__ import annotations

import csv
import io
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset

from lpr.postprocessing import format_aware_postprocess
from lpr.preprocessing import preprocess_plate, split_and_join_two_line

ALPHABET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZĐ"
BLANK_INDEX = 0
CHAR_TO_INDEX = {char: index + 1 for index, char in enumerate(ALPHABET)}
NUM_CLASSES = len(ALPHABET) + 1


def minimum_ctc_frames(text: str) -> int:
    """Return the minimum CTC time steps needed to represent a target."""
    return len(text) + sum(left == right for left, right in zip(text, text[1:]))


def decode_greedy(indices: Sequence[int]) -> str:
    """Decode CTC class indices by collapsing repeats and removing blanks."""
    decoded: list[str] = []
    previous = BLANK_INDEX
    for raw_index in indices:
        index = int(raw_index)
        if index < 0 or index >= NUM_CLASSES:
            raise ValueError(f"Invalid CRNN class index: {index}")
        if index != BLANK_INDEX and index != previous:
            decoded.append(ALPHABET[index - 1])
        previous = index
    return "".join(decoded)


def prepare_crnn_input(
    image: np.ndarray,
    *,
    input_height: int = 32,
    max_width: int = 512,
    min_width: int = 4,
    two_line: bool | None = None,
) -> tuple[torch.Tensor, int]:
    """Preprocess one plate and return a normalized tensor plus its unpadded width."""
    if image is None or image.size == 0:
        raise ValueError("Cannot prepare an empty plate image.")
    if input_height < 16 or max_width < 4 or min_width < 1:
        raise ValueError("input_height must be >=16 and widths must be positive.")

    enhanced = preprocess_plate(image).roi_enh
    flattened, _ = split_and_join_two_line(enhanced, two_line=two_line)
    height, width = flattened.shape
    scale = input_height / float(height)
    resized_width = max(1, int(round(width * scale)))
    resized_width = max(resized_width, min_width)
    if resized_width > max_width:
        resized_width = max_width

    interpolation = cv2.INTER_CUBIC if scale > 1.0 else cv2.INTER_AREA
    resized = cv2.resize(
        flattened,
        (resized_width, input_height),
        interpolation=interpolation,
    )
    canvas = np.full((input_height, max_width), 255, dtype=np.uint8)
    canvas[:, :resized_width] = resized
    tensor = torch.from_numpy(canvas).to(dtype=torch.float32).div_(127.5).sub_(1.0)
    return tensor.unsqueeze(0), resized_width


class CRNN(nn.Module):
    """CNN feature extractor followed by a two-layer BiLSTM and character logits."""

    width_reduction = 4

    def __init__(self, num_classes: int = NUM_CLASSES, hidden_size: int = 256) -> None:
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1), (2, 1)),
            nn.Conv2d(256, 512, 3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1), (2, 1)),
            nn.Conv2d(512, 512, (2, 1)),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
        )
        self.sequence = nn.LSTM(
            input_size=512,
            hidden_size=hidden_size,
            num_layers=2,
            bidirectional=True,
            dropout=0.1,
        )
        self.classifier = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        features = self.cnn(images)
        if features.shape[2] != 1:
            raise ValueError(
                f"CRNN expects input height 32 (feature height is {features.shape[2]})."
            )
        sequence = features.squeeze(2).permute(2, 0, 1)
        sequence, _ = self.sequence(sequence)
        return self.classifier(sequence)

    @classmethod
    def output_lengths(cls, widths: torch.Tensor) -> torch.Tensor:
        return torch.div(widths, cls.width_reduction, rounding_mode="floor")


@dataclass(frozen=True)
class PlateSample:
    image_path: str
    label: str


def _resolve_dataset_source(source: Path) -> tuple[Path | None, str | None, Path | None]:
    """Return (archive path, archive prefix, directory root) for a dataset source."""
    if source.is_file() and source.suffix.lower() == ".zip":
        with zipfile.ZipFile(source) as archive:
            prefixes = {
                name.rsplit("/labels/crop_labels.csv", 1)[0]
                for name in archive.namelist()
                if name.endswith("/labels/crop_labels.csv")
            }
        if len(prefixes) != 1:
            raise ValueError(
                f"Expected one data_crnn/labels/crop_labels.csv in {source}, found {len(prefixes)}."
            )
        return source, next(iter(prefixes)), None

    if source.is_dir():
        if (source / "labels" / "crop_labels.csv").is_file():
            return None, None, source
        nested = source / "data_crnn"
        if (nested / "labels" / "crop_labels.csv").is_file():
            return None, None, nested
    raise FileNotFoundError(
        f"Dataset must be data_crnn.zip or a directory containing labels/crop_labels.csv: {source}"
    )


def load_plate_samples(source: str | Path) -> tuple[list[PlateSample], Path | None]:
    """Load image references and labels from the provided CRNN ZIP or extracted folder."""
    source_path = Path(source).expanduser().resolve()
    archive_path, prefix, directory_root = _resolve_dataset_source(source_path)
    samples: list[PlateSample] = []

    for subdir, csv_name in (
        ("cropped", "crop_labels.csv"),
        ("generated", "gen_labels.csv"),
    ):
        if archive_path is not None:
            assert prefix is not None
            csv_path = f"{prefix}/labels/{csv_name}"
            image_prefix = f"{prefix}/{subdir}/"
            with zipfile.ZipFile(archive_path) as archive:
                try:
                    csv_bytes = archive.read(csv_path)
                except KeyError as exc:
                    raise FileNotFoundError(f"Missing dataset annotation: {csv_path}") from exc
                available = set(archive.namelist())
            text = csv_bytes.decode("utf-8-sig")
            rows = csv.DictReader(io.StringIO(text))
            for row in rows:
                name = row.get("Name", "").strip()
                label = "".join(c for c in row.get("Label", "").upper() if c.isalnum())
                member = image_prefix + name
                if not name or not label or any(c not in CHAR_TO_INDEX for c in label):
                    raise ValueError(f"Invalid annotation in {csv_path}: {row}")
                if member not in available:
                    raise FileNotFoundError(f"Image referenced by {csv_path} is missing: {member}")
                samples.append(PlateSample(member, label))
        else:
            assert directory_root is not None
            csv_path = directory_root / "labels" / csv_name
            image_dir = directory_root / subdir
            if not csv_path.is_file():
                raise FileNotFoundError(f"Missing dataset annotation: {csv_path}")
            with csv_path.open("r", encoding="utf-8-sig", newline="") as stream:
                for row in csv.DictReader(stream):
                    name = row.get("Name", "").strip()
                    label = "".join(c for c in row.get("Label", "").upper() if c.isalnum())
                    image_path = image_dir / name
                    if not name or not label or any(c not in CHAR_TO_INDEX for c in label):
                        raise ValueError(f"Invalid annotation in {csv_path}: {row}")
                    if not image_path.is_file():
                        raise FileNotFoundError(
                            f"Image referenced by {csv_path} is missing: {image_path}"
                        )
                    samples.append(PlateSample(str(image_path), label))

    if not samples:
        raise ValueError(f"No labeled plate images found in {source_path}.")
    return samples, archive_path


class PlateDataset(Dataset[tuple[torch.Tensor, torch.Tensor, int]]):
    """Labeled plate images, read lazily from disk or directly from a ZIP archive."""

    def __init__(
        self,
        samples: Sequence[PlateSample],
        archive_path: Path | None,
        *,
        input_height: int = 32,
        max_width: int = 512,
        cache_images: bool = True,
    ) -> None:
        self.samples = list(samples)
        self.archive_path = archive_path
        self.input_height = input_height
        self.max_width = max_width
        self.cache_images = cache_images
        self._image_cache: dict[int, tuple[torch.Tensor, int]] = {}
        self._archive: zipfile.ZipFile | None = None

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        sample = self.samples[index]
        cached = self._image_cache.get(index)
        if cached is not None:
            cached_image, width = cached
            image_tensor = cached_image.to(dtype=torch.float32).unsqueeze(0)
        else:
            if self.archive_path is not None:
                if self._archive is None:
                    self._archive = zipfile.ZipFile(self.archive_path)
                encoded = self._archive.read(sample.image_path)
                image = cv2.imdecode(np.frombuffer(encoded, dtype=np.uint8), cv2.IMREAD_COLOR)
            else:
                image = cv2.imread(sample.image_path, cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Could not decode dataset image: {sample.image_path}")

            needed_frames = minimum_ctc_frames(sample.label)
            image_tensor, width = prepare_crnn_input(
                image,
                input_height=self.input_height,
                max_width=self.max_width,
                min_width=needed_frames * CRNN.width_reduction,
            )
            padded_width = min(self.max_width, ((width + 3) // 4) * 4)
            image_tensor = image_tensor[:, :, :padded_width].contiguous()
            if self.cache_images:
                self._image_cache[index] = (
                    image_tensor.squeeze(0).to(dtype=torch.float16).contiguous(),
                    width,
                )

        target = torch.tensor([CHAR_TO_INDEX[char] for char in sample.label], dtype=torch.long)
        return image_tensor, target, width

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["_archive"] = None
        state["_image_cache"] = {}
        return state

    def close(self) -> None:
        if self._archive is not None:
            self._archive.close()
            self._archive = None


def collate_plate_batch(
    batch: Sequence[tuple[torch.Tensor, torch.Tensor, int]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    images, targets, widths = zip(*batch)
    target_lengths = torch.tensor([target.numel() for target in targets], dtype=torch.long)
    input_widths = torch.tensor(widths, dtype=torch.long)
    batch_width = min(
        max(image.shape[-1] for image in images),
        ((max(widths) + 3) // 4) * 4,
    )
    return (
        torch.stack(
            [
                torch.nn.functional.pad(
                    image,
                    (0, batch_width - image.shape[-1]),
                    value=-1.0,
                )
                for image in images
            ]
        ),
        torch.cat(targets),
        CRNN.output_lengths(input_widths),
        target_lengths,
    )


class CRNNRecognizer:
    """Load a trained checkpoint and recognize one plate crop."""

    def __init__(
        self,
        checkpoint: str | Path,
        device: str | torch.device | None = None,
    ) -> None:
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        state = torch.load(checkpoint, map_location=self.device, weights_only=True)
        if state.get("alphabet") != ALPHABET:
            raise ValueError("CRNN checkpoint alphabet does not match this recognizer.")
        if int(state["num_classes"]) != NUM_CLASSES:
            raise ValueError("CRNN checkpoint class count does not match this recognizer.")
        self.input_height = int(state["input_height"])
        self.max_width = int(state["max_width"])
        self.model = CRNN(hidden_size=int(state["hidden_size"]))
        self.model.load_state_dict(state["model_state"])
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def recognize(self, image: np.ndarray, *, two_line: bool | None = None) -> str:
        tensor, width = prepare_crnn_input(
            image,
            input_height=self.input_height,
            max_width=self.max_width,
            two_line=two_line,
        )
        logits = self.model(tensor.unsqueeze(0).to(self.device))
        valid_steps = int(CRNN.output_lengths(torch.tensor([width])).item())
        raw_text = decode_greedy(logits[:valid_steps, 0].argmax(dim=-1).tolist())
        return format_aware_postprocess(raw_text)
