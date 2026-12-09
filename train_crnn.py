"""Train the plate-recognition CRNN from data_crnn.zip or an extracted dataset."""

from __future__ import annotations

import argparse
import random
from collections import defaultdict
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from lpr.crnn import (
    ALPHABET,
    CRNN,
    NUM_CLASSES,
    PlateDataset,
    PlateSample,
    collate_plate_batch,
    decode_greedy,
    load_plate_samples,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a CRNN+CTC license-plate OCR model.")
    parser.add_argument("--data", required=True, help="Path to data_crnn.zip or extracted data_crnn folder.")
    parser.add_argument("--output", default="checkpoints/crnn_best.pt", help="Output checkpoint path.")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args()


def split_by_label(
    samples: list[PlateSample],
    validation_fraction: float,
    seed: int,
) -> tuple[list[int], list[int]]:
    """Split by plate text so duplicate plates cannot leak across train and validation."""
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("--validation-fraction must be between 0 and 1.")
    grouped: dict[str, list[int]] = defaultdict(list)
    for index, sample in enumerate(samples):
        grouped[sample.label].append(index)

    labels = list(grouped)
    random.Random(seed).shuffle(labels)
    target_count = max(1, round(len(samples) * validation_fraction))
    validation_indices: list[int] = []
    for label in labels:
        if len(validation_indices) >= target_count:
            break
        validation_indices.extend(grouped[label])

    validation_set = set(validation_indices)
    train_indices = [i for i in range(len(samples)) if i not in validation_set]
    if not train_indices or not validation_indices:
        raise ValueError("Dataset is too small to create non-empty train/validation splits.")
    return train_indices, validation_indices


def evaluate(
    model: CRNN,
    loader: DataLoader,
    criterion: nn.CTCLoss,
    device: torch.device,
) -> tuple[float, float]:
    model.eval()
    loss_total = 0.0
    examples = 0
    correct = 0
    with torch.inference_mode():
        for images, targets, input_lengths, target_lengths in loader:
            images = images.to(device)
            targets = targets.to(device)
            logits = model(images)
            log_probs = logits.log_softmax(dim=2)
            batch_size = images.shape[0]
            loss = criterion(
                log_probs,
                targets,
                input_lengths,
                target_lengths,
            )
            loss_total += float(loss.item()) * batch_size
            examples += batch_size

            target_offset = 0
            for batch_index, target_length in enumerate(target_lengths.tolist()):
                predicted = decode_greedy(
                    logits[: int(input_lengths[batch_index]), batch_index].argmax(dim=-1).tolist()
                )
                target = "".join(
                    ALPHABET[int(value) - 1]
                    for value in targets[target_offset : target_offset + target_length].tolist()
                )
                correct += predicted == target
                target_offset += target_length
    return loss_total / max(1, examples), correct / max(1, examples)


def main() -> None:
    args = parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.num_workers < 0:
        raise ValueError("epochs and batch-size must be positive; num-workers cannot be negative.")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    device = torch.device(
        "cuda" if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()) else "cpu"
    )
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    samples, archive_path = load_plate_samples(args.data)
    train_indices, validation_indices = split_by_label(
        samples,
        args.validation_fraction,
        args.seed,
    )
    dataset = PlateDataset(samples, archive_path)
    train_loader = DataLoader(
        Subset(dataset, train_indices),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_plate_batch,
    )
    validation_loader = DataLoader(
        Subset(dataset, validation_indices),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_plate_batch,
    )

    model = CRNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    criterion = nn.CTCLoss(blank=0, zero_infinity=False)
    output_path = Path(args.output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")

    print(
        f"Samples: {len(samples)} | train: {len(train_indices)} | "
        f"validation: {len(validation_indices)} | device: {device}"
    )
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss_total = 0.0
        train_examples = 0
        for batch_index, (images, targets, input_lengths, target_lengths) in enumerate(train_loader, 1):
            images = images.to(device)
            targets = targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            log_probs = logits.log_softmax(dim=2)
            loss = criterion(log_probs, targets, input_lengths, target_lengths)
            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite CTC loss at epoch {epoch}, batch {batch_index}."
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            count = images.shape[0]
            train_loss_total += float(loss.item()) * count
            train_examples += count

        validation_loss, validation_accuracy = evaluate(
            model,
            validation_loader,
            criterion,
            device,
        )
        train_loss = train_loss_total / max(1, train_examples)
        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"train loss {train_loss:.4f} | val loss {validation_loss:.4f} | "
            f"val exact match {validation_accuracy:.2%}"
        )
        if validation_loss < best_val_loss:
            best_val_loss = validation_loss
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "alphabet": ALPHABET,
                    "input_height": 32,
                    "max_width": 512,
                    "hidden_size": 256,
                    "validation_loss": validation_loss,
                    "validation_exact_match": validation_accuracy,
                    "epoch": epoch,
                    "num_classes": NUM_CLASSES,
                },
                output_path,
            )
            print(f"Saved best checkpoint: {output_path}")


if __name__ == "__main__":
    main()
