"""Train the plate-recognition CRNN from data_crnn.zip or an extracted dataset."""

from __future__ import annotations

import argparse
import random
import time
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
    parser.add_argument("--no-cache", action="store_true", help="Disable in-memory preprocessed-image caching.")
    parser.add_argument("--log-interval", type=int, default=10, help="Print batch progress every N batches.")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from checkpoints/crnn_last.pt, or the best checkpoint if no last checkpoint exists.",
    )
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
    if args.log_interval < 1:
        raise ValueError("--log-interval must be positive.")
    if args.num_workers > 0 and not args.no_cache:
        raise ValueError("Use --no-cache with --num-workers > 0 to avoid duplicating cache in workers.")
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
    dataset = PlateDataset(samples, archive_path, cache_images=not args.no_cache)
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
    last_path = output_path.with_name(f"{output_path.stem}_last{output_path.suffix}")
    start_epoch = 1
    best_val_loss = float("inf")
    if args.resume:
        resume_path = last_path if last_path.is_file() else output_path
        if not resume_path.is_file():
            raise FileNotFoundError(
                f"No checkpoint to resume from: {last_path} or {output_path}"
            )
        state = torch.load(resume_path, map_location=device, weights_only=True)
        if state.get("alphabet") != ALPHABET or int(state.get("num_classes", -1)) != NUM_CLASSES:
            raise ValueError(f"Checkpoint has an incompatible character alphabet: {resume_path}")
        model.load_state_dict(state["model_state"])
        if "optimizer_state" in state:
            optimizer.load_state_dict(state["optimizer_state"])
        start_epoch = int(state.get("epoch", 0)) + 1
        best_val_loss = float(state.get("best_val_loss", state.get("validation_loss", float("inf"))))
        if start_epoch > args.epochs:
            raise ValueError(
                f"Checkpoint is already at epoch {start_epoch - 1}; set --epochs higher to continue."
            )
        print(
            f"Resuming from {resume_path} at epoch {start_epoch}; "
            f"optimizer {'restored' if 'optimizer_state' in state else 'reinitialized'}."
        )

    print(
        f"Samples: {len(samples)} | train: {len(train_indices)} | "
        f"validation: {len(validation_indices)} | device: {device}"
    )
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        train_loss_total = 0.0
        train_examples = 0
        epoch_started = time.perf_counter()
        batch_count = len(train_loader)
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
            if batch_index == 1 or batch_index % args.log_interval == 0 or batch_index == batch_count:
                elapsed = time.perf_counter() - epoch_started
                batches_per_second = batch_index / elapsed if elapsed > 0 else 0.0
                eta = (batch_count - batch_index) / batches_per_second if batches_per_second > 0 else 0.0
                running_loss = train_loss_total / max(1, train_examples)
                print(
                    f"\rEpoch {epoch:03d}/{args.epochs} | "
                    f"batch {batch_index}/{batch_count} | "
                    f"train loss {running_loss:.4f} | ETA {eta / 60:.1f} min",
                    end="\n" if batch_index == batch_count else "",
                    flush=True,
                )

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
        torch.save(
            {
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "alphabet": ALPHABET,
                "input_height": 32,
                "max_width": 512,
                "hidden_size": 256,
                "validation_loss": validation_loss,
                "validation_exact_match": validation_accuracy,
                "best_val_loss": best_val_loss,
                "epoch": epoch,
                "num_classes": NUM_CLASSES,
            },
            last_path,
        )
        print(f"Saved resume checkpoint: {last_path}")


if __name__ == "__main__":
    main()
