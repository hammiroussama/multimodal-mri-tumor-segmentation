#!/usr/bin/env python3
"""Train a reproducible 2D U-Net for BraTS whole-tumor segmentation."""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Sampler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from multimodal_segmentation import BraTSSliceDataset  # noqa: E402
from multimodal_segmentation.modeling import DiceBCELoss, build_unet  # noqa: E402


class PatientBatchSampler(Sampler[list[int]]):
    """Shuffle patients while keeping each patient's slices together."""

    def __init__(
        self,
        samples: list[tuple[str, int, bool]],
        batch_size: int,
        seed: int,
        shuffle: bool,
    ) -> None:
        self.batch_size = batch_size
        self.seed = seed
        self.shuffle = shuffle
        self.epoch = 0
        grouped: dict[str, list[int]] = defaultdict(list)
        for index, (patient_id, _, _) in enumerate(samples):
            grouped[patient_id].append(index)
        self.grouped = dict(grouped)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        generator = random.Random(self.seed + self.epoch)
        patient_ids = sorted(self.grouped)
        if self.shuffle:
            generator.shuffle(patient_ids)
        for patient_id in patient_ids:
            indices = list(self.grouped[patient_id])
            if self.shuffle:
                generator.shuffle(indices)
            for start in range(0, len(indices), self.batch_size):
                yield indices[start : start + self.batch_size]

    def __len__(self) -> int:
        return sum(
            (len(indices) + self.batch_size - 1) // self.batch_size
            for indices in self.grouped.values()
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-mode", choices=("flair", "multimodal"), required=True)
    parser.add_argument("--audit", type=Path, default=Path("manifests/brats2018_audit.json"))
    parser.add_argument("--split", type=Path, default=Path("manifests/brats2018_seed42.json"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--background-keep-fraction", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument(
        "--amp-dtype",
        choices=("none", "float16", "bfloat16"),
        default="bfloat16",
    )
    parser.add_argument("--gradient-clip", type=float, default=5.0)
    parser.add_argument("--smoke-test", action="store_true")
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def augment(image: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if torch.rand(()) < 0.5:
        image, mask = image.flip(-1), mask.flip(-1)
    if torch.rand(()) < 0.5:
        image, mask = image.flip(-2), mask.flip(-2)
    return image, mask


def patient_metrics(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    max_batches: int | None = None,
) -> tuple[float, float]:
    totals: dict[str, dict[str, float]] = defaultdict(
        lambda: {"intersection": 0.0, "prediction": 0.0, "target": 0.0}
    )
    model.eval()
    with torch.inference_mode():
        for batch_index, batch in enumerate(loader):
            if max_batches is not None and batch_index >= max_batches:
                break
            image = batch["image"].to(device)
            target = batch["mask"].to(device)
            prediction = torch.sigmoid(model(image)) >= 0.5
            target_binary = target >= 0.5
            for item_index, patient_id in enumerate(batch["patient_id"]):
                pred = prediction[item_index]
                truth = target_binary[item_index]
                totals[patient_id]["intersection"] += float((pred & truth).sum())
                totals[patient_id]["prediction"] += float(pred.sum())
                totals[patient_id]["target"] += float(truth.sum())

    dice_values, iou_values = [], []
    for counts in totals.values():
        intersection = counts["intersection"]
        prediction = counts["prediction"]
        target = counts["target"]
        dice_values.append((2 * intersection + 1e-6) / (prediction + target + 1e-6))
        iou_values.append((intersection + 1e-6) / (prediction + target - intersection + 1e-6))
    return float(np.mean(dice_values)), float(np.mean(iou_values))


def main() -> None:
    args = parse_args()
    if args.epochs <= 0 or args.batch_size <= 0:
        raise ValueError("epochs and batch-size must be positive")
    if args.gradient_clip <= 0:
        raise ValueError("gradient-clip must be positive")
    if args.smoke_test and args.device != "cpu":
        raise ValueError("Smoke test must use --device cpu")
    if args.device == "cpu" and os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError('CPU execution requires CUDA_VISIBLE_DEVICES=""')
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but no GPU is visible")

    seed_everything(args.seed)
    device = torch.device(args.device)
    max_patients = 2 if args.smoke_test else None
    train_data = BraTSSliceDataset(
        args.audit,
        args.split,
        "train",
        args.input_mode,
        background_keep_fraction=args.background_keep_fraction,
        seed=args.seed,
        max_patients=max_patients,
    )
    validation_data = BraTSSliceDataset(
        args.audit,
        args.split,
        "validation",
        args.input_mode,
        seed=args.seed,
        max_patients=max_patients,
    )
    train_sampler = PatientBatchSampler(
        train_data.samples, args.batch_size, args.seed, shuffle=True
    )
    validation_sampler = PatientBatchSampler(
        validation_data.samples, args.batch_size, args.seed, shuffle=False
    )
    train_loader = DataLoader(train_data, batch_sampler=train_sampler, num_workers=0)
    validation_loader = DataLoader(
        validation_data, batch_sampler=validation_sampler, num_workers=0
    )

    in_channels = 1 if args.input_mode == "flair" else 4
    model = build_unet(in_channels).to(device)
    loss_function = DiceBCELoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    amp_enabled = device.type == "cuda" and args.amp_dtype != "none"
    amp_dtype = torch.bfloat16 if args.amp_dtype == "bfloat16" else torch.float16
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=amp_enabled and args.amp_dtype == "float16",
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    history_path = args.output_dir / "history.csv"
    checkpoint_path = args.output_dir / "best.pt"
    best_dice = -1.0
    effective_epochs = 1 if args.smoke_test else args.epochs
    history_rows = []
    started = time.time()

    print(json.dumps({"train": train_data.summary, "validation": validation_data.summary}, indent=2))
    print(f"Device: {device}")
    print(f"Parameters: {sum(parameter.numel() for parameter in model.parameters()):,}")

    for epoch in range(effective_epochs):
        train_sampler.set_epoch(epoch)
        model.train()
        running_loss = 0.0
        processed_batches = 0
        for batch_index, batch in enumerate(train_loader):
            if args.smoke_test and batch_index >= 1:
                break
            image = batch["image"].to(device)
            target = batch["mask"].to(device)
            if not torch.isfinite(image).all():
                raise FloatingPointError(
                    f"Non-finite input at epoch={epoch + 1}, batch={batch_index}, "
                    f"patients={list(batch['patient_id'])}"
                )
            image, target = augment(image, target)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                "cuda",
                enabled=amp_enabled,
                dtype=amp_dtype,
            ):
                logits = model(image)
                loss = loss_function(logits, target)
            if not torch.isfinite(logits).all() or not torch.isfinite(loss):
                raise FloatingPointError(
                    f"Non-finite model output at epoch={epoch + 1}, "
                    f"batch={batch_index}, patients={list(batch['patient_id'])}"
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), args.gradient_clip
            )
            if not torch.isfinite(gradient_norm):
                raise FloatingPointError(
                    f"Non-finite gradient at epoch={epoch + 1}, "
                    f"batch={batch_index}, patients={list(batch['patient_id'])}"
                )
            scaler.step(optimizer)
            scaler.update()
            running_loss += float(loss.detach())
            processed_batches += 1

        validation_dice, validation_iou = patient_metrics(
            model,
            validation_loader,
            device,
            max_batches=1 if args.smoke_test else None,
        )
        epoch_loss = running_loss / max(processed_batches, 1)
        row = {
            "epoch": epoch + 1,
            "train_loss": epoch_loss,
            "validation_patient_dice": validation_dice,
            "validation_patient_iou": validation_iou,
        }
        history_rows.append(row)
        print(json.dumps(row))

        if validation_dice > best_dice:
            best_dice = validation_dice
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "input_mode": args.input_mode,
                    "in_channels": in_channels,
                    "seed": args.seed,
                    "epoch": epoch + 1,
                    "validation_patient_dice": validation_dice,
                    "validation_patient_iou": validation_iou,
                },
                checkpoint_path,
            )

    with history_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history_rows[0]))
        writer.writeheader()
        writer.writerows(history_rows)

    metadata = {
        "status": "smoke_test_complete" if args.smoke_test else "training_complete",
        "input_mode": args.input_mode,
        "seed": args.seed,
        "epochs": effective_epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "amp_dtype": args.amp_dtype if amp_enabled else "none",
        "gradient_clip": args.gradient_clip,
        "background_keep_fraction": args.background_keep_fraction,
        "best_validation_patient_dice": best_dice,
        "checkpoint": str(checkpoint_path),
        "device": str(device),
        "torch": torch.__version__,
        "elapsed_seconds": time.time() - started,
    }
    (args.output_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(metadata, indent=2))
    print("PASS: training pipeline completed and the best checkpoint was saved.")


if __name__ == "__main__":
    main()
