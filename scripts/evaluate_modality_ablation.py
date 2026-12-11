#!/usr/bin/env python3
"""Evaluate a four-channel checkpoint under validation-time modality removal."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from multimodal_segmentation import BraTSSliceDataset  # noqa: E402
from multimodal_segmentation.data import MODALITIES  # noqa: E402
from multimodal_segmentation.modeling import build_unet  # noqa: E402

CONDITIONS: dict[str, int | None] = {
    "full": None,
    "missing_t1": 0,
    "missing_t1ce": 1,
    "missing_t2": 2,
    "missing_flair": 3,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--audit", type=Path, default=Path("manifests/brats2018_audit.json"))
    parser.add_argument("--split", type=Path, default=Path("manifests/brats2018_seed42.json"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--threshold", type=float, default=0.5)
    return parser.parse_args()


def update_counts(
    totals: dict[str, dict[str, dict[str, float]]],
    condition: str,
    patient_ids: list[str] | tuple[str, ...],
    prediction: torch.Tensor,
    target: torch.Tensor,
) -> None:
    prediction = prediction.bool()
    target = target.bool()
    for index, patient_id in enumerate(patient_ids):
        pred = prediction[index]
        truth = target[index]
        counts = totals[condition][patient_id]
        counts["intersection"] += float((pred & truth).sum())
        counts["prediction"] += float(pred.sum())
        counts["target"] += float(truth.sum())


def main() -> None:
    args = parse_args()
    if args.batch_size <= 0:
        raise ValueError("batch-size must be positive")
    if not 0 < args.threshold < 1:
        raise ValueError("threshold must be between zero and one")
    if args.device == "cpu" and os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError('CPU execution requires CUDA_VISIBLE_DEVICES=""')
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but no GPU is visible")

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint.get("input_mode") != "multimodal" or checkpoint.get("in_channels") != 4:
        raise RuntimeError("A four-channel multimodal checkpoint is required")

    device = torch.device(args.device)
    model = build_unet(in_channels=4)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.to(device).eval()

    dataset = BraTSSliceDataset(
        args.audit,
        args.split,
        partition="validation",
        input_mode="multimodal",
        seed=int(checkpoint.get("seed", 42)),
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    totals: dict[str, dict[str, dict[str, float]]] = {
        condition: defaultdict(
            lambda: {"intersection": 0.0, "prediction": 0.0, "target": 0.0}
        )
        for condition in CONDITIONS
    }

    started = time.time()
    with torch.inference_mode():
        for batch_index, batch in enumerate(loader, start=1):
            image = batch["image"].to(device)
            target = batch["mask"].to(device) >= 0.5
            if not torch.isfinite(image).all():
                raise FloatingPointError(
                    f"Non-finite validation input in batch {batch_index}: "
                    f"{list(batch['patient_id'])}"
                )

            for condition, missing_index in CONDITIONS.items():
                condition_image = image
                if missing_index is not None:
                    condition_image = image.clone()
                    condition_image[:, missing_index] = 0
                logits = model(condition_image)
                if not torch.isfinite(logits).all():
                    raise FloatingPointError(
                        f"Non-finite logits for {condition} in batch {batch_index}"
                    )
                prediction = torch.sigmoid(logits.float()) >= args.threshold
                update_counts(
                    totals,
                    condition,
                    batch["patient_id"],
                    prediction,
                    target,
                )

            if batch_index % 100 == 0 or batch_index == len(loader):
                print(f"Processed {batch_index}/{len(loader)} validation batches", flush=True)

    rows: list[dict[str, object]] = []
    summaries: dict[str, dict[str, float | int | str | None]] = {}
    for condition, patients in totals.items():
        for patient_id in sorted(patients):
            counts = patients[patient_id]
            intersection = counts["intersection"]
            prediction = counts["prediction"]
            target = counts["target"]
            dice = (2 * intersection + 1e-6) / (prediction + target + 1e-6)
            iou = (intersection + 1e-6) / (
                prediction + target - intersection + 1e-6
            )
            rows.append(
                {
                    "condition": condition,
                    "patient_id": patient_id,
                    "dice": dice,
                    "iou": iou,
                    "predicted_pixels": int(prediction),
                    "target_pixels": int(target),
                }
            )

        condition_rows = [row for row in rows if row["condition"] == condition]
        dice_values = np.asarray([row["dice"] for row in condition_rows], dtype=float)
        iou_values = np.asarray([row["iou"] for row in condition_rows], dtype=float)
        summaries[condition] = {
            "condition": condition,
            "zeroed_modality": (
                None if CONDITIONS[condition] is None else MODALITIES[CONDITIONS[condition]]
            ),
            "patients": len(condition_rows),
            "mean_dice": float(dice_values.mean()),
            "std_dice": float(dice_values.std(ddof=1)),
            "median_dice": float(np.median(dice_values)),
            "mean_iou": float(iou_values.mean()),
            "std_iou": float(iou_values.std(ddof=1)),
            "median_iou": float(np.median(iou_values)),
        }

    full_dice = float(summaries["full"]["mean_dice"])
    for summary in summaries.values():
        summary["dice_change_vs_full"] = float(summary["mean_dice"]) - full_dice

    args.output_dir.mkdir(parents=True, exist_ok=True)
    per_patient_path = args.output_dir / "per_patient_metrics.csv"
    with per_patient_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    payload = {
        "status": "validation_ablation_complete",
        "partition": "validation",
        "checkpoint": str(args.checkpoint),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "modalities": list(MODALITIES),
        "threshold": args.threshold,
        "device": str(device),
        "patients": len(dataset.patient_ids),
        "slices": len(dataset),
        "elapsed_seconds": time.time() - started,
        "results": list(summaries.values()),
    }
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    print(f"Saved {per_patient_path}")
    print(f"Saved {summary_path}")
    print("PASS: validation modality ablation completed; test patients were not used.")


if __name__ == "__main__":
    main()
