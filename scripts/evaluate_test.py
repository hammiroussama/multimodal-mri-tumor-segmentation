#!/usr/bin/env python3
"""Run the single final held-out evaluation for all selected study conditions."""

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

MULTIMODAL_CONDITIONS: dict[str, int | None] = {
    "multimodal_full": None,
    "multimodal_missing_t1": 0,
    "multimodal_missing_t1ce": 1,
    "multimodal_missing_t2": 2,
    "multimodal_missing_flair": 3,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--flair-checkpoint", type=Path, required=True)
    parser.add_argument("--multimodal-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--audit", type=Path, default=Path("manifests/brats2018_audit.json"))
    parser.add_argument("--split", type=Path, default=Path("manifests/brats2018_seed42.json"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument(
        "--confirm-test-evaluation",
        action="store_true",
        help="Required acknowledgement that configuration selection is complete.",
    )
    return parser.parse_args()


def load_model(path: Path, expected_mode: str, channels: int, device: torch.device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("input_mode") != expected_mode:
        raise RuntimeError(f"Unexpected input mode in {path}")
    if checkpoint.get("in_channels") != channels:
        raise RuntimeError(f"Unexpected channel count in {path}")
    model = build_unet(channels)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    return model.to(device).eval(), checkpoint


def empty_counts():
    return defaultdict(lambda: {"intersection": 0.0, "prediction": 0.0, "target": 0.0})


def update_counts(counts, patient_ids, prediction, target):
    for index, patient_id in enumerate(patient_ids):
        pred = prediction[index].bool()
        truth = target[index].bool()
        counts[patient_id]["intersection"] += float((pred & truth).sum())
        counts[patient_id]["prediction"] += float(pred.sum())
        counts[patient_id]["target"] += float(truth.sum())


def evaluate_flair(model, loader, device, threshold, totals):
    with torch.inference_mode():
        for batch_index, batch in enumerate(loader, start=1):
            image = batch["image"].to(device)
            target = batch["mask"].to(device) >= 0.5
            if not torch.isfinite(image).all():
                raise FloatingPointError(f"Non-finite FLAIR input in batch {batch_index}")
            logits = model(image)
            if not torch.isfinite(logits).all():
                raise FloatingPointError(f"Non-finite FLAIR logits in batch {batch_index}")
            prediction = torch.sigmoid(logits) >= threshold
            update_counts(totals["flair_only"], batch["patient_id"], prediction, target)
            if batch_index % 100 == 0 or batch_index == len(loader):
                print(f"FLAIR: {batch_index}/{len(loader)} batches", flush=True)


def evaluate_multimodal(model, loader, device, threshold, totals):
    with torch.inference_mode():
        for batch_index, batch in enumerate(loader, start=1):
            image = batch["image"].to(device)
            target = batch["mask"].to(device) >= 0.5
            if not torch.isfinite(image).all():
                raise FloatingPointError(f"Non-finite multimodal input in batch {batch_index}")
            for condition, missing_index in MULTIMODAL_CONDITIONS.items():
                condition_image = image
                if missing_index is not None:
                    condition_image = image.clone()
                    condition_image[:, missing_index] = 0
                logits = model(condition_image)
                if not torch.isfinite(logits).all():
                    raise FloatingPointError(
                        f"Non-finite {condition} logits in batch {batch_index}"
                    )
                prediction = torch.sigmoid(logits) >= threshold
                update_counts(totals[condition], batch["patient_id"], prediction, target)
            if batch_index % 100 == 0 or batch_index == len(loader):
                print(f"Multimodal: {batch_index}/{len(loader)} batches", flush=True)


def summarise(totals):
    rows = []
    summaries = []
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
        missing = None
        if condition.startswith("multimodal_missing_"):
            missing = condition.removeprefix("multimodal_missing_")
        summaries.append(
            {
                "condition": condition,
                "zeroed_modality": missing,
                "patients": len(condition_rows),
                "mean_dice": float(dice_values.mean()),
                "std_dice": float(dice_values.std(ddof=1)),
                "median_dice": float(np.median(dice_values)),
                "mean_iou": float(iou_values.mean()),
                "std_iou": float(iou_values.std(ddof=1)),
                "median_iou": float(np.median(iou_values)),
            }
        )
    full = next(item for item in summaries if item["condition"] == "multimodal_full")
    for item in summaries:
        item["dice_change_vs_multimodal_full"] = item["mean_dice"] - full["mean_dice"]
    return rows, summaries


def main() -> None:
    args = parse_args()
    if not args.confirm_test_evaluation:
        raise RuntimeError(
            "The test set is locked. Add --confirm-test-evaluation only after model "
            "and threshold selection are complete."
        )
    if args.batch_size <= 0 or not 0 < args.threshold < 1:
        raise ValueError("Invalid batch size or threshold")
    if args.device == "cpu" and os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError('CPU execution requires CUDA_VISIBLE_DEVICES=""')
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    device = torch.device(args.device)
    flair_model, flair_checkpoint = load_model(
        args.flair_checkpoint, "flair", 1, device
    )
    multimodal_model, multimodal_checkpoint = load_model(
        args.multimodal_checkpoint, "multimodal", 4, device
    )
    flair_data = BraTSSliceDataset(
        args.audit, args.split, "test", "flair", seed=int(flair_checkpoint["seed"])
    )
    multimodal_data = BraTSSliceDataset(
        args.audit,
        args.split,
        "test",
        "multimodal",
        seed=int(multimodal_checkpoint["seed"]),
    )
    if flair_data.patient_ids != multimodal_data.patient_ids:
        raise RuntimeError("Test patient lists differ between input modes")

    flair_loader = DataLoader(flair_data, batch_size=args.batch_size, shuffle=False, num_workers=0)
    multimodal_loader = DataLoader(
        multimodal_data, batch_size=args.batch_size, shuffle=False, num_workers=0
    )
    totals = {"flair_only": empty_counts()}
    totals.update({condition: empty_counts() for condition in MULTIMODAL_CONDITIONS})
    started = time.time()
    evaluate_flair(flair_model, flair_loader, device, args.threshold, totals)
    evaluate_multimodal(
        multimodal_model, multimodal_loader, device, args.threshold, totals
    )
    rows, summaries = summarise(totals)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "per_patient_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    payload = {
        "status": "final_test_evaluation_complete",
        "partition": "test",
        "test_evaluations_performed": 1,
        "flair_checkpoint": str(args.flair_checkpoint),
        "flair_checkpoint_epoch": int(flair_checkpoint["epoch"]),
        "multimodal_checkpoint": str(args.multimodal_checkpoint),
        "multimodal_checkpoint_epoch": int(multimodal_checkpoint["epoch"]),
        "modalities": list(MODALITIES),
        "threshold": args.threshold,
        "device": str(device),
        "patients": len(flair_data.patient_ids),
        "slices": len(flair_data),
        "elapsed_seconds": time.time() - started,
        "results": summaries,
    }
    (args.output_dir / "summary.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload, indent=2))
    print("PASS: the single final held-out test evaluation completed.")


if __name__ == "__main__":
    main()
