#!/usr/bin/env python3
"""Create transparently selected qualitative test prediction overlays."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from multimodal_segmentation import BraTSSliceDataset  # noqa: E402
from multimodal_segmentation.modeling import build_unet  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--flair-checkpoint", type=Path, required=True)
    parser.add_argument("--multimodal-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--audit", type=Path, default=Path("manifests/brats2018_audit.json"))
    parser.add_argument("--split", type=Path, default=Path("manifests/brats2018_seed42.json"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--threshold", type=float, default=0.5)
    return parser.parse_args()


def load_model(path: Path, mode: str, channels: int, device: torch.device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("input_mode") != mode or checkpoint.get("in_channels") != channels:
        raise RuntimeError(f"Checkpoint does not match expected {mode} configuration: {path}")
    model = build_unet(channels)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    return model.to(device).eval()


def read_metrics(path: Path):
    values: dict[str, dict[str, float]] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["condition"] not in {"flair_only", "multimodal_full", "multimodal_missing_flair"}:
                continue
            values.setdefault(row["patient_id"], {})[row["condition"]] = float(row["dice"])
    return values


def select_patients(metrics):
    patient_ids = sorted(metrics)
    full = {patient_id: metrics[patient_id]["multimodal_full"] for patient_id in patient_ids}
    median_value = float(np.median(list(full.values())))
    candidates = [
        (
            "Median all-modality Dice",
            min(patient_ids, key=lambda patient_id: abs(full[patient_id] - median_value)),
        ),
        (
            "Largest all-modality gain over FLAIR-only",
            max(
                patient_ids,
                key=lambda patient_id: full[patient_id] - metrics[patient_id]["flair_only"],
            ),
        ),
        ("Lowest all-modality Dice", min(patient_ids, key=full.get)),
    ]
    selected = []
    used = set()
    for rule, patient_id in candidates:
        if patient_id in used:
            alternatives = sorted(
                (item for item in patient_ids if item not in used),
                key=lambda item: full[item],
            )
            patient_id = alternatives[0]
            rule += " (next unique case)"
        selected.append((rule, patient_id))
        used.add(patient_id)
    return selected


def display_image(image: np.ndarray) -> np.ndarray:
    nonzero = image[image != 0]
    if nonzero.size == 0:
        return np.zeros_like(image)
    lower, upper = np.percentile(nonzero, [1, 99])
    if upper <= lower:
        upper = lower + 1
    return np.clip((image - lower) / (upper - lower), 0, 1)


def show_overlay(axis, base, mask, color, title):
    axis.imshow(base, cmap="gray", vmin=0, vmax=1)
    overlay = np.zeros((*mask.shape, 4), dtype=float)
    overlay[mask] = (*color, 0.55)
    axis.imshow(overlay)
    axis.set_title(title, fontsize=10)
    axis.axis("off")


def main() -> None:
    args = parse_args()
    if args.device == "cpu" and os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError('CPU execution requires CUDA_VISIBLE_DEVICES=""')
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    device = torch.device(args.device)
    metrics = read_metrics(args.metrics)
    selected = select_patients(metrics)
    flair_model = load_model(args.flair_checkpoint, "flair", 1, device)
    multimodal_model = load_model(args.multimodal_checkpoint, "multimodal", 4, device)
    flair_data = BraTSSliceDataset(args.audit, args.split, "test", "flair")
    multimodal_data = BraTSSliceDataset(args.audit, args.split, "test", "multimodal")

    figure, axes = plt.subplots(
        len(selected), 5, figsize=(15, 9), constrained_layout=True
    )
    metadata = []
    with torch.inference_mode():
        for row_index, (rule, patient_id) in enumerate(selected):
            flair_volume, mask_volume = flair_data._load_patient(patient_id)
            multimodal_volume, _ = multimodal_data._load_patient(patient_id)
            areas = mask_volume.sum(axis=(0, 1))
            slice_index = int(np.argmax(areas))
            truth = mask_volume[:, :, slice_index].astype(bool)
            base = display_image(flair_volume[0, :, :, slice_index])

            flair_input = torch.from_numpy(
                np.ascontiguousarray(flair_volume[:, :, :, slice_index][None])
            ).to(device)
            multimodal_input = torch.from_numpy(
                np.ascontiguousarray(multimodal_volume[:, :, :, slice_index][None])
            ).to(device)
            missing_flair_input = multimodal_input.clone()
            missing_flair_input[:, 3] = 0

            flair_prediction = (
                torch.sigmoid(flair_model(flair_input))[0, 0] >= args.threshold
            ).cpu().numpy()
            full_prediction = (
                torch.sigmoid(multimodal_model(multimodal_input))[0, 0] >= args.threshold
            ).cpu().numpy()
            missing_flair_prediction = (
                torch.sigmoid(multimodal_model(missing_flair_input))[0, 0]
                >= args.threshold
            ).cpu().numpy()

            axes[row_index, 0].imshow(base, cmap="gray", vmin=0, vmax=1)
            axes[row_index, 0].set_title(
                f"FLAIR\n{patient_id}\nslice {slice_index}", fontsize=10
            )
            axes[row_index, 0].axis("off")
            show_overlay(axes[row_index, 1], base, truth, (0.20, 0.80, 0.35), "Ground truth")
            show_overlay(
                axes[row_index, 2],
                base,
                flair_prediction,
                (0.25, 0.55, 1.00),
                f"FLAIR only\npatient Dice {metrics[patient_id]['flair_only']:.3f}",
            )
            show_overlay(
                axes[row_index, 3],
                base,
                full_prediction,
                (0.95, 0.35, 0.20),
                f"All modalities\npatient Dice {metrics[patient_id]['multimodal_full']:.3f}",
            )
            show_overlay(
                axes[row_index, 4],
                base,
                missing_flair_prediction,
                (0.70, 0.25, 0.80),
                f"Missing FLAIR\npatient Dice "
                f"{metrics[patient_id]['multimodal_missing_flair']:.3f}",
            )
            axes[row_index, 0].set_ylabel(rule, fontsize=10)
            metadata.append(
                {
                    "selection_rule": rule,
                    "patient_id": patient_id,
                    "slice_index": slice_index,
                    "slice_rule": "largest whole-tumor ground-truth area",
                    "patient_level_dice": metrics[patient_id],
                }
            )

    figure.suptitle(
        "BraTS 2018 held-out examples selected by predefined result rules",
        fontsize=15,
        fontweight="bold",
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    figure_path = args.output_dir / "qualitative_test_examples.png"
    figure.savefig(figure_path, dpi=180, bbox_inches="tight")
    plt.close(figure)
    metadata_path = args.output_dir / "qualitative_test_examples.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metadata, indent=2))
    print(f"Saved {figure_path}")
    print(f"Saved {metadata_path}")
    print("PASS: qualitative examples were selected by documented rules.")


if __name__ == "__main__":
    main()
