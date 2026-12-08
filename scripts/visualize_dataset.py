#!/usr/bin/env python3
"""Create a reproducible BraTS modality and mask gallery."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--partition", choices=("train", "validation", "test"), default="validation")
    parser.add_argument("--patients-per-group", type=int, default=2)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def display_image(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image, dtype=np.float32)
    foreground = image[image != 0]
    if foreground.size == 0:
        return np.zeros_like(image)
    low, high = np.percentile(foreground, (1, 99))
    if high <= low:
        return np.zeros_like(image)
    return np.clip((image - low) / (high - low), 0, 1)


def largest_tumor_slice(mask: np.ndarray) -> int:
    binary = mask != 0
    areas = binary.sum(axis=(0, 1))
    return int(np.argmax(areas))


def main() -> None:
    args = parse_args()
    if args.patients_per_group < 1:
        raise ValueError("--patients-per-group must be positive")

    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    split = json.loads(args.split.read_text(encoding="utf-8"))
    partition_ids = set(split["splits"][args.partition])
    records = {
        item["patient_id"]: item
        for item in audit["patients"]
        if item["complete"] and item["patient_id"] in partition_ids
    }
    if set(records) != partition_ids:
        missing = sorted(partition_ids - set(records))
        raise RuntimeError(f"Split patients missing from audit: {missing}")

    by_group: dict[str, list[dict]] = defaultdict(list)
    for record in records.values():
        by_group[record["group"]].append(record)

    selected = []
    for group, group_records in sorted(by_group.items()):
        selected.extend(sorted(group_records, key=lambda item: item["patient_id"])[: args.patients_per_group])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "partition": args.partition,
        "selection_rule": "first patient IDs alphabetically within each grade group",
        "slice_rule": "axial slice with largest nonzero ground-truth area",
        "patients": [],
    }

    for record in selected:
        arrays = {
            name: np.asarray(nib.load(path).dataobj)
            for name, path in record["files"].items()
        }
        mask = arrays["seg"]
        slice_index = largest_tumor_slice(mask)
        mask_slice = np.rot90(mask[:, :, slice_index])
        binary_mask = mask_slice != 0

        fig, axes = plt.subplots(2, 3, figsize=(15, 10), constrained_layout=True)
        modalities = ("flair", "t1", "t1ce", "t2")
        for axis, modality in zip(axes.flat[:4], modalities):
            image = np.rot90(arrays[modality][:, :, slice_index])
            axis.imshow(display_image(image), cmap="gray", vmin=0, vmax=1)
            axis.set_title(modality.upper())
            axis.axis("off")

        axes.flat[4].imshow(mask_slice, cmap="viridis", vmin=0, vmax=4, interpolation="nearest")
        axes.flat[4].set_title("Ground-truth labels")
        axes.flat[4].axis("off")

        flair = np.rot90(arrays["flair"][:, :, slice_index])
        axes.flat[5].imshow(display_image(flair), cmap="gray", vmin=0, vmax=1)
        axes.flat[5].imshow(np.ma.masked_where(~binary_mask, binary_mask), cmap="autumn", alpha=0.45)
        axes.flat[5].set_title("Whole-tumor overlay")
        axes.flat[5].axis("off")

        fig.suptitle(
            f"{record['patient_id']} | {record['group']} | axial slice {slice_index}",
            fontsize=16,
        )
        output = args.output_dir / f"{record['patient_id']}_modalities.png"
        fig.savefig(output, dpi=160, bbox_inches="tight")
        plt.close(fig)

        report["patients"].append(
            {
                "patient_id": record["patient_id"],
                "group": record["group"],
                "slice_index": slice_index,
                "whole_tumor_pixels": int(binary_mask.sum()),
                "figure": str(output),
            }
        )
        print(f"Saved {output}")

    report_path = args.output_dir / "gallery_metadata.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {report_path}")


if __name__ == "__main__":
    main()

