#!/usr/bin/env python3
"""Audit BraTS patient folders without modifying the dataset."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import nibabel as nib
import numpy as np

ALIASES = {
    "t1": ("t1n", "t1"),
    "t1ce": ("t1c", "t1ce"),
    "t2": ("t2w", "t2"),
    "flair": ("t2f", "flair"),
    "seg": ("seg",),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def find_file(folder: Path, aliases: tuple[str, ...]) -> Path | None:
    files = list(folder.glob("*.nii")) + list(folder.glob("*.nii.gz"))
    for alias in aliases:
        matches = [path for path in files if path.name.removesuffix(".gz").removesuffix(".nii").lower().endswith(f"-{alias}") or path.name.removesuffix(".gz").removesuffix(".nii").lower().endswith(f"_{alias}")]
        if len(matches) == 1:
            return matches[0]
    return None


def main() -> None:
    args = parse_args()
    if not args.data_root.is_dir():
        raise FileNotFoundError(args.data_root)

    records = []
    label_counts: Counter[int] = Counter()
    shape_counts: Counter[str] = Counter()

    patient_folders = sorted(
        folder
        for folder in args.data_root.rglob("*")
        if folder.is_dir()
        and (list(folder.glob("*.nii")) or list(folder.glob("*.nii.gz")))
    )
    for folder in patient_folders:
        located = {name: find_file(folder, aliases) for name, aliases in ALIASES.items()}
        complete = all(located.values())
        relative = folder.relative_to(args.data_root)
        group = relative.parts[0] if len(relative.parts) > 1 else "ungrouped"
        record: dict[str, object] = {
            "patient_id": folder.name,
            "relative_path": str(relative),
            "group": group,
            "complete": complete,
            "files": {name: str(path) if path else None for name, path in located.items()},
        }
        if complete:
            images = {name: nib.load(str(path)) for name, path in located.items()}
            shapes = {name: list(image.shape) for name, image in images.items()}
            affines = {name: np.asarray(image.affine) for name, image in images.items()}
            reference_shape = shapes["seg"]
            aligned = all(shape == reference_shape for shape in shapes.values()) and all(
                np.allclose(affine, affines["seg"], atol=1e-4) for affine in affines.values()
            )
            labels = sorted(int(value) for value in np.unique(images["seg"].get_fdata()))
            record.update({"shapes": shapes, "aligned": aligned, "labels": labels})
            shape_counts[str(tuple(reference_shape))] += 1
            label_counts.update(labels)
        records.append(record)

    summary = {
        "data_root": str(args.data_root.resolve()),
        "patient_count": len(records),
        "complete_patient_count": sum(bool(item["complete"]) for item in records),
        "aligned_patient_count": sum(bool(item.get("aligned")) for item in records),
        "observed_labels": sorted(label_counts),
        "label_patient_occurrences": dict(sorted(label_counts.items())),
        "shape_counts": dict(shape_counts),
        "patients": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in summary.items() if key != "patients"}, indent=2))
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()

