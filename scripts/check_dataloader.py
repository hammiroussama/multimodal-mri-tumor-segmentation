#!/usr/bin/env python3
"""CPU-only integrity check for the BraTS slice loader."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from multimodal_segmentation import BraTSSliceDataset  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", type=Path, default=Path("manifests/brats2018_audit.json"))
    parser.add_argument("--split", type=Path, default=Path("manifests/brats2018_seed42.json"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError('Run this check with CUDA_VISIBLE_DEVICES=""')
    if torch.cuda.is_available():
        raise RuntimeError("A GPU is visible during the CPU-only data check")

    datasets = {}
    for partition in ("train", "validation", "test"):
        datasets[(partition, "multimodal")] = BraTSSliceDataset(
            args.audit, args.split, partition, "multimodal"
        )
    datasets[("train", "flair")] = BraTSSliceDataset(
        args.audit, args.split, "train", "flair"
    )

    patient_sets = {
        partition: set(datasets[(partition, "multimodal")].patient_ids)
        for partition in ("train", "validation", "test")
    }
    assert patient_sets["train"].isdisjoint(patient_sets["validation"])
    assert patient_sets["train"].isdisjoint(patient_sets["test"])
    assert patient_sets["validation"].isdisjoint(patient_sets["test"])

    summaries = [dataset.summary for dataset in datasets.values()]
    print(json.dumps(summaries, indent=2))

    for key in (("train", "multimodal"), ("train", "flair")):
        loader = DataLoader(datasets[key], batch_size=2, shuffle=False, num_workers=0)
        batch = next(iter(loader))
        expected_channels = 4 if key[1] == "multimodal" else 1
        assert tuple(batch["image"].shape) == (2, expected_channels, 240, 240)
        assert tuple(batch["mask"].shape) == (2, 1, 240, 240)
        assert batch["image"].dtype == torch.float32
        assert batch["mask"].dtype == torch.float32
        assert set(torch.unique(batch["mask"]).tolist()).issubset({0.0, 1.0})
        assert torch.isfinite(batch["image"]).all()
        print(
            f"PASS: {key[1]} batch image={tuple(batch['image'].shape)} "
            f"mask={tuple(batch['mask'].shape)}"
        )

    print("PASS: train, validation, and test patients are mutually exclusive.")
    print("PASS: whole-tumor masks are binary and all image values are finite.")
    print("PASS: the BraTS data pipeline works without GPU access.")


if __name__ == "__main__":
    main()
