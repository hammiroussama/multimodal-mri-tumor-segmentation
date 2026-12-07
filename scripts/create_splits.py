#!/usr/bin/env python3
"""Create deterministic, mutually exclusive patient splits."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-fraction", type=float, default=0.70)
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    audit = json.loads(args.audit.read_text(encoding="utf-8"))
    patients = sorted(item["patient_id"] for item in audit["patients"] if item["complete"])
    if not patients:
        raise RuntimeError("The audit contains no complete patients.")
    if args.train_fraction <= 0 or args.validation_fraction <= 0:
        raise ValueError("Split fractions must be positive.")
    if args.train_fraction + args.validation_fraction >= 1:
        raise ValueError("Train and validation fractions must sum to less than one.")

    random.Random(args.seed).shuffle(patients)
    n_total = len(patients)
    n_train = int(n_total * args.train_fraction)
    n_validation = int(n_total * args.validation_fraction)
    splits = {
        "train": sorted(patients[:n_train]),
        "validation": sorted(patients[n_train : n_train + n_validation]),
        "test": sorted(patients[n_train + n_validation :]),
    }

    sets = {name: set(values) for name, values in splits.items()}
    assert not (sets["train"] & sets["validation"])
    assert not (sets["train"] & sets["test"])
    assert not (sets["validation"] & sets["test"])
    assert sum(map(len, sets.values())) == n_total

    payload = {
        "seed": args.seed,
        "source_audit": str(args.audit),
        "patient_count": n_total,
        "counts": {name: len(values) for name, values in splits.items()},
        "splits": splits,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload["counts"], indent=2))
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()

