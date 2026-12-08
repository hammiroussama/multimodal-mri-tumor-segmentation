#!/usr/bin/env python3
"""Create deterministic, mutually exclusive patient splits."""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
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
    complete_records = [item for item in audit["patients"] if item["complete"]]
    if not complete_records:
        raise RuntimeError("The audit contains no complete patients.")
    if args.train_fraction <= 0 or args.validation_fraction <= 0:
        raise ValueError("Split fractions must be positive.")
    if args.train_fraction + args.validation_fraction >= 1:
        raise ValueError("Train and validation fractions must sum to less than one.")

    grouped: dict[str, list[str]] = defaultdict(list)
    for item in complete_records:
        grouped[str(item.get("group", "ungrouped"))].append(item["patient_id"])

    splits: dict[str, list[str]] = {"train": [], "validation": [], "test": []}
    for group, patients in sorted(grouped.items()):
        patients = sorted(patients)
        random.Random(f"{args.seed}:{group}").shuffle(patients)
        n_group = len(patients)
        n_train = int(n_group * args.train_fraction)
        n_validation = int(n_group * args.validation_fraction)
        splits["train"].extend(patients[:n_train])
        splits["validation"].extend(patients[n_train : n_train + n_validation])
        splits["test"].extend(patients[n_train + n_validation :])
    splits = {name: sorted(values) for name, values in splits.items()}
    n_total = len(complete_records)

    sets = {name: set(values) for name, values in splits.items()}
    assert not (sets["train"] & sets["validation"])
    assert not (sets["train"] & sets["test"])
    assert not (sets["validation"] & sets["test"])
    assert sum(map(len, sets.values())) == n_total

    payload = {
        "seed": args.seed,
        "source_audit": str(args.audit),
        "patient_count": n_total,
        "groups": {name: len(values) for name, values in sorted(grouped.items())},
        "counts": {name: len(values) for name, values in splits.items()},
        "splits": splits,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload["counts"], indent=2))
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()

