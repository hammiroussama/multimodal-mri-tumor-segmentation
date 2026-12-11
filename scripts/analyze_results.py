#!/usr/bin/env python3
"""Create paired bootstrap summaries and a portfolio-ready test figure."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ORDER = [
    "flair_only",
    "multimodal_full",
    "multimodal_missing_t1",
    "multimodal_missing_t1ce",
    "multimodal_missing_t2",
    "multimodal_missing_flair",
]

LABELS = {
    "flair_only": "FLAIR only",
    "multimodal_full": "All modalities",
    "multimodal_missing_t1": "Missing T1",
    "multimodal_missing_t1ce": "Missing T1CE",
    "multimodal_missing_t2": "Missing T2",
    "multimodal_missing_flair": "Missing FLAIR",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def percentile_interval(values: np.ndarray) -> tuple[float, float]:
    lower, upper = np.percentile(values, [2.5, 97.5])
    return float(lower), float(upper)


def main() -> None:
    args = parse_args()
    if args.bootstrap_samples <= 0:
        raise ValueError("bootstrap-samples must be positive")

    by_condition: dict[str, dict[str, dict[str, float]]] = {}
    with args.metrics.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            condition = row["condition"]
            patient_id = row["patient_id"]
            by_condition.setdefault(condition, {})[patient_id] = {
                "dice": float(row["dice"]),
                "iou": float(row["iou"]),
            }

    if set(by_condition) != set(ORDER):
        raise RuntimeError(f"Unexpected conditions: {sorted(by_condition)}")
    patient_ids = sorted(by_condition["multimodal_full"])
    if any(sorted(by_condition[condition]) != patient_ids for condition in ORDER):
        raise RuntimeError("Conditions do not contain identical patient IDs")

    rng = np.random.default_rng(args.seed)
    indices = rng.integers(
        0,
        len(patient_ids),
        size=(args.bootstrap_samples, len(patient_ids)),
    )
    arrays = {
        condition: np.asarray(
            [by_condition[condition][patient_id]["dice"] for patient_id in patient_ids],
            dtype=float,
        )
        for condition in ORDER
    }
    full = arrays["multimodal_full"]

    summaries = []
    for condition in ORDER:
        values = arrays[condition]
        bootstrap_means = values[indices].mean(axis=1)
        delta = values - full
        bootstrap_delta = delta[indices].mean(axis=1)
        mean_ci = percentile_interval(bootstrap_means)
        delta_ci = percentile_interval(bootstrap_delta)
        summaries.append(
            {
                "condition": condition,
                "label": LABELS[condition],
                "patients": len(patient_ids),
                "mean_dice": float(values.mean()),
                "std_dice": float(values.std(ddof=1)),
                "mean_dice_ci95_lower": mean_ci[0],
                "mean_dice_ci95_upper": mean_ci[1],
                "mean_paired_delta_vs_full": float(delta.mean()),
                "paired_delta_ci95_lower": delta_ci[0],
                "paired_delta_ci95_upper": delta_ci[1],
            }
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "test_bootstrap_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)

    json_path = args.output_dir / "test_bootstrap_summary.json"
    json_path.write_text(
        json.dumps(
            {
                "partition": "test",
                "patients": len(patient_ids),
                "bootstrap_samples": args.bootstrap_samples,
                "seed": args.seed,
                "confidence_interval": "paired patient bootstrap percentile 95%",
                "results": summaries,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    figure, axes = plt.subplots(1, 2, figsize=(13, 5.2), constrained_layout=True)
    colors = ["#4C78A8", "#2A9D8F", "#9C755F", "#E9C46A", "#F4A261", "#E76F51"]
    x = np.arange(len(ORDER))
    means = np.asarray([item["mean_dice"] for item in summaries])
    lower = means - np.asarray([item["mean_dice_ci95_lower"] for item in summaries])
    upper = np.asarray([item["mean_dice_ci95_upper"] for item in summaries]) - means
    axes[0].bar(x, means, color=colors, width=0.72)
    axes[0].errorbar(x, means, yerr=[lower, upper], fmt="none", color="#1F2933", capsize=4)
    axes[0].set_xticks(x, [LABELS[item] for item in ORDER], rotation=35, ha="right")
    axes[0].set_ylabel("Patient-level whole-tumor Dice")
    axes[0].set_ylim(0, 1)
    axes[0].set_title("Held-out test performance")
    axes[0].grid(axis="y", alpha=0.25)

    axes[1].scatter(
        arrays["flair_only"],
        arrays["multimodal_full"],
        color="#2A9D8F",
        alpha=0.8,
        edgecolor="white",
        linewidth=0.5,
    )
    axes[1].plot([0, 1], [0, 1], linestyle="--", color="#6B7280", linewidth=1)
    axes[1].set_xlim(0, 1)
    axes[1].set_ylim(0, 1)
    axes[1].set_xlabel("FLAIR-only Dice")
    axes[1].set_ylabel("All-modality Dice")
    axes[1].set_title("Paired results across 44 test patients")
    axes[1].grid(alpha=0.25)

    figure.suptitle("BraTS 2018 whole-tumor segmentation", fontsize=15, fontweight="bold")
    figure_path = args.output_dir / "test_results.png"
    figure.savefig(figure_path, dpi=180, bbox_inches="tight")
    plt.close(figure)

    print(json.dumps(summaries, indent=2))
    print(f"Saved {csv_path}")
    print(f"Saved {json_path}")
    print(f"Saved {figure_path}")
    print("PASS: paired test analysis completed without re-running inference.")


if __name__ == "__main__":
    main()
