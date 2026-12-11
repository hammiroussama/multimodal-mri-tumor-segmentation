#!/usr/bin/env python3
"""Streamlit research demo for the BraTS modality study."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import streamlit as st
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from multimodal_segmentation.data import MODALITIES, _normalise_nonzero  # noqa: E402
from multimodal_segmentation.modeling import build_unet  # noqa: E402

AUDIT_PATH = PROJECT_ROOT / "manifests/brats2018_audit.json"
SPLIT_PATH = PROJECT_ROOT / "manifests/brats2018_seed42.json"
METRICS_PATH = PROJECT_ROOT / "artifacts/final_test_seed42/per_patient_metrics.csv"
FLAIR_CHECKPOINT = PROJECT_ROOT / "artifacts/flair_seed42/best.pt"
MULTIMODAL_CHECKPOINT = PROJECT_ROOT / "artifacts/multimodal_seed42/best.pt"

CONDITIONS = {
    "FLAIR only": ("flair_only", None),
    "All modalities": ("multimodal_full", None),
    "Multimodal — missing T1": ("multimodal_missing_t1", 0),
    "Multimodal — missing T1CE": ("multimodal_missing_t1ce", 1),
    "Multimodal — missing T2": ("multimodal_missing_t2", 2),
    "Multimodal — missing FLAIR": ("multimodal_missing_flair", 3),
}


@st.cache_resource
def load_model(path: str, mode: str, channels: int, device_name: str):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["input_mode"] != mode or checkpoint["in_channels"] != channels:
        raise RuntimeError(f"Checkpoint configuration mismatch: {path}")
    model = build_unet(channels)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    return model.to(torch.device(device_name)).eval(), checkpoint


@st.cache_data
def load_project_index():
    audit = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
    split = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    records = {item["patient_id"]: item for item in audit["patients"]}
    patient_ids = split["splits"]["test"]
    metrics = {}
    with METRICS_PATH.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            metrics.setdefault(row["patient_id"], {})[row["condition"]] = {
                "dice": float(row["dice"]),
                "iou": float(row["iou"]),
            }
    return records, patient_ids, metrics


@st.cache_data(max_entries=3)
def load_patient(patient_id: str, record_json: str):
    record = json.loads(record_json)
    volumes = [
        _normalise_nonzero(
            np.asarray(nib.load(record["files"][modality]).dataobj, dtype=np.float32)
        )
        for modality in MODALITIES
    ]
    image = np.stack(volumes, axis=0)
    mask = (
        np.asarray(nib.load(record["files"]["seg"]).dataobj, dtype=np.uint8) != 0
    )
    return image, mask


def display_image(image):
    values = image[image != 0]
    if values.size == 0:
        return np.zeros_like(image)
    lower, upper = np.percentile(values, [1, 99])
    return np.clip((image - lower) / max(upper - lower, 1e-6), 0, 1)


def overlay(base, mask, color):
    rgb = np.repeat(base[..., None], 3, axis=2)
    color_array = np.asarray(color, dtype=float)
    rgb[mask] = 0.45 * rgb[mask] + 0.55 * color_array
    return np.clip(rgb, 0, 1)


def scores(prediction, target):
    intersection = float(np.logical_and(prediction, target).sum())
    pred_sum = float(prediction.sum())
    target_sum = float(target.sum())
    dice = (2 * intersection + 1e-6) / (pred_sum + target_sum + 1e-6)
    iou = (intersection + 1e-6) / (pred_sum + target_sum - intersection + 1e-6)
    return dice, iou


def main():
    st.set_page_config(page_title="MRI Modality Segmentation Study", layout="wide")
    st.title("Multimodal MRI Tumor Segmentation")
    st.caption("BraTS 2018 · 2D U-Net · whole-tumor research study")
    st.info(
        "Research demonstration only. The models and outputs are not clinically validated "
        "and must not be used for diagnosis or treatment decisions."
    )

    required = [AUDIT_PATH, SPLIT_PATH, METRICS_PATH, FLAIR_CHECKPOINT, MULTIMODAL_CHECKPOINT]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        st.error("Missing local project artifacts:\n" + "\n".join(missing))
        st.stop()

    records, patient_ids, metrics = load_project_index()
    device_name = "cuda" if torch.cuda.is_available() else "cpu"
    with st.sidebar:
        st.header("Experiment")
        patient_id = st.selectbox("Held-out patient", patient_ids)
        condition_label = st.selectbox("Input condition", list(CONDITIONS))
        st.write(f"Runtime: **{device_name.upper()}**")
        st.write("Threshold: **0.50**")
        st.write("Test patients: **44**")

    condition, missing_index = CONDITIONS[condition_label]
    image, mask = load_patient(patient_id, json.dumps(records[patient_id], sort_keys=True))
    default_slice = int(np.argmax(mask.sum(axis=(0, 1))))
    slice_index = st.slider(
        "Axial slice",
        min_value=0,
        max_value=mask.shape[2] - 1,
        value=default_slice,
    )

    if condition == "flair_only":
        model, checkpoint = load_model(str(FLAIR_CHECKPOINT), "flair", 1, device_name)
        model_input = image[3:4, :, :, slice_index]
    else:
        model, checkpoint = load_model(
            str(MULTIMODAL_CHECKPOINT), "multimodal", 4, device_name
        )
        model_input = image[:, :, :, slice_index].copy()
        if missing_index is not None:
            model_input[missing_index] = 0

    tensor = torch.from_numpy(np.ascontiguousarray(model_input[None])).to(device_name)
    with torch.inference_mode():
        prediction = (torch.sigmoid(model(tensor))[0, 0] >= 0.5).cpu().numpy()

    truth = mask[:, :, slice_index]
    flair = display_image(image[3, :, :, slice_index])
    slice_dice, slice_iou = scores(prediction, truth)
    patient_result = metrics[patient_id][condition]

    metric_columns = st.columns(4)
    metric_columns[0].metric("Patient Dice", f"{patient_result['dice']:.3f}")
    metric_columns[1].metric("Patient IoU", f"{patient_result['iou']:.3f}")
    metric_columns[2].metric("Current-slice Dice", f"{slice_dice:.3f}")
    metric_columns[3].metric("Selected checkpoint", f"Epoch {checkpoint['epoch']}")

    columns = st.columns(3)
    columns[0].image(flair, caption=f"FLAIR · axial slice {slice_index}", use_container_width=True)
    columns[1].image(
        overlay(flair, truth, (0.20, 0.85, 0.35)),
        caption="Ground-truth whole tumor",
        use_container_width=True,
    )
    columns[2].image(
        overlay(flair, prediction, (0.95, 0.35, 0.20)),
        caption=f"Prediction · {condition_label}",
        use_container_width=True,
    )

    with st.expander("How to interpret this demo"):
        st.write(
            "Patient-level metrics are reconstructed across all brain-containing slices. "
            "The current-slice score describes only the displayed slice. Missing-modality "
            "conditions zero one normalized input channel without retraining the model."
        )


if __name__ == "__main__":
    main()
