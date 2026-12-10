"""Patient-safe, slice-based loading for the audited BraTS 2018 dataset."""

from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from pathlib import Path
from typing import Literal

import nibabel as nib
import numpy as np
import torch
from torch.utils.data import Dataset

MODALITIES = ("t1", "t1ce", "t2", "flair")


def _stable_fraction(text: str, seed: int) -> float:
    digest = hashlib.sha256(f"{seed}:{text}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / float(2**64)


def _normalise_nonzero(volume: np.ndarray) -> np.ndarray:
    volume = volume.astype(np.float32, copy=False)
    foreground = volume != 0
    output = np.zeros_like(volume, dtype=np.float32)
    if foreground.any():
        values = volume[foreground]
        std = float(values.std())
        if std < 1e-6:
            std = 1.0
        output[foreground] = (values - float(values.mean())) / std
    return output


class BraTSSliceDataset(Dataset):
    """Load 2D axial BraTS slices from an audited patient-level split.

    FLAIR-only and four-modality inputs share the same patient and slice index.
    The segmentation target is whole tumor: every nonzero BraTS label is positive.
    """

    def __init__(
        self,
        audit_path: str | Path,
        split_path: str | Path,
        partition: Literal["train", "validation", "test"],
        input_mode: Literal["flair", "multimodal"] = "multimodal",
        background_keep_fraction: float = 0.25,
        seed: int = 42,
        cache_patients: int = 1,
        max_patients: int | None = None,
    ) -> None:
        if partition not in {"train", "validation", "test"}:
            raise ValueError(f"Unknown partition: {partition}")
        if input_mode not in {"flair", "multimodal"}:
            raise ValueError(f"Unknown input mode: {input_mode}")
        if not 0 <= background_keep_fraction <= 1:
            raise ValueError("background_keep_fraction must be between 0 and 1")

        audit = json.loads(Path(audit_path).read_text(encoding="utf-8"))
        split = json.loads(Path(split_path).read_text(encoding="utf-8"))
        patient_ids = list(split["splits"][partition])
        if max_patients is not None:
            if max_patients <= 0:
                raise ValueError("max_patients must be positive")
            patient_ids = patient_ids[:max_patients]
        records = {item["patient_id"]: item for item in audit["patients"]}

        missing = sorted(set(patient_ids) - records.keys())
        if missing:
            raise RuntimeError(f"Split patients missing from audit: {missing[:5]}")

        self.partition = partition
        self.input_mode = input_mode
        self.modalities = ("flair",) if input_mode == "flair" else MODALITIES
        self.patient_ids = patient_ids
        self.records = {patient_id: records[patient_id] for patient_id in patient_ids}
        self.cache_patients = max(0, int(cache_patients))
        self._cache: OrderedDict[str, tuple[np.ndarray, np.ndarray]] = OrderedDict()
        self.samples: list[tuple[str, int, bool]] = []

        for patient_id in patient_ids:
            record = self.records[patient_id]
            if not record.get("complete") or not record.get("aligned"):
                raise RuntimeError(f"Patient is incomplete or misaligned: {patient_id}")
            segmentation = np.asarray(
                nib.load(record["files"]["seg"]).dataobj,
                dtype=np.uint8,
            )
            brain_source = np.asarray(
                nib.load(record["files"]["flair"]).dataobj,
                dtype=np.float32,
            )
            for slice_index in range(segmentation.shape[2]):
                has_tumor = bool(np.any(segmentation[:, :, slice_index] != 0))
                has_brain = bool(np.any(brain_source[:, :, slice_index] != 0))
                if not has_brain:
                    continue
                keep = True
                if partition == "train" and not has_tumor:
                    key = f"{patient_id}:{slice_index}"
                    keep = _stable_fraction(key, seed) < background_keep_fraction
                if keep:
                    self.samples.append((patient_id, slice_index, has_tumor))

        if not self.samples:
            raise RuntimeError(f"No slices found for partition {partition}")

    def __len__(self) -> int:
        return len(self.samples)

    def _load_patient(self, patient_id: str) -> tuple[np.ndarray, np.ndarray]:
        if patient_id in self._cache:
            self._cache.move_to_end(patient_id)
            return self._cache[patient_id]

        record = self.records[patient_id]
        channels = [
            _normalise_nonzero(
                np.asarray(nib.load(record["files"][name]).dataobj, dtype=np.float32)
            )
            for name in self.modalities
        ]
        image = np.stack(channels, axis=0)
        mask = (
            np.asarray(nib.load(record["files"]["seg"]).dataobj, dtype=np.uint8) != 0
        ).astype(np.float32)

        if self.cache_patients:
            self._cache[patient_id] = (image, mask)
            while len(self._cache) > self.cache_patients:
                self._cache.popitem(last=False)
        return image, mask

    def __getitem__(self, index: int) -> dict[str, object]:
        patient_id, slice_index, has_tumor = self.samples[index]
        image_volume, mask_volume = self._load_patient(patient_id)
        image = np.ascontiguousarray(image_volume[:, :, :, slice_index])
        mask = np.ascontiguousarray(mask_volume[:, :, slice_index][None, ...])
        return {
            "image": torch.from_numpy(image),
            "mask": torch.from_numpy(mask),
            "patient_id": patient_id,
            "slice_index": slice_index,
            "has_tumor": has_tumor,
        }

    @property
    def summary(self) -> dict[str, object]:
        tumor_slices = sum(has_tumor for _, _, has_tumor in self.samples)
        return {
            "partition": self.partition,
            "input_mode": self.input_mode,
            "modalities": list(self.modalities),
            "patients": len(self.patient_ids),
            "slices": len(self.samples),
            "tumor_slices": tumor_slices,
            "brain_only_slices": len(self.samples) - tumor_slices,
        }
