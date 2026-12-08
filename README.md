# Multimodal MRI Segmentation Study

This project studies how MRI modality choice affects brain-tumor segmentation. The core comparison uses the same patient split and training procedure for a FLAIR-only 2D U-Net and a four-modality model using T1, post-contrast T1, T2, and FLAIR. I will also test how the multimodal model behaves when one input modality is unexpectedly missing.

The first target is **whole tumor segmentation** on labeled BraTS 2018 glioma cases already available on the server. This keeps the initial experiment focused while preserving the main research question: how much does multimodal input help, and which missing modality causes the largest degradation?

## Planned comparison

| Condition | Input channels | Purpose |
|---|---:|---|
| FLAIR baseline | 1 | Establish a strong single-modality reference for whole tumor |
| Full multimodal | 4 | Measure the gain from combining T1, T1ce, T2, and FLAIR |
| Missing T1 | 4, with normalized T1 set to zero | Test sensitivity to unavailable T1 |
| Missing T1ce | 4, with normalized T1ce set to zero | Test sensitivity to unavailable post-contrast T1 |
| Missing T2 | 4, with normalized T2 set to zero | Test sensitivity to unavailable T2 |
| Missing FLAIR | 4, with normalized FLAIR set to zero | Test sensitivity to unavailable FLAIR |

Missing-modality tests evaluate the same full model without retraining. An optional later experiment will train with modality dropout and measure whether robustness improves.

## Evaluation protocol

- Split once by patient with seed 42; no patient can appear in more than one partition.
- Use only the training partition to fit models and the validation partition to select checkpoints.
- Keep the labeled held-out partition untouched until configurations are fixed.
- Reconstruct full patient volumes from 2D predictions before computing metrics.
- Report patient-level Dice and IoU distributions, not only slice averages.
- Define whole tumor as every nonzero segmentation label.
- State the empty-mask policy explicitly in the evaluation report.
- Include learning curves, qualitative overlays, and poor cases.

## Initial technical scope

- 2D axial U-Net implemented with MONAI/PyTorch.
- Per-patient, per-modality z-score normalization over nonzero brain voxels.
- Consistent spatial cropping or padding for images and masks.
- Nearest-neighbor interpolation for masks whenever resizing is required.
- Mixed precision where supported.
- 3D models and subregion segmentation are optional extensions after the core study is complete.

## Repository structure

```text
configs/       Experiment definitions
manifests/     Deterministic patient split identifiers and audit summaries
reports/       Metrics, figures, and written analysis
scripts/       Dataset inspection, split generation, training, and evaluation entry points
src/           Reusable preprocessing, data, model, and metric code
demo/          Visual comparison application
tests/         Focused checks for data alignment, splits, labels, and inference
```

The BraTS 2018 dataset is reused read-only from its existing server location and is never committed to this repository. Its segmentation labels are background `0`, necrotic/non-enhancing tumor `1`, edema `2`, and enhancing tumor `4`; whole tumor is defined as every nonzero label. This project is a research prototype and is not a clinically validated diagnostic system.

## Current status

- [x] Research question and minimum experimental scope defined.
- [x] Patient-level split policy defined.
- [x] Dataset audit and split-generation utilities created.
- [x] Existing BraTS 2018 data source identified on the server.
- [ ] Dataset audit passed.
- [ ] FLAIR baseline trained and evaluated.
- [ ] Full multimodal model trained and evaluated.
- [ ] Missing-modality ablation completed.
- [ ] Visual demo and final report completed.

