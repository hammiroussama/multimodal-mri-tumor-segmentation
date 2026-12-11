# Multimodal MRI Tumor Segmentation

I built this project to answer a practical question: **how much do multiple MRI modalities help with brain-tumor segmentation, and what happens when one of them is missing?**

I trained two 2D U-Net models on BraTS 2018: a FLAIR-only baseline and a model using FLAIR, T1, T1CE, and T2 together. I evaluated both models on the same 44 held-out patients, then removed one modality at a time from the multimodal model.

The four-modality model reached a mean whole-tumor Dice of **0.8538**, compared with **0.8459** for FLAIR alone. The difference was small, and its paired confidence interval crossed zero. The missing-modality tests gave a clearer result: the model depended heavily on FLAIR and, to a lesser extent, T2.

![Interactive segmentation demo](docs/images/demo_multimodal.png)

## What I found

- All four modalities produced the highest mean Dice, but the gain over FLAIR alone was only `+0.0079`.
- The paired 95% confidence interval for this gain crossed zero, so this experiment does not show a clear multimodal advantage over the FLAIR-only baseline.
- Removing FLAIR from the multimodal model caused Dice to collapse from `0.8538` to `0.0615`.
- Removing T2 reduced Dice by `0.0431`. T1 and T1CE had smaller effects.
- Some patients benefited noticeably from the full input, while difficult cases remained difficult for both trained models.

The missing-FLAIR result does not mean that a FLAIR-only model is weak. The FLAIR baseline was trained specifically for one channel. The four-channel model learned to expect FLAIR, so removing it at inference time creates a strong distribution shift.

## Held-out test results

All conditions use the same 44 patients. I calculated confidence intervals with 10,000 patient-level bootstrap samples. Deltas compare each condition with the full multimodal model.

| Condition | Mean Dice | Dice SD | Mean IoU | Dice delta | 95% CI, Dice | 95% CI, paired delta |
|---|---:|---:|---:|---:|---:|---:|
| FLAIR only | 0.8459 | 0.1169 | 0.7483 | -0.0079 | [0.8093, 0.8782] | [-0.0201, +0.0052] |
| All modalities | **0.8538** | 0.1227 | **0.7617** | 0.0000 | [0.8151, 0.8873] | [0.0000, 0.0000] |
| Missing T1 | 0.8452 | 0.1248 | 0.7490 | -0.0086 | [0.8060, 0.8793] | [-0.0159, -0.0012] |
| Missing T1CE | 0.8426 | 0.1286 | 0.7459 | -0.0113 | [0.8019, 0.8779] | [-0.0184, -0.0053] |
| Missing T2 | 0.8107 | 0.1395 | 0.7015 | -0.0431 | [0.7676, 0.8492] | [-0.0548, -0.0322] |
| Missing FLAIR | 0.0615 | 0.0787 | 0.0335 | -0.7923 | [0.0399, 0.0858] | [-0.8260, -0.7558] |

![Held-out test results](docs/images/test_results.png)

The scatter plot compares the trained models patient by patient. Most points stay close to the diagonal, which agrees with their small average difference.

## Qualitative examples

I selected these cases with predefined rules instead of choosing only the cleanest predictions:

1. the patient closest to the median multimodal Dice;
2. the patient with the largest improvement from FLAIR-only to multimodal input;
3. the patient with the lowest multimodal Dice.

For each patient, the displayed axial slice has the largest ground-truth whole-tumor area.

![Qualitative held-out examples](docs/images/qualitative_test_examples.png)

The middle row shows a patient where multimodal input improved Dice from `0.816` to `0.929`. The bottom row is a useful failure case: both trained models struggled, and removing FLAIR almost eliminated the prediction.

## Experimental design

### Dataset and split

I reused the BraTS 2018 training dataset from an existing server location and kept its NIfTI files read-only. My audit found 285 complete, spatially aligned patients: 210 HGG and 75 LGG. Every volume had shape `240 × 240 × 155`, with labels `0`, `1`, `2`, and `4`.

I created one grade-stratified, patient-level split with seed 42:

| Partition | Patients |
|---|---:|
| Training | 199 |
| Validation | 42 |
| Test | 44 |

No patient appears in more than one partition. I selected checkpoints on validation patient Dice and kept the test partition untouched until the configuration and evaluation protocol were fixed.

### Preprocessing

- Whole tumor is every nonzero BraTS label.
- Each modality is z-score normalized over its nonzero brain voxels.
- Axial images remain at their original `240 × 240` resolution; no crop or resize is used.
- Training includes every tumor-positive slice and a deterministic 25% sample of brain-only slices.
- Missing-modality evaluation sets one normalized channel to zero without retraining.

### Model and training

Both experiments use the same 2D MONAI U-Net:

| Setting | Value |
|---|---|
| Channels | 16, 32, 64, 128, 256 |
| Strides | 2, 2, 2, 2 |
| Residual units | 2 |
| Parameters | about 1.62 million |
| Loss | Dice + binary cross-entropy |
| Optimizer | AdamW |
| Learning rate | 0.0003 |
| Weight decay | 0.00001 |
| Batch size | 8 |
| Epochs | 50 |
| Mixed precision | bfloat16 |
| Gradient clipping | 5.0 |

The best FLAIR checkpoint came from epoch 40. The multimodal checkpoint came from epoch 42 and reached a validation patient Dice of `0.8721`.

An early float16 run produced non-finite values. I archived that run, switched to bfloat16, added finite-value checks and gradient clipping, and then completed stable training.

## Reproducing the experiment

### 1. Create the environment

```bash
conda env create -f environment.yml
conda activate multimodal-segmentation

python -m pip install torch==2.8.0 torchvision==0.23.0 \
  --index-url https://download.pytorch.org/whl/cu126
python -m pip install monai==1.6.1 streamlit
```

The completed runs used Python 3.11 and PyTorch `2.8.0+cu126`.

### 2. Audit the data and create the split

```bash
export BRATS_ROOT=/path/to/BraTS2018_Training

python scripts/inspect_dataset.py \
  --data-root "$BRATS_ROOT" \
  --output manifests/brats2018_audit.json

python scripts/create_splits.py \
  --audit manifests/brats2018_audit.json \
  --output manifests/brats2018_seed42.json \
  --seed 42
```

The dataset root should contain `HGG/` and `LGG/` patient folders, with four modality files and one segmentation file per patient.

### 3. Train both models

```bash
python scripts/train_unet.py \
  --audit manifests/brats2018_audit.json \
  --split manifests/brats2018_seed42.json \
  --input-mode flair --seed 42 --epochs 50 \
  --learning-rate 0.0003 --amp-dtype bfloat16 \
  --output-dir artifacts/flair_seed42

python scripts/train_unet.py \
  --audit manifests/brats2018_audit.json \
  --split manifests/brats2018_seed42.json \
  --input-mode multimodal --seed 42 --epochs 50 \
  --learning-rate 0.0003 --amp-dtype bfloat16 \
  --output-dir artifacts/multimodal_seed42
```

### 4. Run the validation ablation

```bash
python scripts/evaluate_modality_ablation.py \
  --audit manifests/brats2018_audit.json \
  --split manifests/brats2018_seed42.json \
  --checkpoint artifacts/multimodal_seed42/best.pt \
  --output-dir artifacts/multimodal_seed42/validation_ablation
```

### 5. Run the final test evaluation

I ran this only after checkpoint selection and the evaluation protocol were locked:

```bash
python scripts/evaluate_test.py \
  --audit manifests/brats2018_audit.json \
  --split manifests/brats2018_seed42.json \
  --flair-checkpoint artifacts/flair_seed42/best.pt \
  --multimodal-checkpoint artifacts/multimodal_seed42/best.pt \
  --output-dir artifacts/test_seed42 \
  --confirm-test-evaluation
```

Create the statistical report and qualitative examples:

```bash
python scripts/analyze_results.py \
  --metrics artifacts/test_seed42/per_patient_metrics.csv \
  --output-dir reports/test_seed42

python scripts/visualize_predictions.py \
  --audit manifests/brats2018_audit.json \
  --split manifests/brats2018_seed42.json \
  --metrics artifacts/test_seed42/per_patient_metrics.csv \
  --flair-checkpoint artifacts/flair_seed42/best.pt \
  --multimodal-checkpoint artifacts/multimodal_seed42/best.pt \
  --output-dir reports/test_seed42
```

### 6. Open the demo

```bash
streamlit run demo/app.py
```

The demo is a browser for the fixed held-out results. It lets me switch between patients and input conditions and inspect the FLAIR slice, ground truth, prediction, patient Dice/IoU, and slice Dice. It is not a clinical application.

## Repository layout

```text
configs/       Experiment settings
demo/          Streamlit result browser
docs/images/   Figures used in this README
manifests/     Dataset audit and deterministic split
scripts/       Training, evaluation, analysis, and visualization tools
src/           Data, model, metric, and utility code
tests/         Data alignment, split, label, and inference checks
```

Large datasets, checkpoints, and generated run directories are intentionally excluded from Git.

## Limitations

This is a focused research study, and I would not treat its numbers as a clinical benchmark.

- The model is 2D and cannot use full 3D context between slices.
- I evaluated whole tumor only, not tumor core or enhancing tumor separately.
- The comparison uses one patient split and one training seed.
- There is no external-dataset validation.
- Zeroing a channel measures failure under a missing input; it does not test a model trained for missing-modality robustness.
- The test set has 44 patients, so small differences remain uncertain.
- The demo is for reviewing this experiment and is not a diagnostic system.

## Dataset and citations

BraTS 2018 data are not included in this repository. Access details and required citations are available on the [official BraTS 2018 data page](https://www.med.upenn.edu/sbia/brats2018/data.html).

If you use this project with BraTS data, please cite:

- Menze et al., “The Multimodal Brain Tumor Image Segmentation Benchmark (BRATS),” *IEEE Transactions on Medical Imaging*, 2015. [DOI](https://doi.org/10.1109/TMI.2014.2377694)
- Bakas et al., “Advancing The Cancer Genome Atlas glioma MRI collections with expert segmentation labels and radiomic features,” *Scientific Data*, 2017. [DOI](https://doi.org/10.1038/sdata.2017.117)
- Bakas et al., “Identifying the Best Machine Learning Algorithms for Brain Tumor Segmentation, Progression Assessment, and Overall Survival Prediction in the BRATS Challenge,” 2018. [arXiv](https://arxiv.org/abs/1811.02629)
