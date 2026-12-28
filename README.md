# Multimodal ECG-Echo Cardiac Age Prediction

A deep learning pipeline that fuses ECG and echocardiogram data to predict cardiac age using intermediate fusion.

## Overview

This project combines two pretrained models:
- **ECG Model**: CNN-BiLSTM trained on CODE-15 dataset (6.9 years MAE) → 128-dimensional embeddings
- **Echo Model**: EchoFM Vision Transformer trained on 290K echo clips (94% accuracy) → 1024-dimensional embeddings

The fusion pipeline concatenates these embeddings (1,152 dimensions) and trains a lightweight fusion head to predict cardiac age.

## Architecture
```
ECG Signal (1000, 12) → CNN-BiLSTM → GlobalAvgPool → 128-dim features ─┐
                                                                        ├─→ Concat → Fusion MLP → Predicted Age
Echo Video (32, 224, 224) → EchoFM ViT → Encoder → 1024-dim features ──┘
```

## Project structure
```
├── configs/
│   └── ensemble_meta.json      # CNN + XGBoost ensemble settings
├── notebooks/
│   └── ecg_cnn_bilstm_training.ipynb   # Original ECG training notebook
├── src/ecg_echo_fusion/
│   ├── ecg/                    # CNN-BiLSTM ECG age model (CODE-15)
│   │   ├── config.py           # Age bins, seeds, GPU setup
│   │   ├── preprocessing.py    # Filtering, downsampling, normalization
│   │   ├── dataset.py          # HDF5 loading, patient splits, balanced batches
│   │   ├── saliency.py         # Saliency-guided masking
│   │   ├── callbacks.py        # Training monitors
│   │   ├── metrics.py          # Age binning and PSNR
│   │   ├── model.py            # CNN-BiLSTM and XGBoost ensemble
│   │   ├── predictor.py        # Full pipeline, evaluation and reports
│   │   ├── train.py            # Training entry point (see note below)
│   │   └── evaluate.py         # Evaluation entry point
│   └── fusion/                 # ECG + echo fusion (MIMIC-IV)
│       ├── data.py             # WFDB (ECG) and DICOM (echo) loading
│       ├── models.py           # Feature extractors and fusion head
│       ├── features.py         # Feature extraction and caching
│       ├── train.py            # Train the fusion head
│       └── evaluate.py         # MAE, RMSE, R² and predictions
└── tests/
```

## Data

Trained on MIMIC-IV paired ECG-Echo dataset with 10,000+ patient records.

- ECG: 12-lead, 10-second recordings (WFDB format)
- Echo: Multi-frame echocardiogram videos (DICOM format)

## Models (not included due to size)

- `best_model_code15_artifact_aware.h5` — Pretrained ECG CNN-BiLSTM (~1GB)
- `EchoFM.pth` — Pretrained Echo Vision Transformer (~1.2GB)

## Setup

Requires Python 3.10+.
```bash
pip install -e .
```

`EchoFeatureExtractor` also needs the [EchoFM](https://github.com/SekeunKim/EchoFM) code importable as `EchoFM`, so that `from EchoFM.models_mae import mae_vit_large_patch16` works.

The MIMIC-IV locations default to the Longleaf paths. To use other locations, set:
```bash
export ECG_ROOT=/path/to/mimic-iv-ecg/files
export ECHO_ROOT=/path/to/mimic-echo-data
```

## Usage

Fusion model:
```bash
python -m ecg_echo_fusion.fusion.train --data-csv paireddata.csv --ecg-model best_model_code15_artifact_aware.h5 --echo-model EchoFM.pth
python -m ecg_echo_fusion.fusion.evaluate --data-csv paireddata.csv --fusion-model outputs/best_fusion_model.pt
```

`paireddata.csv` needs the columns `subject_id`, `ecg_study_id`, `echo_study_id` and `age_at_ecg`. Both commands also read the ECG normalization stats, `preprocessing_stats_code15.npz`, which the ECG evaluation below writes.

ECG model:
```bash
python -m ecg_echo_fusion.ecg.evaluate --data-dir data/code15 --meta data/code15/exams.csv --ckpt best_model_code15_artifact_aware.h5
```

> **Note:** the ECG training loop (`CODE15AgePredictorFinal.train`) is incomplete in the original notebook, so `ecg_echo_fusion.ecg.train` does not run yet. Use the pretrained checkpoint.

Tests:
```bash
pip install -e ".[dev]"
pytest
```

## Infrastructure

Deployed on UNC Longleaf HPC cluster using SLURM job scheduling and NVIDIA L40S GPUs.
