# Image Denoising with Classical Filters and a Convolutional Autoencoder

**Course:** CS 4715, University of Idaho, Fall 2026  
**Team:** S Q Abdullah Al Mamun and Syed Masum

This project compares Gaussian filtering, median filtering, and a convolutional autoencoder for removing additive Gaussian noise from CIFAR-10 images.

## Research question

Can a convolutional autoencoder remove additive Gaussian noise from CIFAR-10 images more effectively than Gaussian smoothing and median filtering at noise standard deviations of 0.05, 0.10, and 0.20?

## Dataset and evaluation

- Dataset: CIFAR-10 (32 x 32 RGB images).
- Training/validation split: 45,000 / 5,000, using split seed 42.
- Test set: the standard 10,000 images.
- Noise levels: 0.05, 0.10, and 0.20; noisy images are clipped to [0, 1].
- Metrics: PSNR and SSIM (higher is better), and MSE (lower is better).
- The test set is reserved for final evaluation, not tuning.

## Repository structure

```
.
├── notebooks/
│   ├── baseline/
│   ├── autoencoder/
│   └── integration/
├── src/
│   ├── baseline/
│   └── autoencoder/
├── results/
│   ├── baseline/
│   ├── autoencoder/
│   └── figures/
├── docs/
│   ├── model_card.md
│   ├── team_contributions.md
│   └── ai_usage.md
├── requirements.txt
└── README.md
```

## Code

- `src/baseline/` contains CIFAR-10 loading, Gaussian and median filters, metric calculations, and paired bootstrap confidence intervals.
- `src/autoencoder/` contains the PyTorch model and training/tuning code.
- `notebooks/` is for the cleaned Colab notebooks used for the baseline, autoencoder, and combined analysis.
- `results/` is for compact result tables, confidence intervals, model checkpoints, and figures. Do not commit the downloaded CIFAR-10 dataset or temporary runtime files.

## Setup

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

The dataset is downloaded automatically by torchvision when the data-loading code runs.

## Current tuning result

The autoencoder tuning tested learning rates 0.001, 0.0005, and 0.0001 for five epochs with seed 42. The selected learning rate was 0.001 based on mean validation PSNR. Exact values are in `results/autoencoder/tuning_results.json`.

## Original Colab notebooks

The working notebooks are currently stored in Google Drive. Add clean copies to the matching folders in `notebooks/` before treating this repository as the complete reproducibility package.

- Baseline notebook: https://colab.research.google.com/drive/17rbMqKHnHJiBNuj3NRr7MxeQ_tD8xgoj
- Autoencoder notebook: https://colab.research.google.com/drive/1RxmDzXiAu2qkfTFozxHnmSysUrLFWBCw
- Integration and comparison notebook: https://colab.research.google.com/drive/1k5tlDQeTVfWlo4_Rr9Hyt2qEhCw7vb3L

## Dataset citation

Krizhevsky, A. (2009). *Learning multiple layers of features from tiny images*. University of Toronto. https://www.cs.toronto.edu/~kriz/cifar.html

## Status

Source modules and documentation are being organized. Before final submission, add the cleaned notebooks, final result files and figures, final team report, exact commit SHA, and verify that all report statements match the committed code and outputs.
