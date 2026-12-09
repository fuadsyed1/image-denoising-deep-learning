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
│   ├── baseline/       # Abdullah's classical baseline notebook
│   ├── autoencoder/    # Masum's convolutional autoencoder notebook
│   └── integration/   # Combined evaluation and comparison notebook
├── src/
│   ├── baseline/       # Data, classical filters, evaluation
│   └── autoencoder/    # Model and training utilities
├── results/
│   ├── baseline/       # Baseline metrics and confidence intervals
│   ├── autoencoder/    # Test metrics, training summaries, checkpoints
│   └── figures/        # Comparison plots and reconstructions
├── docs/               # Model card, contributions, AI disclosure
└── requirements.txt
```

## Notebooks

The three Colab notebooks are included with their saved execution outputs:

- [Baseline notebook](notebooks/baseline/Image_Denoising_Baseline_Abdullah.ipynb)
- [Autoencoder notebook](notebooks/autoencoder/Image_Denoising_Autoencoder_Masum.ipynb)
- [Integration notebook](notebooks/integration/Image_Denoising_Project.ipynb)

## Results and artifacts

- [Baseline summary](results/baseline/baseline_summary.csv)
- [Baseline per-image results](results/baseline/baseline_results.npz)
- [Baseline confidence intervals](results/baseline/baseline_confidence_intervals.npz)
- [Final comparison summary](results/autoencoder/final_comparison_summary.csv)
- [Training stability summary](results/autoencoder/training_stability_summary.csv)
- [Worst-case error analysis](results/autoencoder/worst_case_error_analysis.csv)
- [Autoencoder test metrics](results/autoencoder/autoencoder_test_metrics.npz)
- [Final training summary](results/autoencoder/final_training_summary.json)
- [Learning-rate tuning results](results/autoencoder/tuning_results.json)

The three selected autoencoder checkpoints are in `results/autoencoder/checkpoints/`. Fixed test inputs (approximately 492 MB) are intentionally not included to keep the repository manageable; the notebooks document their generation and use.

### Figures

- [PSNR comparison](results/figures/comparison_PSNR.png)
- [SSIM comparison](results/figures/comparison_SSIM.png)
- [MSE comparison](results/figures/comparison_MSE.png)
- [Reconstruction examples](results/figures/reconstruction_examples.png)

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

## Documentation

- [Model card](docs/model_card.md)
- [Team contributions](docs/team_contributions.md)
- [AI usage disclosure](docs/ai_usage.md)

## Comparison protocol

See [the fair-comparison note](docs/fair_comparison.md) for the validation selection protocol and the limitation that compute budgets were not equal. All methods use the same held-out test images; no wall-clock or energy comparison is claimed.

## Dataset provenance and licensing

See [the CIFAR-10 provenance and licensing note](docs/dataset_provenance_and_license.md). The project downloads the data through torchvision and does not redistribute the image archive. The original distribution page does not clearly identify a standard open dataset license, so no broader license claim is made.

## Reproducibility

Follow [the reproducibility guide](docs/reproducibility.md) for notebook execution order, seeds, noise generation, required artifacts, and runtime version capture. The saved integration notebook recorded PyTorch 2.14.1+cu130; a full package lock was not captured, so the other versions are not guessed.

## Dataset citation

Krizhevsky, A. (2009). *Learning multiple layers of features from tiny images*. University of Toronto. https://www.cs.toronto.edu/~kriz/cifar.html

## Final report

The final team report PDF and editable DOCX have not yet been added to this repository. Add the approved final versions under `docs/` after confirming the report's AI-use and contribution statements with both team members.


## Individual contribution reports

The following standalone LaTeX reports document each team member's individual contributions. They can be compiled separately with pdfLaTeX or uploaded to Overleaf:

- [Syed Masum — Individual Contribution Report](docs/individual_reports/syed_masum_individual_report.tex)
- [S Q Abdullah Al Mamun — Individual Contribution Report](docs/individual_reports/abdullah_al_mamun_individual_report.tex)
