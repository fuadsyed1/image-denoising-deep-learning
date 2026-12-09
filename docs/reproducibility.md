# Reproducing the experiments

## Tested project protocol

The combined Colab notebook records PyTorch `2.14.1+cu130` and a Tesla T4 GPU for the captured run. It does not record a complete `pip freeze` snapshot, so exact versions for torchvision, NumPy, SciPy, scikit-image, Matplotlib, and pandas cannot be independently recovered from the saved notebook. Do not treat the compatibility requirements as a historical lockfile.

The notebook imports these packages: PyTorch, torchvision, NumPy, SciPy, scikit-image, Matplotlib, and pandas. Install a compatible set in a fresh Python 3.10+ environment using:

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS/Linux
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For the closest reproduction of the saved run, use Google Colab with a Tesla T4 GPU and verify the runtime before running:

```python
import torch, torchvision, numpy, scipy, skimage, matplotlib, pandas
print("torch", torch.__version__)
print("torchvision", torchvision.__version__)
print("numpy", numpy.__version__)
print("scipy", scipy.__version__)
print("scikit-image", skimage.__version__)
print("matplotlib", matplotlib.__version__)
print("pandas", pandas.__version__)
print("CUDA available", torch.cuda.is_available())
```

Save this output with the experiment artifacts if a fully pinned environment is required for a later rerun. The historical notebook only captured the PyTorch version; inventing the other versions would make the record less reliable.

## Execution order

The canonical executed notebooks are:

1. `notebooks/baseline/Image_Denoising_Baseline_Abdullah.ipynb` — baseline dataset preparation, filter tuning, test evaluation, and paired bootstrap outputs.
2. `notebooks/autoencoder/Image_Denoising_Autoencoder_Masum.ipynb` — model tuning, three final seeded training runs, checkpoints, and per-image metrics.
3. `notebooks/integration/Image_Denoising_Project.ipynb` — integrates the saved outputs, compares methods, generates figures, and performs worst-case analysis.

Open each notebook in Colab, mount Google Drive where prompted, and confirm that the project folder paths match the notebook's `PROJECT_DIR`. Run cells from top to bottom. The integration notebook expects the baseline and autoencoder result artifacts created by the first two notebooks.

## Seeds and fixed protocol

- Train/validation split: seed 42; 45,000 training and 5,000 validation images.
- Autoencoder tuning: seed 42, three learning rates, five epochs per configuration.
- Final autoencoder runs: seeds 123, 456, and 789; ten epochs per run.
- Noise levels: 0.05, 0.10, and 0.20.
- Test noise generator seeds: 1000, 2000, and 3000 for the three respective noise levels in the integration notebook.
- Paired bootstrap: 1,000 resamples, seed 42 (as implemented in the baseline evaluation utility).

The fixed test input tensor is intentionally not committed because it is approximately 492 MB. The notebook regenerates it from CIFAR-10 using the stated seeds. Exact reproduction can still depend on library versions, hardware, and deterministic-kernel support.

## Outputs to check

After running the notebooks, verify the expected artifacts listed in the repository README, including baseline summaries and confidence intervals, autoencoder tuning and final training summaries, per-image metrics, comparison figures, and worst-case error analysis.
