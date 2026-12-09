import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def calculate_metrics(clean, restored):
    clean = clean.detach().cpu().numpy()
    restored = restored.detach().cpu().numpy()
    psnr_scores, ssim_scores, mse_scores = [], [], []

    for i in range(len(clean)):
        original = np.transpose(clean[i], (1, 2, 0))
        reconstructed = np.transpose(restored[i], (1, 2, 0))
        psnr_scores.append(peak_signal_noise_ratio(
            original, reconstructed, data_range=1.0
        ))
        ssim_scores.append(structural_similarity(
            original, reconstructed, channel_axis=-1, data_range=1.0
        ))
        mse_scores.append(np.mean((original - reconstructed) ** 2))

    return {
        "PSNR": np.array(psnr_scores),
        "SSIM": np.array(ssim_scores),
        "MSE": np.array(mse_scores),
    }


def paired_bootstrap_ci(reference, comparison, n_resamples=1000, seed=42):
    differences = comparison - reference
    rng = np.random.default_rng(seed)
    bootstrap_means = []
    for _ in range(n_resamples):
        indices = rng.integers(0, len(differences), size=len(differences))
        bootstrap_means.append(np.mean(differences[indices]))
    return np.percentile(bootstrap_means, [2.5, 97.5])
