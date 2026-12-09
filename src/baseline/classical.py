import torch
from scipy.ndimage import gaussian_filter, median_filter


def apply_gaussian_filter(images, sigma):
    images_np = images.detach().cpu().numpy()
    restored = gaussian_filter(images_np, sigma=(0, 0, sigma, sigma))
    return torch.from_numpy(restored.astype("float32"))


def apply_median_filter(images, size):
    images_np = images.detach().cpu().numpy()
    restored = median_filter(images_np, size=(1, 1, size, size))
    return torch.from_numpy(restored.astype("float32"))
