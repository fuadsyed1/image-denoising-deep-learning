import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import random_split


def load_datasets(root="./data", seed=42):
    transform = transforms.ToTensor()
    train_full = torchvision.datasets.CIFAR10(
        root=root, train=True, download=True, transform=transform
    )
    test_dataset = torchvision.datasets.CIFAR10(
        root=root, train=False, download=True, transform=transform
    )
    train_dataset, val_dataset = random_split(
        train_full, [45000, 5000],
        generator=torch.Generator().manual_seed(seed)
    )
    return train_dataset, val_dataset, test_dataset


def add_gaussian_noise(images, sigma, seed=None):
    generator = torch.Generator(device=images.device)
    if seed is not None:
        generator.manual_seed(seed)
    noise = torch.randn(
        images.shape, generator=generator, device=images.device
    ) * sigma
    return torch.clamp(images + noise, 0, 1)
