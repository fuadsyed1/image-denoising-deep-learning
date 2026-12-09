import os
import random
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from .autoencoder import ConvAutoencoder

NOISE_LEVELS = (0.05, 0.10, 0.20)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def add_noise(clean, sigma):
    return torch.clamp(clean + torch.randn_like(clean) * sigma, 0, 1)


@torch.no_grad()
def evaluate_validation(model, val_loader, device, seed=1000):
    model.eval()
    generators = {
        sigma: torch.Generator(device=device).manual_seed(seed + i)
        for i, sigma in enumerate(NOISE_LEVELS)
    }
    scores = {sigma: [] for sigma in NOISE_LEVELS}

    for clean, _ in val_loader:
        clean = clean.to(device)
        for sigma in NOISE_LEVELS:
            noise = torch.randn(
                clean.shape, generator=generators[sigma], device=device
            ) * sigma
            noisy = torch.clamp(clean + noise, 0, 1)
            restored = model(noisy)
            mse = torch.mean((restored - clean) ** 2, dim=(1, 2, 3))
            psnr = 10 * torch.log10(1.0 / mse.clamp_min(1e-12))
            scores[sigma].extend(psnr.cpu().tolist())

    results = {sigma: float(np.mean(values)) for sigma, values in scores.items()}
    results["mean_psnr"] = float(np.mean(list(results.values())))
    return results


def train_model(train_loader, val_loader, learning_rate=0.001, epochs=5,
                seed=42, device=None, checkpoint_path=None):
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(seed)
    model = ConvAutoencoder().to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    history, best_val_psnr, best_state = [], -float("inf"), None

    for epoch in range(epochs):
        model.train()
        total_loss, total_images = 0.0, 0
        for clean, _ in train_loader:
            clean = clean.to(device, non_blocking=True)
            noisy = add_noise(clean, random.choice(NOISE_LEVELS))
            optimizer.zero_grad()
            restored = model(noisy)
            loss = criterion(restored, clean)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * clean.size(0)
            total_images += clean.size(0)

        average_loss = total_loss / total_images
        validation = evaluate_validation(model, val_loader, device)
        current_psnr = validation["mean_psnr"]
        history.append({
            "epoch": epoch + 1,
            "training_mse": average_loss,
            "validation": validation,
        })
        print(
            f"Epoch {epoch + 1}/{epochs} | Training MSE: {average_loss:.6f} | "
            f"Validation PSNR: {current_psnr:.2f} dB"
        )
        if current_psnr > best_val_psnr:
            best_val_psnr = current_psnr
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    if checkpoint_path is not None:
        parent = os.path.dirname(checkpoint_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        torch.save(model.state_dict(), checkpoint_path)
        print("Best model checkpoint saved.")
    return model, history, best_val_psnr


def tune_configurations(train_loader, val_loader, epochs=5, seed=42, device=None):
    configurations = [
        {"learning_rate": 0.001},
        {"learning_rate": 0.0005},
        {"learning_rate": 0.0001},
    ]
    results = []
    for index, config in enumerate(configurations, 1):
        print(f"\nConfiguration {index}/3")
        print("Learning rate:", config["learning_rate"])
        model, history, best_psnr = train_model(
            train_loader, val_loader,
            learning_rate=config["learning_rate"],
            epochs=epochs, seed=seed, device=device
        )
        results.append({
            "configuration": config,
            "best_validation_psnr": best_psnr,
        })
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    best = max(results, key=lambda item: item["best_validation_psnr"])
    print("\nSelected configuration:", best["configuration"])
    print("Best validation PSNR:", round(best["best_validation_psnr"], 2), "dB")
    return best["configuration"], results
