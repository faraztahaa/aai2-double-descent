import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from src.dataset import get_mnist_dataloaders
from src.models import WidthScaledMLP


def set_seed(seed: int):
    """Fixes all random seeds so every run is 100% reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    """Computes average loss and classification error rate (0.0 to 1.0)."""
    model.eval()
    total_loss = 0.0
    incorrect = 0
    total = 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = criterion(logits, y)

        total_loss += loss.item() * x.size(0)
        preds = logits.argmax(dim=1)
        incorrect += (preds != y).sum().item()
        total += x.size(0)

    return total_loss / total, incorrect / total


def train_one_model(width: int, weight_decay: float, train_loader, test_loader, epochs: int, lr: float, seed: int, device):
    """Trains a single WidthScaledMLP to convergence and returns its final metrics."""
    set_seed(seed)
    model = WidthScaledMLP(width=width).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    model.train()
    for _ in range(epochs):
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

    train_loss, train_err = evaluate(model, train_loader, criterion, device)
    test_loss, test_err = evaluate(model, test_loader, criterion, device)

    return {
        "width": width,
        "num_params": model.count_parameters(),
        "weight_decay": weight_decay,
        "train_loss": round(train_loss, 5),
        "train_err": round(train_err, 5),
        "test_loss": round(test_loss, 5),
        "test_err": round(test_err, 5),
        "seed": seed,
    }


def main():
    # Experimental configuration
    n_train = 4000
    noise_rate = 0.15
    batch_size = 128
    epochs = 150
    lr = 1e-3
    seed = 42

    # CPU is fast and 100% deterministic for small MLPs on Apple Silicon
    device = torch.device("cpu")

    # 15 widths spanning under-parameterized -> interpolation threshold -> over-parameterized
    widths = [2, 4, 6, 8, 12, 16, 20, 24, 32, 48, 64, 96, 128, 256, 512]
    weight_decays = [0.0, 1e-2]  # 0.0 = unregularized (Double Descent), 1e-2 = L2 regularized control

    print(f"Loading MNIST (n={n_train}, label_noise={int(noise_rate*100)}%)...")
    train_loader, test_loader = get_mnist_dataloaders(
        n_train=n_train, noise_rate=noise_rate, batch_size=batch_size, seed=seed
    )

    os.makedirs("results", exist_ok=True)
    records = []

    for wd in weight_decays:
        print(f"\n--- Running sweep with weight_decay={wd} ---")
        for k in widths:
            metrics = train_one_model(
                width=k,
                weight_decay=wd,
                train_loader=train_loader,
                test_loader=test_loader,
                epochs=epochs,
                lr=lr,
                seed=seed,
                device=device,
            )
            records.append(metrics)
            print(
                f"Width={k:>3} | Params={metrics['num_params']:>7} | "
                f"Train Err={metrics['train_err']:.4f} | Test Err={metrics['test_err']:.4f}"
            )

    df = pd.DataFrame(records)
    output_path = "results/metrics.csv"
    df.to_csv(output_path, index=False)
    print(f"\nDone! Saved all {len(df)} runs to {output_path}")


if __name__ == "__main__":
    main()