import argparse
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from dataset import build_dataset
from model import SongClassifier

CHECKPOINT_FILE = "checkpoint.pt"


def save_checkpoint(
    path: Path,
    epoch: int,
    epochs: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    label_map: dict[str, int],
    losses: list[float],
) -> None:
    torch.save({
        "epoch": epoch,
        "epochs": epochs,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "label_map": label_map,
        "num_classes": len(label_map),
        "losses": losses,
    }, path)


def load_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> tuple[int, int, list[float]]:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state"])
    optimizer.load_state_dict(checkpoint["optimizer_state"])
    losses = checkpoint.get("losses", [])
    print(f"Resumed from checkpoint: epoch {checkpoint['epoch']}/{checkpoint['epochs']}")
    return checkpoint["epoch"], checkpoint["epochs"], losses


def plot_loss(losses: list[float], save_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(range(1, len(losses) + 1), losses, linewidth=1.5)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Training Loss")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Loss curve saved to {save_path}")


def train(
    image_dir: Path,
    epochs: int,
    batch_size: int,
    lr: float,
    num_workers: int,
    models_dir: Path,
    base_model: Path | None = None,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    models_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = models_dir / CHECKPOINT_FILE

    loader, label_map = build_dataset(image_dir, batch_size=batch_size, num_workers=num_workers)
    num_classes = len(label_map)

    print(f"Songs (classes) : {num_classes}")
    print(f"Samples         : {len(loader.dataset)}")
    print(f"Batches/epoch   : {len(loader)}\n")

    model = SongClassifier(num_classes=num_classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    start_epoch = 0
    losses: list[float] = []
    if checkpoint_path.exists():
        # In-progress checkpoint takes priority: restore everything
        start_epoch, epochs, losses = load_checkpoint(checkpoint_path, model, optimizer, device)
    elif base_model:
        # No checkpoint — update existing model: weights only, fresh optimizer and loss history
        saved = torch.load(base_model, map_location=device, weights_only=True)
        model.load_state_dict(saved["model_state"])
        print(f"Loaded base model: {base_model}")

    for epoch in range(start_epoch + 1, epochs + 1):
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * images.size(0)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            total += images.size(0)

        avg_loss = total_loss / total
        accuracy = correct / total * 100
        losses.append(avg_loss)
        print(f"Epoch {epoch:>3}/{epochs}  loss: {avg_loss:.4f}  acc: {accuracy:.1f}%")

        save_checkpoint(checkpoint_path, epoch, epochs, model, optimizer, label_map, losses)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    final_path = models_dir / f"model_{timestamp}.pt"
    save_checkpoint(final_path, epochs, epochs, model, optimizer, label_map, losses)
    checkpoint_path.unlink(missing_ok=True)
    plot_loss(losses, models_dir / f"loss_{timestamp}.png")
    print(f"Training complete. Model saved to {final_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the Malayalam song classifier.")
    parser.add_argument("image_dir", type=Path, help="Directory containing spectrogram PNGs")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--base-model", type=Path, default=None, help="Existing model to update (loads weights only, fresh training run)")
    args = parser.parse_args()

    if not args.image_dir.is_dir():
        parser.error(f"Not a directory: {args.image_dir}")

    train(args.image_dir, args.epochs, args.batch_size, args.lr, args.num_workers, args.models_dir, args.base_model)


if __name__ == "__main__":
    main()
