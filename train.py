import argparse
import dataclasses
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from config import ModelConfig, config as default_config
from dataset import build_dataset
from model import SongClassifier

CHECKPOINT_FILE = "checkpoint.pt"


def save_checkpoint(
    path: Path,
    epoch: int,
    epochs: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    label_map: dict[str, int],
    losses: list[float],
    cfg: ModelConfig,
    val_losses: list[float] | None = None,
    best_val_loss: float = float("inf"),
    patience_counter: int = 0,
) -> None:
    torch.save({
        "epoch": epoch,
        "epochs": epochs,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "label_map": label_map,
        "num_classes": len(label_map),
        "losses": losses,
        "val_losses": val_losses or [],
        "config": dataclasses.asdict(cfg),
        "best_val_loss": best_val_loss,
        "patience_counter": patience_counter,
    }, path)


def load_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    device: torch.device,
) -> tuple[int, int, list[float], list[float], float, int]:
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state"])
    optimizer.load_state_dict(ckpt["optimizer_state"])
    scheduler.load_state_dict(ckpt["scheduler_state"])
    print(f"Resumed from checkpoint: epoch {ckpt['epoch']}/{ckpt['epochs']}")
    return (
        ckpt["epoch"],
        ckpt["epochs"],
        ckpt.get("losses", []),
        ckpt.get("val_losses", []),
        ckpt.get("best_val_loss", float("inf")),
        ckpt.get("patience_counter", 0),
    )


def plot_loss(losses: list[float], val_losses: list[float], save_path: Path) -> None:
    epochs = range(1, len(losses) + 1)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(epochs, losses, linewidth=1.5, label="Train")
    ax.plot(epochs, val_losses, linewidth=1.5, label="Validation")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Training vs Validation Loss")
    ax.legend()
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
    cfg: ModelConfig = default_config,
    patience: int = 5,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    models_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = models_dir / CHECKPOINT_FILE

    train_loader, val_loader, label_map = build_dataset(image_dir, batch_size=batch_size, num_workers=num_workers)
    num_classes = len(label_map)

    print(f"Songs (classes) : {num_classes}")
    print(f"Train samples   : {len(train_loader.dataset)}")
    print(f"Val samples     : {len(val_loader.dataset)}\n")

    model = SongClassifier(num_classes=num_classes).to(device)
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters      : {num_params:,}\n")
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    start_epoch = 0
    losses: list[float] = []
    val_losses: list[float] = []
    best_val_loss = float("inf")
    patience_counter = 0

    if checkpoint_path.exists():
        start_epoch, epochs, losses, val_losses, best_val_loss, patience_counter = \
            load_checkpoint(checkpoint_path, model, optimizer, scheduler, device)
    elif base_model:
        saved = torch.load(base_model, map_location=device, weights_only=True)
        model.load_state_dict(saved["model_state"])
        print(f"Loaded base model: {base_model}")

    best_model_path = models_dir / "best_model.pt"

    for epoch in range(start_epoch + 1, epochs + 1):
        # --- Training ---
        model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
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

        train_loss = total_loss / total
        train_acc = correct / total * 100
        losses.append(train_loss)

        # --- Validation ---
        model.eval()
        val_total_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                labels = labels.to(device)
                logits = model(images)
                val_total_loss += criterion(logits, labels).item() * images.size(0)
                val_correct += (logits.argmax(dim=1) == labels).sum().item()
                val_total += images.size(0)

        val_loss = val_total_loss / val_total
        val_acc = val_correct / val_total * 100
        val_losses.append(val_loss)

        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]

        print(f"Epoch {epoch:>3}/{epochs}  loss: {train_loss:.4f}  acc: {train_acc:.1f}%  "
              f"val_loss: {val_loss:.4f}  val_acc: {val_acc:.1f}%  lr: {current_lr:.2e}")

        # --- Early stopping ---
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            save_checkpoint(best_model_path, epoch, epochs, model, optimizer, scheduler,
                            label_map, losses, cfg, val_losses, best_val_loss, patience_counter)
            print(f"  ✓ Best model saved (val_loss: {best_val_loss:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"\nEarly stopping — val loss did not improve for {patience} epochs.")
                break

        save_checkpoint(checkpoint_path, epoch, epochs, model, optimizer, scheduler,
                        label_map, losses, cfg, val_losses, best_val_loss, patience_counter)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    final_path = models_dir / f"model_{timestamp}.pt"
    save_checkpoint(final_path, epochs, epochs, model, optimizer, scheduler,
                    label_map, losses, cfg, val_losses, best_val_loss, patience_counter)
    checkpoint_path.unlink(missing_ok=True)
    plot_loss(losses, val_losses, models_dir / f"loss_{timestamp}.png")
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
