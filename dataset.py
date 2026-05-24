import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, random_split


class SpectrogramDataset(Dataset):
    def __init__(self, image_dir: Path) -> None:
        self.files = sorted(image_dir.glob("*.png"))
        if not self.files:
            raise FileNotFoundError(f"No PNG files found in {image_dir}")

        # Extract song id — everything before the last '-' in the stem
        song_ids = [f.stem.rsplit("-", 1)[0] for f in self.files]

        unique_ids = sorted(set(song_ids))
        self.label_map: dict[str, int] = {sid: idx for idx, sid in enumerate(unique_ids)}
        self.labels: list[int] = [self.label_map[sid] for sid in song_ids]

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        img = Image.open(self.files[idx]).convert("RGB")
        # (H, W, C) → (C, H, W), normalised to [0, 1]
        tensor = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0
        return tensor, self.labels[idx]


def build_dataset(
    image_dir: Path,
    batch_size: int = 32,
    val_split: float = 0.2,
    num_workers: int = 0,
) -> tuple[DataLoader, DataLoader, dict[str, int]]:
    dataset = SpectrogramDataset(image_dir)

    val_size = int(len(dataset) * val_split)
    train_size = len(dataset) - val_size
    train_subset, val_subset = random_split(
        dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42),
    )

    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_subset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, dataset.label_map


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preview the spectrogram dataset.")
    parser.add_argument("image_dir", type=Path, help="Directory containing {id}-{chunk_id}.png files")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    train_loader, val_loader, label_map = build_dataset(args.image_dir, batch_size=args.batch_size)

    print(f"Classes        : {len(label_map)}")
    print(f"Train samples  : {len(train_loader.dataset)}")
    print(f"Val samples    : {len(val_loader.dataset)}")
    print(f"Label map      : {label_map}\n")

    images, labels = next(iter(train_loader))
    print(f"Batch image shape : {images.shape}  (batch, C, H, W)")
    print(f"Batch label shape : {labels.shape}")
    print(f"Pixel range       : [{images.min():.3f}, {images.max():.3f}]")
