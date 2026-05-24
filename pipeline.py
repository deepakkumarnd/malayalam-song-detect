import argparse
from pathlib import Path

from config import ModelConfig
from prepare_chunks import prepare_chunks
from prepare_spectrograms import generate
from train import train

config = ModelConfig(chunk_duration=10.0, step_duration=5.0)


def run(
    input_dir: Path,
    epochs: int,
    batch_size: int,
    lr: float,
    num_workers: int,
    models_dir: Path,
    base_model: Path | None = None,
) -> None:
    suffix = f"{int(config.chunk_duration)}x{int(config.step_duration)}"
    chunks_dir = input_dir / f"chunks_{suffix}"
    spectrograms_dir = input_dir / f"spectrograms_{suffix}"

    print("=" * 60)
    print(f"Step 1/3 — Generate chunks")
    print(f"  Input  : {input_dir}")
    print(f"  Output : {chunks_dir}")
    print(f"  Chunk  : {config.chunk_duration}s  Step: {config.step_duration}s")
    print("=" * 60)
    prepare_chunks(input_dir, chunks_dir, config.chunk_duration, config.step_duration)

    print()
    print("=" * 60)
    print(f"Step 2/3 — Generate spectrograms")
    print(f"  Input  : {chunks_dir}")
    print(f"  Output : {spectrograms_dir}")
    print("=" * 60)
    generate(chunks_dir, spectrograms_dir)

    print()
    print("=" * 60)
    print(f"Step 3/3 — Train model")
    print(f"  Input  : {spectrograms_dir}")
    print(f"  Epochs : {epochs}  Batch: {batch_size}  LR: {lr}")
    print(f"  Models : {models_dir}")
    if base_model:
        print(f"  Base   : {base_model}")
    print("=" * 60)
    train(spectrograms_dir, epochs, batch_size, lr, num_workers, models_dir, base_model)


def main() -> None:
    parser = argparse.ArgumentParser(description="End-to-end pipeline: songs → chunks → spectrograms → trained model.")
    parser.add_argument("input_dir", type=Path, help="Directory containing song files (filename = song ID)")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--base-model", type=Path, default=None, help="Existing model to update (loads weights only, fresh training run)")
    args = parser.parse_args()

    if not args.input_dir.is_dir():
        parser.error(f"Not a directory: {args.input_dir}")

    run(args.input_dir, args.epochs, args.batch_size, args.lr, args.num_workers, args.models_dir, args.base_model)


if __name__ == "__main__":
    main()
