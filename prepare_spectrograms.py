import matplotlib
matplotlib.use("Agg")

import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from config import config
from spectrogram import to_mel_spectrogram, show_spectrogram


AUDIO_EXTENSIONS = {".mp3", ".wav", ".flac", ".ogg", ".m4a"}


def generate(input_dir: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    audio_files = sorted(f for f in input_dir.iterdir() if f.suffix.lower() in AUDIO_EXTENSIONS)
    if not audio_files:
        print(f"No audio files found in {input_dir}")
        return

    for audio_path in audio_files:
        out_path = output_dir / f"{audio_path.stem}.png"
        print(f"Processing: {audio_path.name} → {out_path.name}")

        try:
            mel = to_mel_spectrogram(audio_path)
        except Exception as e:
            print(f"  Skipped — {e}")
            continue

        show_spectrogram(
            mel,
            save_path=out_path,
            show_labels=False,
        )
        plt.close("all")

    print(f"\nDone. Spectrograms saved to: {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate mel-spectrogram PNGs for a directory of audio files.")
    parser.add_argument("input_dir", type=Path, help="Directory containing audio files")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory (default: <input_dir>/spectrograms)")
    args = parser.parse_args()

    if not args.input_dir.is_dir():
        parser.error(f"Not a directory: {args.input_dir}")

    suffix = f"{int(config.chunk_duration)}x{int(config.step_duration)}"
    output_dir = args.output_dir or args.input_dir.parent / f"spectrograms_{suffix}"
    generate(args.input_dir, output_dir)


if __name__ == "__main__":
    main()
