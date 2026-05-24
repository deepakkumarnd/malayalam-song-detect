import argparse
import torchaudio
import torchaudio.functional as AF
import torch
from pathlib import Path


from config import config

AUDIO_EXTENSIONS = {".mp3", ".wav", ".flac", ".ogg", ".m4a"}

VOCAL_THRESHOLD = 0.02  # RMS in vocal band below this is considered non-vocal
VOCAL_LOW_HZ   = 300.0  # Lower bound of human vocal range
VOCAL_HIGH_HZ  = 3400.0 # Upper bound of human vocal range


def load_audio(path: Path) -> tuple[torch.Tensor, int]:
    waveform, sample_rate = torchaudio.load(str(path))
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    return waveform, sample_rate


def has_vocal_activity(waveform: torch.Tensor, sample_rate: int) -> bool:
    vocal_band = AF.highpass_biquad(waveform, sample_rate, cutoff_freq=VOCAL_LOW_HZ)
    vocal_band = AF.lowpass_biquad(vocal_band, sample_rate, cutoff_freq=VOCAL_HIGH_HZ)
    rms = torch.sqrt(torch.mean(vocal_band ** 2))
    return rms.item() >= VOCAL_THRESHOLD


def chunk_audio(
    waveform: torch.Tensor,
    sample_rate: int,
    chunk_duration: float,
    step_duration: float,
) -> list[torch.Tensor]:
    chunk_samples = int(chunk_duration * sample_rate)
    step_samples = int(step_duration * sample_rate)
    total_samples = waveform.shape[1]

    chunks = []
    start = 0
    while start + chunk_samples <= total_samples:
        chunks.append(waveform[:, start : start + chunk_samples])
        start += step_samples

    return chunks


def prepare_chunks(
    input_dir: Path,
    output_dir: Path,
    chunk_duration: float,
    step_duration: float,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    song_files = [f for f in input_dir.iterdir() if f.is_file() and f.suffix.lower() in AUDIO_EXTENSIONS]
    if not song_files:
        print(f"No audio files found in {input_dir}")
        return

    for song_path in sorted(song_files):
        song_id = song_path.stem
        print(f"Processing: {song_path.name}")

        try:
            waveform, sample_rate = load_audio(song_path)
        except Exception as e:
            print(f"  Skipped — could not load: {e}")
            continue

        chunks = chunk_audio(waveform, sample_rate, chunk_duration, step_duration)
        if not chunks:
            duration = waveform.shape[1] / sample_rate
            print(f"  Skipped — audio ({duration:.1f}s) shorter than chunk ({chunk_duration}s)")
            continue

        saved = 0
        skipped = 0
        for chunk_id, chunk in enumerate(chunks):
            if not has_vocal_activity(chunk, sample_rate):
                skipped += 1
                continue
            out_path = output_dir / f"{song_id}-{chunk_id}.wav"
            torchaudio.save(str(out_path), chunk, sample_rate, format="wav")
            saved += 1

        print(f"  {saved} chunks saved, {skipped} silent chunks skipped")

    print(f"\nDone. Chunks written to: {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Split audio files into overlapping chunks.")
    parser.add_argument("input_dir", type=Path, help="Directory containing song files (filename = song ID)")
    parser.add_argument("--chunk-duration", type=float, default=config.chunk_duration, metavar="SECONDS", help=f"Chunk length in seconds (default: {config.chunk_duration})")
    parser.add_argument("--step-duration", type=float, default=config.step_duration, metavar="SECONDS", help=f"Sliding window step in seconds (default: {config.step_duration})")
    parser.add_argument("--output-dir", type=Path, default=None, help="Output directory (default: <input_dir>/chunks)")
    args = parser.parse_args()

    if not args.input_dir.is_dir():
        parser.error(f"Not a directory: {args.input_dir}")

    suffix = f"{int(args.chunk_duration)}x{int(args.step_duration)}"
    output_dir = args.output_dir or Path("tmp") / f"chunks_{suffix}"

    print(f"Chunk duration : {args.chunk_duration}s")
    print(f"Step duration  : {args.step_duration}s")
    print(f"Output dir     : {output_dir}\n")

    prepare_chunks(args.input_dir, output_dir, args.chunk_duration, args.step_duration)


if __name__ == "__main__":
    main()
