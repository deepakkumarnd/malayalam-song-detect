import torch
import torchaudio
import torchaudio.transforms as T
import torchaudio.functional as AF
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from pathlib import Path


def load_audio(path: str | Path) -> tuple[torch.Tensor, int]:
    waveform, sample_rate = torchaudio.load(str(path))
    # Mix down to mono
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    return waveform, sample_rate


def _normalize_amplitude(waveform: torch.Tensor) -> torch.Tensor:
    peak = waveform.abs().max()
    if peak > 0:
        waveform = waveform / peak
    return waveform


def _reduce_noise(mel_db: torch.Tensor) -> torch.Tensor:
    noise_floor = mel_db.min(dim=-1, keepdim=True).values
    return torch.clamp(mel_db - noise_floor, min=0.0)


def waveform_to_mel(
    waveform: torch.Tensor,
    sample_rate: int,
    n_fft: int = 1024,
    hop_length: int = 512,
    n_mels: int = 128,
    target_sample_rate: int = 16000,
    denoise: bool = True,
) -> torch.Tensor:
    if sample_rate != target_sample_rate:
        waveform = T.Resample(sample_rate, target_sample_rate)(waveform)

    waveform = _normalize_amplitude(waveform)

    if denoise:
        waveform = AF.highpass_biquad(waveform, target_sample_rate, cutoff_freq=80.0)

    mel = T.MelSpectrogram(
        sample_rate=target_sample_rate,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=n_mels,
    )(waveform)
    mel_db = T.AmplitudeToDB()(mel)

    if denoise:
        mel_db = _reduce_noise(mel_db)

    return mel_db


def to_mel_spectrogram(
    path: str | Path,
    n_fft: int = 1024,
    hop_length: int = 512,
    n_mels: int = 128,
    target_sample_rate: int = 16000,
) -> torch.Tensor:
    waveform, sample_rate = load_audio(path)
    return waveform_to_mel(waveform, sample_rate, n_fft, hop_length, n_mels, target_sample_rate)


def to_spectrogram(
    path: str | Path,
    n_fft: int = 1024,
    hop_length: int = 512,
    target_sample_rate: int = 16000,
) -> torch.Tensor:
    waveform, sample_rate = load_audio(path)

    if sample_rate != target_sample_rate:
        waveform = T.Resample(sample_rate, target_sample_rate)(waveform)

    spec = T.Spectrogram(n_fft=n_fft, hop_length=hop_length)(waveform)
    spec_db = T.AmplitudeToDB()(spec)
    return spec_db


def show_spectrogram(
    spec: torch.Tensor,
    title: str = "Spectrogram",
    sample_rate: int = 22050,
    hop_length: int = 512,
    save_path: str | Path | None = None,
    show_labels: bool = True,
    image_size: tuple[int, int] = (224, 224),
) -> None:
    # spec shape: (1, freq_bins, time) — squeeze channel dim
    data = spec.squeeze(0).cpu().numpy()

    if show_labels:
        fig, ax = plt.subplots(figsize=(12, 5))
        img = ax.imshow(data, origin="lower", aspect="auto", cmap="magma", interpolation="nearest")
        ax.xaxis.set_major_formatter(
            ticker.FuncFormatter(lambda x, _: f"{x * hop_length / sample_rate:.1f}s")
        )
        ax.set_xlabel("Time")
        ax.set_ylabel("Frequency bin")
        ax.set_title(title)
        cbar = fig.colorbar(img, ax=ax, format="%+.0f dB")
        cbar.set_label("Amplitude (dB)")
        plt.tight_layout()
    else:
        dpi = 100
        w_px, h_px = image_size
        fig, ax = plt.subplots(figsize=(w_px / dpi, h_px / dpi), dpi=dpi, frameon=False)
        ax.imshow(data, origin="lower", aspect="auto", cmap="magma", interpolation="nearest")
        ax.axis("off")
        ax.set_position([0, 0, 1, 1])

    if save_path:
        dpi = 100 if not show_labels else 150
        fig.savefig(save_path, dpi=dpi, bbox_inches=None if not show_labels else "tight", pad_inches=0)
    else:
        plt.show()


if __name__ == "__main__":
    import argparse
    matplotlib.use("qtagg")

    parser = argparse.ArgumentParser(description="Visualise a spectrogram from an audio file.")
    parser.add_argument("audio_file", type=Path, help="Path to .mp3 or .wav file")
    parser.add_argument("mode", nargs="?", default="mel", choices=["mel", "spec"], help="Spectrogram type (default: mel)")
    parser.add_argument("--no-labels", action="store_true", help="Hide axes, title, and colorbar")
    args = parser.parse_args()

    if not args.audio_file.exists():
        parser.error(f"File not found: {args.audio_file}")

    hop = 512
    sr = 16000

    if args.mode == "mel":
        result = to_mel_spectrogram(args.audio_file, hop_length=hop, target_sample_rate=sr)
        label = "Mel Spectrogram"
        print(f"Mel spectrogram shape: {result.shape}  (channels, mels, time)")
    else:
        result = to_spectrogram(args.audio_file, hop_length=hop, target_sample_rate=sr)
        label = "Spectrogram"
        print(f"Spectrogram shape: {result.shape}  (channels, freq_bins, time)")

    print(f"Min dB: {result.min():.2f}  Max dB: {result.max():.2f}")
    show_spectrogram(
        result,
        title=f"{label} — {args.audio_file.name}",
        sample_rate=sr,
        hop_length=hop,
        show_labels=not args.no_labels,
    )
