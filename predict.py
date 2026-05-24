import argparse
from collections import Counter
from pathlib import Path

import matplotlib.cm as cm
import matplotlib.colors as mcolors
import numpy as np
import torch
from PIL import Image

from config import config
from model import SongClassifier
from prepare_chunks import chunk_audio, load_audio
from spectrogram import waveform_to_mel


def mel_to_tensor(mel: torch.Tensor) -> torch.Tensor:
    """Apply magma colormap to a mel spectrogram and return a (3, H, W) tensor.

    Replicates the pipeline used during training: same colormap, same size.
    """
    data = mel.squeeze(0).cpu().numpy()
    norm = mcolors.Normalize(vmin=data.min(), vmax=data.max())
    rgba = cm.magma(norm(data))                             # (H, W, 4) float64
    img = Image.fromarray((rgba[:, :, :3] * 255).astype(np.uint8))
    img = img.resize(config.image_size, Image.BILINEAR)
    return torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0


def load_model(
    model_path: Path, device: torch.device
) -> tuple[SongClassifier, dict[str, int]]:
    checkpoint = torch.load(model_path, map_location=device, weights_only=True)
    model = SongClassifier(num_classes=checkpoint["num_classes"]).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint["label_map"]


def find_latest_model(models_dir: Path) -> Path:
    models = sorted(models_dir.glob("model_*.pt"))
    if not models:
        raise FileNotFoundError(f"No model_*.pt found in {models_dir}")
    return models[-1]


def predict(
    audio_path: Path,
    model_path: Path,
) -> str:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, label_map = load_model(model_path, device)
    id_map = {idx: song_id for song_id, idx in label_map.items()}

    waveform, sample_rate = load_audio(audio_path)
    chunks = chunk_audio(waveform, sample_rate, config.chunk_duration, config.step_duration)
    if not chunks:
        raise ValueError(f"Audio too short to produce any {config.chunk_duration}s chunks")

    batch = torch.stack([mel_to_tensor(waveform_to_mel(c, sample_rate)) for c in chunks])
    batch = batch.to(device)

    with torch.no_grad():
        predictions = model(batch).argmax(dim=1).cpu().tolist()

    print(f"{'Chunk':<8} {'Prediction'}")
    print("-" * 30)
    for i, pred in enumerate(predictions):
        print(f"{i:<8} {id_map[pred]}")

    vote_counts = Counter(predictions)
    winner_idx = vote_counts.most_common(1)[0][0]
    return id_map[winner_idx]


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict song ID from an audio file.")
    parser.add_argument("audio_file", type=Path, help="MP3 or WAV file to identify")
    parser.add_argument("--model", type=Path, default=None, help="Path to model .pt file (default: latest in models/)")
    parser.add_argument("--models-dir", type=Path, default=Path("models"), help="Directory to search for models (default: models/)")
    args = parser.parse_args()

    if not args.audio_file.exists():
        parser.error(f"File not found: {args.audio_file}")

    model_path = args.model or find_latest_model(args.models_dir)
    print(f"Model     : {model_path}")
    print(f"Audio     : {args.audio_file}\n")

    song_id = predict(args.audio_file, model_path)
    print(f"Predicted : {song_id}")


if __name__ == "__main__":
    main()
