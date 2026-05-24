# Malayalam Song Detect

Identifies Malayalam songs from audio files using mel spectrograms and a CNN classifier.

## How it works

1. Songs are split into overlapping chunks
2. Each chunk is converted to a mel spectrogram image
3. A CNN is trained to classify spectrogram images by song ID
4. Prediction runs the same pipeline in memory and picks the most voted label across all chunks

## Setup

```bash
uv sync
```

Requires Python 3.13+ and a CUDA 12.6 capable GPU.

## Training

### Full pipeline (recommended)

Runs chunking → spectrogram generation → training in one command:

```bash
uv run python pipeline.py /path/to/songs/
```

Songs must be audio files (`.mp3`, `.wav`, `.flac`) with the **filename as the song ID**:
```
songs/
├── song_001.mp3
├── song_002.mp3
└── song_003.wav
```

The pipeline creates these directories alongside your songs:
```
songs/
├── chunks_10x5/          # 10s WAV chunks, 5s step
└── spectrograms_10x5/    # 224x224 mel spectrogram PNGs
```

Trained models are saved under `models/`:
```
models/
├── model_20260524_143022.pt   # final model
└── loss_20260524_143022.png   # loss curve
```

#### Options

| Flag | Default | Description |
|---|---|---|
| `--epochs` | 20 | Number of training epochs |
| `--batch-size` | 32 | Batch size |
| `--lr` | 0.001 | Learning rate |
| `--models-dir` | `models/` | Where to save models |
| `--base-model` | — | Existing model to update (weights only) |

```bash
uv run python pipeline.py /path/to/songs/ --epochs 50 --batch-size 16 --lr 3e-4
```

### Resume interrupted training

If training is killed, re-running the same command automatically resumes from the last epoch checkpoint.

### Update an existing model with new songs

```bash
uv run python pipeline.py /path/to/songs/ --base-model models/model_20260524_143022.pt
```

---

### Running steps individually

**Step 1 — Generate chunks**
```bash
uv run python prepare_chunks.py /path/to/songs/
```

**Step 2 — Generate spectrograms**
```bash
uv run python prepare_spectrograms.py /path/to/songs/chunks_10x5/
```

**Step 3 — Train**
```bash
uv run python train.py /path/to/songs/spectrograms_10x5/
```

---

## Prediction

Identify a song from an audio file:

```bash
uv run python predict.py song.mp3
```

This prints per-chunk predictions and the final majority vote:

```
Chunk    Prediction
------------------------------
0        song_001
1        song_001
2        song_003
3        song_001

Predicted : song_001
```

Use a specific model instead of the latest:

```bash
uv run python predict.py song.mp3 --model models/model_20260524_143022.pt
```

---

## Visualise a spectrogram

```bash
# interactive window with labels
uv run python spectrogram.py song.mp3

# clean image (no axes or labels)
uv run python spectrogram.py song.mp3 --no-labels
```

## Configuration

Chunk duration and step size are set in `pipeline.py`:

```python
config = ModelConfig(chunk_duration=10.0, step_duration=5.0)
```

The default values in `config.py` (used by `prepare_chunks.py` and `predict.py`) are `chunk_duration=3.0, step_duration=2.0`. Make sure the config used during prediction matches the one used during training.
