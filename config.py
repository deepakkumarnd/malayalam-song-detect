from dataclasses import dataclass


@dataclass
class ModelConfig:
    # Audio chunking
    chunk_duration: float = 3.0
    step_duration: float = 2.0

    # Mel spectrogram
    sample_rate: int = 16000
    n_fft: int = 1024
    hop_length: int = 512
    n_mels: int = 128

    # Spectrogram image size fed to the CNN
    image_size: tuple[int, int] = (224, 224)


config = ModelConfig(chunk_duration=5, step_duration=1)
