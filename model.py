import torch
import torch.nn as nn


def _conv_block(in_ch: int, out_ch: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class SongClassifier(nn.Module):
    """CNN that classifies song spectrograms.

    Input : (batch, 3, H, W)  — RGB spectrogram image, normalised [0, 1]
    Output: (batch, num_classes)  — raw logits
    """

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            _conv_block(3,   32),   # → (B, 32,  H/2,  W/2)
            _conv_block(32,  64),   # → (B, 64,  H/4,  W/4)
            _conv_block(64,  128),  # → (B, 128, H/8,  W/8)
            _conv_block(128, 256),  # → (B, 256, H/16, W/16)
        )
        # Global average pool collapses spatial dims → works for any input size
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))
