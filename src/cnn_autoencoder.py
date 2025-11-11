import torch
import torch.nn as nn

class CNNAutoencoder(nn.Module):
    def __init__(self):
        super(CNNAutoencoder, self).__init__()

        # Encoder
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=2, padding=1),  # 64 → 32
            nn.ReLU(True),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), # 32 → 16
            nn.ReLU(True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), # 16 → 8
            nn.ReLU(True),
        )

        # Decoder
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 3, stride=2, output_padding=1, padding=1),  # 8 → 16
            nn.ReLU(True),
            nn.ConvTranspose2d(32, 16, 3, stride=2, output_padding=1, padding=1),  # 16 → 32
            nn.ReLU(True),
            nn.ConvTranspose2d(16, 1, 3, stride=2, output_padding=1, padding=1),   # 32 → 64
            nn.Sigmoid()
        )

    def forward(self, x):
        z = self.encoder(x)
        out = self.decoder(z)
        return out
