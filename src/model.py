"""LSTM Autoencoder for ECU anomaly detection."""

import torch
import torch.nn as nn

from src.config import config


class Encoder(nn.Module):
    """Encodes a window of sensor readings into a fixed-size latent vector."""

    def __init__(self, input_size: int, hidden_size: int, num_layers: int, latent_dim: int):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden_size, latent_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, input_size)
        Returns:
            latent: (batch, latent_dim)
        """
        _, (h_n, _) = self.lstm(x)
        # Use the top layer's final hidden state
        latent = self.fc(h_n[-1])
        return latent


class Decoder(nn.Module):
    """Decodes a latent vector back into the original window length."""

    def __init__(
        self,
        latent_dim: int,
        hidden_size: int,
        num_layers: int,
        output_size: int,
        seq_len: int,
    ):
        super().__init__()
        self.seq_len = seq_len
        self.lstm = nn.LSTM(
            input_size=latent_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        """
        Args:
            latent: (batch, latent_dim)
        Returns:
            reconstruction: (batch, seq_len, output_size)
        """
        # Repeat latent vector across every timestep
        repeated = latent.unsqueeze(1).repeat(1, self.seq_len, 1)
        out, _ = self.lstm(repeated)
        reconstruction = self.fc(out)
        return reconstruction


class LSTMAutoencoder(nn.Module):
    """Full autoencoder: Encoder → Decoder, trained to minimise reconstruction error."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int = None,
        num_layers: int = None,
        latent_dim: int = None,
        seq_len: int = None,
    ):
        super().__init__()
        hidden_size = hidden_size or config.HIDDEN_SIZE
        num_layers = num_layers or config.NUM_LAYERS
        latent_dim = latent_dim or config.LATENT_DIM
        seq_len = seq_len or config.WINDOW_SIZE

        self.encoder = Encoder(input_size, hidden_size, num_layers, latent_dim)
        self.decoder = Decoder(latent_dim, hidden_size, num_layers, input_size, seq_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, input_size)
        Returns:
            reconstructed: same shape as x
        """
        latent = self.encoder(x)
        return self.decoder(latent)
