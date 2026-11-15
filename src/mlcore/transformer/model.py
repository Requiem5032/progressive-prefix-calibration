"""Transformer forecaster: variable-length prefix -> ODE parameters.

Simple encoder-only Transformer, for experimentation alongside
CNNForecaster and GRUForecaster. Same API as both: predict(prefix)
takes a variable-length 1D prefix of normalized incident and returns
output_dim ODE parameters.

Input: (B, t, 1) -> Linear(1->d_model) embedding + sinusoidal
positional encoding -> TransformerEncoder -> mean-pool over the
sequence -> Linear(d_model->output_dim) + Softplus.

No mask, no padding — only real data, same convention as
CNNForecaster/GRUForecaster. Sinusoidal (not learned) positional
encoding so arbitrary prefix lengths (4..52) work with no max-length
cap.
"""

import math
import torch
import torch.nn as nn

__all__ = ["TransformerForecaster"]


def _sinusoidal_positional_encoding(t, d_model, device):
    """Standard sinusoidal PE, computed on the fly for length t."""
    position = torch.arange(t, device=device).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, d_model, 2, device=device) * (-math.log(10000.0) / d_model)
    )
    pe = torch.zeros(t, d_model, device=device)
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term[: pe[:, 1::2].shape[1]])
    return pe  # (t, d_model)


class TransformerForecaster(nn.Module):
    """Small encoder-only Transformer: variable-length prefix -> ODE params.

    Deliberately lightweight (d_model=32, 2 layers, 4 heads) since it is
    trained from scratch on a single short (4-52 step) trajectory per
    calibration call, same regime as CNNForecaster/GRUForecaster.
    """

    def __init__(self, output_dim=14, d_model=32, nhead=4, num_layers=2,
                 dim_feedforward=64, dropout=0.1):
        super().__init__()
        self.d_model = d_model

        self.embed = nn.Linear(1, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.head = nn.Sequential(
            nn.Linear(d_model, output_dim),
            nn.Softplus(),
        )
        nn.init.normal_(self.head[0].weight, mean=0.0, std=0.5)
        nn.init.constant_(self.head[0].bias, 2.0)  # Softplus(2.0) ≈ 2.13

    def forward(self, x):
        """x: (B, t, 1) — normalized incident, actual prefix length."""
        B, t, _ = x.shape
        h = self.embed(x)  # (B, t, d_model)
        pe = _sinusoidal_positional_encoding(t, self.d_model, x.device)
        h = h + pe.unsqueeze(0)
        h = self.encoder(h)  # (B, t, d_model)
        pooled = h.mean(dim=1)  # (B, d_model)
        return self.head(pooled)

    def predict(self, prefix):
        """Build (1, t, 1) input from variable-length prefix -> params."""
        x = torch.as_tensor(prefix, dtype=torch.float32).view(1, -1, 1)
        return self.forward(x).squeeze(0)

    def get_params_at_step(self, x, step):
        """GRU-compatible interface: x (1, T, 1) -> params at step."""
        with torch.no_grad():
            prefix = x[0, :step, 0]  # (step,)
            return self.predict(prefix)
