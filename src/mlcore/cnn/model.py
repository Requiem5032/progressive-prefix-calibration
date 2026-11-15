"""CNN forecaster: variable-length conv stack → 14 ODE parameters.

Input: (B, 1, t) — single channel of normalized incident.  Conv1d
accepts any prefix length (≥4 for 2×MaxPool).  AdaptiveAvgPool1d(1)
collapses the time dimension, then one Linear maps to 14 params.

Channels stay flat at 32 (1→32→32) rather than growing to 256 --
right-sized for a network retrained from scratch on a single short
(4-52 step) trajectory per calibration call (no cross-series or
cross-prefix weight sharing), where the previous 1->32->64->128->256
progression put ~75% of its 219k weights in the last conv block alone,
far more than GRU (~38.7k) or Transformer (~17.6k) need for the same
task.

No position encoding, no mask, no zero-padding — only real data.
"""

import torch
import torch.nn as nn

__all__ = ["CNNForecaster"]


class CNNForecaster(nn.Module):
    """Variable-length 1D CNN forecaster (single channel).

    Processes observed prefix of normalized incident through 2 conv
    layers (channels held flat at 32), pools to a global feature
    vector, then one Linear layer decodes the ODE parameters.

    Conv1d(1→32→32) → AdaptiveAvgPool1d(1) → Linear(32→output_dim).
    """

    def __init__(self, output_dim=14):
        super().__init__()
        self.conv = nn.Sequential(
            # Block 1
            nn.Conv1d(1, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(2),                          # L → L/2
            # Block 2
            nn.Conv1d(32, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool1d(2),                          # L → L/4
        )
        self.pool = nn.AdaptiveAvgPool1d(1)            # any L → (B, 32, 1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32, output_dim),
            nn.Softplus(),
        )
        nn.init.constant_(self.head[1].bias, 2.0)

    def forward(self, x):
        """x: (B, 1, t) — normalized incident, actual prefix length."""
        f = self.conv(x)          # (B, 32, t//4)
        f = self.pool(f)          # (B, 32, 1)
        f = f.squeeze(-1)         # (B, 32)
        return self.head(f)

    def predict(self, prefix):
        """Build (1, 1, t) input from variable-length prefix → params."""
        if len(prefix) < 4:
            raise ValueError(
                f"CNNForecaster.predict requires prefix length >= 4 for "
                f"2x MaxPool, got {len(prefix)}"
            )
        x = torch.as_tensor(prefix, dtype=torch.float32).view(1, 1, -1)
        return self.forward(x).squeeze(0)

    def get_params_at_step(self, x, step):
        """GRU-compatible interface: x (1, T, 1) → params at step."""
        with torch.no_grad():
            prefix = x[0, :step, 0]  # (step,)
            return self.predict(prefix)
