"""GRU forecaster: variable-length prefix → 14 ODE parameters.

Approach A: GRU processes prefix step-by-step, final hidden state
decodes to 14 parameters.  Same API as CNNForecaster.

Architecture: GRU(1, hidden=64, layers=2, batch_first=True)
              → last hidden → Linear(64→14) → Softplus
"""

import torch
import torch.nn as nn

__all__ = ["GRUForecaster"]


class GRUForecaster(nn.Module):
    """GRU: variable-length prefix → 14 M3 ODE parameters.

    Processes normalized incident prefix through a 2-layer GRU,
    takes the final hidden state, and decodes to 14 parameters
    via a linear head.  Interface mirrors CNNForecaster.
    """

    def __init__(self, output_dim=14, hidden_dim=64, num_layers=2,
                 dropout=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.gru = nn.GRU(
            input_size=1,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Linear(hidden_dim, output_dim)
        self.activation = nn.Softplus()
        # Wide init so initial params span useful range
        nn.init.normal_(self.head.weight, mean=0.0, std=0.5)
        nn.init.constant_(self.head.bias, 2.0)  # Softplus(2.0) ≈ 2.13

    def forward(self, x):
        """x: (B, T, 1) — normalized incident → params: (B, output_dim).

        Uses final hidden state of last layer.
        """
        gru_out, h_n = self.gru(x)                        # h_n: (2, B, hidden)
        last_hidden = h_n[-1]                             # (B, hidden)
        return self.activation(self.head(last_hidden))    # (B, output_dim)

    def predict(self, prefix):
        """Convenience: numpy prefix → 14-dim parameter tensor."""
        t = max(len(prefix), 1)
        x = torch.as_tensor(prefix, dtype=torch.float32).view(1, t, 1)
        return self.forward(x).squeeze(0)

    def get_params_at_step(self, x, step):
        """GRU-native: process x[:, :step, :] → params at step."""
        with torch.no_grad():
            return self.predict(x[0, :step, 0])
