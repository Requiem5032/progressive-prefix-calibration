"""Feedforward forecaster: zero-padded fixed-length prefix -> 14 ODE parameters.

Unlike CNNForecaster/GRUForecaster/TransformerForecaster, which accept a
variable-length prefix natively (pooling, recurrence, or attention all
tolerate any length), a plain feedforward network needs a fixed-size
input. The prefix (length 4-52) is zero-padded up to MAX_LEN=52 before
the first Linear layer, so positions beyond the observed prefix length
are seen by the network as zero.

Three linear layers: Linear -> LayerNorm -> Tanh, repeated once, then
Linear -> Softplus. hidden_dim=64 (matching GRUForecaster's hidden
size) keeps the weight count in the same right-sized range as CNN/GRU/
Transformer.

No position encoding, no mask -- padded slots are literally zero, same
convention as the old NPC MLP's fixed input window.

max_len: the padded input length, default MAX_LEN = 52. main.py's
variable-length epidemic windows pass a longer one; only the first Linear's
input width changes with it (the architecture is otherwise the same).
"""

import torch
import torch.nn as nn

__all__ = ["FNNForecaster", "MAX_LEN"]

MAX_LEN = 52  # class default; main.py passes max_len=78, the longest epidemic window


class FNNForecaster(nn.Module):
    """Zero-padded fixed-length feedforward forecaster: prefix -> ODE parameters.

    Linear(MAX_LEN->hidden) -> LayerNorm -> Tanh ->
    Linear(hidden->hidden) -> LayerNorm -> Tanh ->
    Linear(hidden->output_dim) -> Softplus.
    """

    def __init__(self, output_dim=14, hidden_dim=64, max_len=MAX_LEN):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.max_len = max_len
        self.net = nn.Sequential(
            nn.Linear(max_len, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, output_dim),
            nn.Softplus(),
        )
        # Wide init on the output Linear so initial params span a useful
        # range, same convention as GRUForecaster/TransformerForecaster.
        nn.init.normal_(self.net[-2].weight, mean=0.0, std=0.5)
        nn.init.constant_(self.net[-2].bias, 2.0)  # Softplus(2.0) ~ 2.13

    def forward(self, x):
        """x: (B, max_len) -- zero-padded normalized incident prefix."""
        return self.net(x)

    def predict(self, prefix):
        """Zero-pad a variable-length prefix to max_len, then forward."""
        t = len(prefix)
        if t > self.max_len:
            raise ValueError(
                f"FNNForecaster.predict got prefix length {t} > max_len={self.max_len}"
            )
        x = torch.zeros(self.max_len, dtype=torch.float32)
        x[:t] = torch.as_tensor(prefix, dtype=torch.float32)
        return self.forward(x.unsqueeze(0)).squeeze(0)

    def get_params_at_step(self, x, step):
        """GRU-compatible interface: x (1, T, 1) -> params at step."""
        with torch.no_grad():
            prefix = x[0, :step, 0]  # (step,)
            return self.predict(prefix)
