"""Transformer forecaster, size-comparison variant: same architecture
as TransformerForecaster (model.py) but with d_model reduced from 32
to 18 (nhead 4->2, dim_feedforward 64->36) -- 5,882 / 5,939 weights
(14 / 17 outputs), close to the CNN's 5,870 / 5,969 (with the LayerNorm
main.py adds) and the GRU's 5,894 / 5,969, for a matched-parameter-
budget comparison across the four architectures.

Third in the same size-comparison series as cnn/model_large.py (more
params made cnn strictly worse) and gru/model_small.py (fewer params,
matched to cnn's budget).
"""

from src.mlcore.transformer.model import TransformerForecaster

__all__ = ["TransformerForecasterSmall"]


class TransformerForecasterSmall(TransformerForecaster):
    """TransformerForecaster with d_model=18, nhead=2, dim_feedforward=36
    instead of the default d_model=32, nhead=4, dim_feedforward=64."""

    def __init__(self, output_dim=14):
        super().__init__(output_dim=output_dim, d_model=18, nhead=2,
                          num_layers=2, dim_feedforward=36, dropout=0.1)
