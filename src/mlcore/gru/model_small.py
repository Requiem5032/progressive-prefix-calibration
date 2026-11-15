"""GRU forecaster, size-comparison variant: same architecture as
GRUForecaster (model.py) but with hidden_dim reduced from 64 to 24 --
~5,894/5,919 params (14/15 output_dim), landing almost exactly at
cnn's own size (5,806/5,839) for a matched-parameter-budget comparison
across architectures, not just a smaller-vs-larger GRU comparison.

Companion to model_large.py's pre-rightsizing CNN comparison, added at
part of the matched-budget comparison: the four architectures are held to
5,500-6,000 weights so that differences between them cannot come from size.
"""

from src.mlcore.gru.model import GRUForecaster

__all__ = ["GRUForecasterSmall"]


class GRUForecasterSmall(GRUForecaster):
    """GRUForecaster with hidden_dim=24 instead of the default 64."""

    def __init__(self, output_dim=14):
        super().__init__(output_dim=output_dim, hidden_dim=24, num_layers=2, dropout=0.1)
