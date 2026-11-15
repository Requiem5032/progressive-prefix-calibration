"""Shared figure-generation primitives: training-loss plotting."""

import matplotlib.pyplot as plt


def save_training_loss_figure(loss_history, best_loss, save_path, *,
                              title="Training Loss", xlabel="Epoch",
                              color="#2c7bb6", best_color="#d7191c"):
    """Save a standard training loss plot.

    Args:
        loss_history: list or array of per-epoch losses.
        best_loss: scalar best loss value to draw as horizontal line.
        save_path: where to write the PNG.
        title, xlabel: axis labels.
        color, best_color: line colors.
    """
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(loss_history, linewidth=1, color=color)
    ax.axhline(best_loss, color=best_color, linestyle="--",
               label=f"best={best_loss:.4f}")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Loss")
    ax.set_title(title)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=600, bbox_inches="tight")
    plt.close(fig)
