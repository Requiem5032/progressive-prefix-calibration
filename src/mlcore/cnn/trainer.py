"""Training and tuning for the CNN forecaster."""

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from src.mlcore.cnn.model import CNNForecaster
from src.odecore.functions_m3 import integrate_m3_batched
from src.config import MLFLOW_TRACKING_URI
from src.utils.mlflow_logger import (
    log_metrics,
    log_params,
    set_experiment,
    set_tracking_uri,
    start_run,
)

__all__ = ["train_cnn", "tune_cnn"]


def train_cnn(
    model: CNNForecaster,
    trajectories: list,
    *,
    epochs: int = 50,
    lr: float = 1e-3,
    weight_decay: float = 1e-5,
    device: str = "cpu",
    sparse_prefixes: list | None = None,
    mono_weight: float = 1.0,
    checkpoint_path: str | None = None,
):
    """Train CNN forecaster with batched ODE integration.

    For each trajectory, CNN predicts params for every prefix,
    stacks them, runs one vectorized ODE call, then backprops
    through all prefixes jointly.  One optimizer step per trajectory.
    """
    if sparse_prefixes is None:
        sparse_prefixes = [4, 6, 8, 12, 16, 20, 28, 36, 48, 52]

    model = model.to(device)
    model.train()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=weight_decay,
    )
    criterion = nn.MSELoss()

    loss_history = []
    best_loss = float("inf")
    best_state = None

    pbar = tqdm(range(epochs), desc="  Epochs", leave=False, unit="ep")
    for epoch in pbar:
        epoch_losses = []
        indices = np.random.permutation(len(trajectories))

        for idx in indices:
            norm_inc = np.asarray(trajectories[idx], dtype=np.float64)
            T = len(norm_inc)
            target = torch.as_tensor(norm_inc, device=device)

            # CNN predicts params for all applicable prefixes
            prefix_predictions = []
            for t in sparse_prefixes:
                if t > T:
                    continue
                prefix_predictions.append(model.predict(norm_inc[:t]))
            if not prefix_predictions:
                continue
            stacked = torch.stack(prefix_predictions).to(device)

            try:
                cum = integrate_m3_batched(stacked, T)
                inc_pred = torch.diff(cum, dim=1,
                    prepend=torch.zeros(len(prefix_predictions), 1, device=device))
            except Exception:
                continue

            # Per-prefix losses
            losses = []
            for i, t in enumerate(sparse_prefixes):
                if t > T:
                    continue
                l = criterion(inc_pred[i], target)
                if torch.isfinite(l):
                    losses.append((t, l))
            if not losses:
                continue

            # Mean MSE + optional monotonicity penalty
            traj_loss = sum(l for _, l in losses) / len(losses)
            if mono_weight > 0 and len(losses) >= 2:
                losses.sort(key=lambda x: x[0])
                mono_penalty = torch.tensor(0.0, device=device)
                for i in range(1, len(losses)):
                    mono_penalty = mono_penalty + torch.clamp(
                        losses[i][1] - losses[i - 1][1], min=0.0,
                    )
                traj_loss = traj_loss + mono_weight * mono_penalty

            optimizer.zero_grad(set_to_none=True)
            traj_loss.backward()
            optimizer.step()
            epoch_losses.append(traj_loss.item())

        if not epoch_losses:
            continue

        avg_loss = float(np.mean(epoch_losses))
        loss_history.append(avg_loss)

        if avg_loss < best_loss:
            best_loss = avg_loss
            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }
            if checkpoint_path:
                torch.save(best_state, checkpoint_path)

        pbar.set_postfix(loss=f"{avg_loss:.4f}", best=f"{best_loss:.4f}")

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, loss_history, best_loss


def tune_cnn(
    trajectories: list,
    *,
    epochs: int = 50,
    n_trials: int = 50,
    seed: int = 42,
    device: str = "cpu",
    warmup_frac: float = 0.3,
    startup_frac: float = 0.3,
    study_stop_frac: float = 0.3,
):
    """Tune CNN hyperparameters with Optuna, return best params dict.

    Parameters
    ----------
    warmup_frac : float
        Fraction of epochs before pruning becomes active (default 0.3).
    startup_frac : float
        Fraction of n_trials before pruning becomes active (default 0.3).
    study_stop_frac : float
        Fraction of n_trials without improvement to stop the study (default 0.3).
    """
    import optuna

    set_tracking_uri(MLFLOW_TRACKING_URI)
    set_experiment("cnn_tuning")

    class _StudyEarlyStopper:
        def __init__(self, patience):
            self.patience = patience
            self._best = float("inf")
            self._no_improve = 0

        def __call__(self, study, trial):
            if study.best_value < self._best:
                self._best = study.best_value
                self._no_improve = 0
            else:
                self._no_improve += 1
            if self._no_improve >= self.patience:
                study.stop()

    warmup_steps = max(1, int(epochs * warmup_frac))
    startup_trials = max(1, int(n_trials * startup_frac))
    study_patience = max(1, int(n_trials * study_stop_frac))

    def objective(trial):
        lr = trial.suggest_float("lr", 1e-5, 1e-2, log=True)
        weight_decay = trial.suggest_float("weight_decay", 1e-7, 1e-4, log=True)

        model = CNNForecaster(output_dim=14)
        _, _, best_loss = train_cnn(
            model, trajectories,
            epochs=epochs, lr=lr, weight_decay=weight_decay,
            device=device,
        )

        # Log trial to MLflow
        with start_run(run_name=f"trial_{trial.number:03d}", nested=True):
            log_params({"lr": lr, "weight_decay": weight_decay,
                        "epochs": epochs})
            log_metrics({"best_loss": best_loss})

        return best_loss

    sampler = optuna.samplers.TPESampler(seed=seed)
    pruner = optuna.pruners.MedianPruner(
        n_startup_trials=startup_trials,
        n_warmup_steps=warmup_steps,
    )
    study = optuna.create_study(
        study_name="cnn_forecaster_tuning",
        direction="minimize",
        sampler=sampler,
        pruner=pruner,
    )

    with start_run(run_name="cnn_tuning_parent"):
        log_params({"n_trials": n_trials, "epochs": epochs, "seed": seed,
                    "warmup_frac": warmup_frac, "startup_frac": startup_frac,
                    "study_stop_frac": study_stop_frac})
        study.optimize(
            objective,
            n_trials=n_trials,
            show_progress_bar=True,
            callbacks=[_StudyEarlyStopper(study_patience)],
        )

        best = study.best_params
        log_metrics({"best_loss": study.best_value})
        log_params({"best_lr": best["lr"],
                   "best_weight_decay": best["weight_decay"]})
    n_completed = len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE])
    print(f"\nTuning complete — best loss: {study.best_value:.6f} "
          f"({n_completed}/{n_trials} trials completed)")
    print(f"  best params: lr={best['lr']:.2e}, wd={best['weight_decay']:.2e}")
    return best, study.best_value
