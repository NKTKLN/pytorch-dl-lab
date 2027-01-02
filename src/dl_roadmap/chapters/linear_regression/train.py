"""Training entry point for the linear regression example."""

from pathlib import Path
from typing import Any

import torch
from flint import (
    NullProgress,
    TqdmProgress,
    Trainer,
)
from flint.distributed import (
    DistributedCheckpointer,
    DistributedConfig,
    DistributedEpochSchedule,
    DistributedRun,
    distributed,
)
from flint.engine.trainer import Batch
from flint.utils import LoadConfig, LoggerConfig, seed_everything, setup_logger
from flint.viz import plot_training_history
from loguru import logger
from torch import nn
from torch.utils.data import TensorDataset

from dl_roadmap.data import make_synthetic_regression_dataset
from dl_roadmap.utils import save_full_model


def _generate_datasets(
    config: dict[str, Any],
) -> tuple[TensorDataset, TensorDataset]:
    """Generate synthetic regression data as train and validation datasets.

    Args:
        config: Data section of the experiment config with keys:
            n_samples, n_features, noise.

    Returns:
        Tuple of (train_dataset, val_dataset).
    """
    n_features = config.get("n_features", 1)
    n_samples = config.get("n_samples", 250)
    noise = config.get("noise", 25.0)

    logger.info(
        f"Generating dataset: n_samples={n_samples}, "
        f"n_features={n_features}, noise={noise}"
    )

    X_train, X_val, y_train, y_val, real_coef, real_bias = (
        make_synthetic_regression_dataset(
            n_samples=n_samples,
            n_features=n_features,
            noise=noise,
        )
    )

    logger.info(f"Dataset split: train={len(X_train)}, val={len(X_val)}")
    logger.info(f"Real params: coef={real_coef}, bias={real_bias:.4f}")

    return (
        TensorDataset(X_train, y_train),
        TensorDataset(X_val, y_val),
    )


def _run_training(  # noqa: PLR0913
    run: DistributedRun,
    train_dataset: TensorDataset,
    val_dataset: TensorDataset,
    n_features: int,
    training_config: dict[str, Any],
    data_config: dict[str, Any],
    seed: int,
) -> dict[str, list[float]]:
    """Build the model, optimizer, and trainer, then run the training loop.

    Args:
        run: Distributed context for this worker; auto picks one device,
            DDP, HSDP or FSDP2.
        train_dataset: Training split.
        val_dataset: Validation split.
        n_features: Number of input features; determines the model input size.
        training_config: Training section of the experiment config with keys:
            epochs, checkpoint_dir, checkpoint_every, learning_rate,
            model_path, show_progress.
        data_config: Data section with batch_size.
        seed: Shared seed for distributed shuffling.

    Returns:
        Training history dict with "train_loss" and "val_loss" per-epoch lists.
    """
    model = nn.Linear(n_features, 1)
    if run.is_main:
        logger.info(f"Model: Linear({n_features} -> 1)")

    prepared = run.prepare(model)

    lr = training_config.get("learning_rate", 1e-2)
    optimizer = torch.optim.SGD(prepared.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    if run.is_main:
        logger.info(f"Optimizer: SGD(lr={lr}), Loss: MSELoss")

    batch_size = data_config.get("batch_size", 32)
    show_progress = training_config.get("show_progress", True)

    trainer: Trainer[Batch] = run.trainer(
        prepared,
        loss_fn,
        optimizer,
        progress=TqdmProgress() if show_progress else NullProgress(),
    )

    train_loader = run.loader(
        train_dataset, batch_size=batch_size, shuffle=True, seed=seed
    )
    val_loader = run.loader(val_dataset, batch_size=batch_size, shuffle=False)

    checkpoint_dir = training_config.get("checkpoint_dir", "")
    trainer.fit(
        train_loader,
        val_loader,
        schedule=DistributedEpochSchedule(training_config.get("epochs", 1)),
        checkpointer=(
            DistributedCheckpointer(
                checkpoint_dir, training_config.get("checkpoint_every", 1)
            )
            if checkpoint_dir
            else None
        ),
    )
    history = trainer.state_store.history
    model_path = training_config.get(
        "model_path", "models/linear_regression/linear_regression.pt"
    )
    save_full_model(prepared, model_path, is_main=run.is_main)

    plan = run.plan_for(prepared)
    if run.is_main and (plan is None or plan.mode in {"single", "ddp"}):
        logger.info(
            f"Model params: coef={model.weight.detach().cpu().numpy()}, "
            f"bias={model.bias.detach().cpu().item()}"
        )
    return history


def _save_plots(
    history: dict[str, list[float]],
    visualization_config: dict[str, Any],
) -> None:
    """Save the train/val loss plot to the configured figures directory.

    Args:
        history: Training history dict with "train_loss" and "val_loss" lists.
        visualization_config: Visualization section of the experiment config with keys:
            figures_dir, show_fig.
    """
    figures_dir = Path(visualization_config.get("figures_dir", "reports/figures"))
    figures_dir.mkdir(parents=True, exist_ok=True)
    figure_path = figures_dir / "train-val-loss.png"

    plot_training_history(
        history["train_loss"],
        history["val_loss"],
        filename=str(figure_path),
        show_fig=visualization_config.get("show_fig", False),
    )
    logger.info(f"Saved training plot: {figure_path}")


def main() -> None:
    """Load config, configure logging, and run training."""
    config_loader = LoadConfig("configs/01_linear_regression.yaml")
    config = config_loader.config

    setup_logger(LoggerConfig(**config.get("logging", {})))

    seed = int(config.get("seed", 42))
    data_config = config.get("data", {})

    with distributed(DistributedConfig(strategy="auto")) as run:
        seed_everything(seed)

        train_dataset, val_dataset = _generate_datasets(data_config)

        history = _run_training(
            run,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            n_features=data_config.get("n_features", 1),
            training_config=config.get("training", {}),
            data_config=data_config,
            seed=seed,
        )

        if run.is_main:
            _save_plots(history, config.get("visualization", {}))


if __name__ == "__main__":
    main()
