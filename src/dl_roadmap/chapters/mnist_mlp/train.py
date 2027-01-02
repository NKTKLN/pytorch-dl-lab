"""Training entry point for the MLP MNIST classifier."""

from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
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
from flint.viz import plot_confusion_matrix, plot_training_history
from loguru import logger
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

from dl_roadmap.chapters.mnist_mlp.model import MLP_MNIST
from dl_roadmap.utils import save_full_model


def _generate_datasets(
    config: dict[str, Any],
    run: DistributedRun,
) -> tuple[Dataset[Any], Dataset[Any]]:
    """Load MNIST (downloading it if needed) into train and validation datasets.

    Only the main worker downloads; the others wait for it and then load the
    shared files, avoiding concurrent writes to the same archive.

    Args:
        config: Data section of the experiment config with keys: root.
        run: Distributed context for this worker.

    Returns:
        Tuple of (train_dataset, val_dataset).
    """
    root = config.get("root", "data/raw")

    if run.is_main:
        logger.info(f"Loading MNIST from '{root}'")

    transform = transforms.ToTensor()
    if run.is_main:
        train_dataset = datasets.MNIST(
            root=root, train=True, download=True, transform=transform
        )
        val_dataset = datasets.MNIST(
            root=root, train=False, download=True, transform=transform
        )
    if run.world_size > 1:
        dist.barrier()
    if not run.is_main:
        train_dataset = datasets.MNIST(
            root=root, train=True, download=False, transform=transform
        )
        val_dataset = datasets.MNIST(
            root=root, train=False, download=False, transform=transform
        )

    if run.is_main:
        logger.info(
            f"Dataset split: train={len(train_dataset)}, val={len(val_dataset)}"
        )

    return train_dataset, val_dataset


def _run_training(
    run: DistributedRun,
    train_dataset: Dataset[Any],
    val_dataset: Dataset[Any],
    training_config: dict[str, Any],
    data_config: dict[str, Any],
    seed: int,
) -> tuple[nn.Module, Trainer[Batch], dict[str, list[float]]]:
    """Build the model, optimizer, and trainer, then run the training loop.

    Args:
        run: Distributed context for this worker; auto picks one device,
            DDP, HSDP or FSDP2.
        train_dataset: Training split.
        val_dataset: Validation split.
        training_config: Training section of the experiment config with keys:
            epochs, checkpoint_dir, checkpoint_every, learning_rate,
            model_path, show_progress.
        data_config: Data section with batch_size.
        seed: Shared seed for distributed shuffling.

    Returns:
        Tuple of (prepared model, trainer, training history dict with
        "train_loss" and "val_loss" per-epoch lists).
    """
    model = MLP_MNIST()
    if run.is_main:
        logger.info(f"Model: {type(model).__name__}")

    prepared = run.prepare(model)

    lr = training_config.get("learning_rate", 1e-3)
    optimizer = torch.optim.Adam(prepared.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()
    if run.is_main:
        logger.info(f"Optimizer: Adam(lr={lr}), Loss: CrossEntropyLoss")

    batch_size = data_config.get("batch_size", 64)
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
    model_path = training_config.get("model_path", "models/mnist_mlp/mlp_mnist.pt")
    save_full_model(prepared, model_path, is_main=run.is_main)

    return prepared, trainer, history


def _save_plots(
    trainer: Trainer[Batch],
    val_dataset: Dataset[Any],
    history: dict[str, list[float]],
    visualization_config: dict[str, Any],
    batch_size: int,
    *,
    is_main: bool,
) -> None:
    """Save the loss curve and a validation-set confusion matrix.

    Run on every worker so collective forward passes stay aligned; only the
    main worker writes files and logs.

    Args:
        trainer: Trained trainer with global prediction support.
        val_dataset: Validation split.
        history: Training history dict with "train_loss" and "val_loss" lists.
        visualization_config: Visualization section of the experiment config with keys:
            figures_dir, show_fig.
        batch_size: Batch size for the full validation loader.
        is_main: Whether this worker owns shared output.
    """
    full_val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    logits = trainer.predict(full_val_loader)
    y_pred = logits.argmax(dim=1)
    y_val = torch.cat([labels for _, labels in full_val_loader])

    if not is_main:
        return

    figures_dir = Path(visualization_config.get("figures_dir", "reports/figures"))
    figures_dir.mkdir(parents=True, exist_ok=True)
    show_fig = visualization_config.get("show_fig", False)

    loss_path = figures_dir / "train-val-loss.png"
    plot_training_history(
        history["train_loss"],
        history["val_loss"],
        filename=str(loss_path),
        show_fig=show_fig,
    )
    logger.info(f"Saved training plot: {loss_path}")

    confusion_path = figures_dir / "confusion-matrix.png"
    plot_confusion_matrix(
        y_pred, y_val, filename=str(confusion_path), show_fig=show_fig
    )
    logger.info(f"Saved confusion matrix: {confusion_path}")


def main() -> None:
    """Load config, configure logging, and run training."""
    config_loader = LoadConfig("configs/02_mlp_mnist.yaml")
    config = config_loader.config

    setup_logger(LoggerConfig(**config.get("logging", {})))

    seed = int(config.get("seed", 42))
    data_config = config.get("data", {})

    with distributed(DistributedConfig(strategy="auto")) as run:
        seed_everything(seed)

        train_dataset, val_dataset = _generate_datasets(data_config, run)

        _, trainer, history = _run_training(
            run,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            training_config=config.get("training", {}),
            data_config=data_config,
            seed=seed,
        )

        _save_plots(
            trainer,
            val_dataset,
            history,
            config.get("visualization", {}),
            data_config.get("batch_size", 64),
            is_main=run.is_main,
        )


if __name__ == "__main__":
    main()
