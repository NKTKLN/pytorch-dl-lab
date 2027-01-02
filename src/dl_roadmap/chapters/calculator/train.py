"""Training entry point for the Transformer calculator."""

import argparse
from copy import deepcopy
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from flint import (
    NullProgress,
    OptimizationConfig,
    TorchLRSchedule,
    TqdmProgress,
    Trainer,
    ValLossEarlyStopping,
    Warmup,
)
from flint.distributed import (
    DistributedCheckpointer,
    DistributedConfig,
    DistributedEpochSchedule,
    DistributedRun,
    distributed,
)
from flint.engine.trainer import Batch
from flint.losses import make_token_loss
from flint.utils import (
    LoadConfig,
    LoggerConfig,
    seed_everything,
    setup_logger,
)
from flint.viz import plot_training_history
from loguru import logger
from torch import nn

from dl_roadmap.chapters.calculator import (
    ExpressionDataset,
    ExpressionGenerator,
    TransformerCalculator,
    generate_expressions,
    make_collate_fn,
)
from dl_roadmap.chapters.calculator.dataset import rewrite_pairs
from dl_roadmap.utils import save_full_model

DEFAULT_CONFIG = "configs/11_transformer_calculator.yaml"
# Preserve the existing log and figure names.
VARIANTS = {"direct": "without_trace", "trace": "with_trace", "rewrite": "rewrite"}


def config_for_mode(config: dict[str, Any], mode: str | None = None) -> dict[str, Any]:
    """Apply one mode's overrides without changing the shared configuration."""
    selected = config["data"]["mode"] if mode is None else mode
    if selected not in VARIANTS:
        raise ValueError(f"Unknown calculator mode: {selected!r}")

    resolved = deepcopy(config)
    overrides = resolved.pop("modes")[selected]
    for section in ("data", "model", "training"):
        resolved[section].update(overrides.get(section, {}))
    resolved["data"]["mode"] = selected
    return resolved


def tokenizer(*, with_trace: bool = True) -> tuple[dict[int, str], dict[str, int]]:
    """Build the character-level vocabulary for arithmetic expressions.

    Args:
        with_trace: Append the newline token for step-by-step targets.

    Returns:
        Tuple of (itos, stoi): token id to token and token to token id.
            Special tokens occupy ids 0-3; digits, operators, and the newline
            separator follow.
    """
    special_tokens = ["<PAD>", "<BOS>", "<EOS>", "<UNK>"]
    alphabet = list("0123456789+-*()=")
    if with_trace:
        alphabet.append("\n")

    tokens = special_tokens + alphabet

    itos = {i: token for i, token in enumerate(tokens)}
    stoi = {token: i for i, token in enumerate(tokens)}

    return itos, stoi


def _sample_expressions(
    count: int | list[int],
    num_leaves: int | list[int],
    generator: ExpressionGenerator,
    min_answer_digits: int,
    with_trace: bool = False,
    keep_roots: bool = True,
) -> pd.DataFrame:
    """Generate expressions, keeping only answers with enough digits.

    Args:
        count: Number of expressions per configuration.
        num_leaves: Leaf count or counts aligned with `count`.
        generator: Expression generator to draw from.
        min_answer_digits: Minimum answer digit count, ignoring a minus sign.
        with_trace: Whether to include the ``trace`` column.
        keep_roots: Keep expression trees for inspection on small splits.

    Returns:
        DataFrame with exactly `count` rows per configuration and columns
        ``expression``, ``answer``, and optionally ``root`` and ``trace``.
    """
    counts = [count] if isinstance(count, int) else count
    leaves = [num_leaves] if isinstance(num_leaves, int) else num_leaves

    frames: list[pd.DataFrame] = []
    for amount, leaf_count in zip(counts, leaves, strict=True):
        accepted: list[pd.DataFrame] = []
        collected = 0
        while collected < amount:
            batch = generate_expressions(
                min(max(amount - collected, 1000), 10_000),
                leaf_count,
                generator=generator,
                with_trace=with_trace,
            )
            if not keep_roots:
                batch = batch.drop(columns="root")
            digits = batch["answer"].str.lstrip("-").str.len()
            batch = batch[digits >= min_answer_digits]
            accepted.append(batch)
            collected += len(batch)
        frames.append(pd.concat(accepted, ignore_index=True).head(amount))

    return pd.concat(frames, ignore_index=True)


def _generate_datasets(
    config: dict[str, Any],
    seed: int,
    run: DistributedRun,
) -> tuple[
    ExpressionDataset,
    ExpressionDataset,
    ExpressionDataset,
    ExpressionDataset,
]:
    """Generate train, validation, in-distribution test, and length-OOD sets.

    Each split uses its own expression generator seeded with `seed` plus a
    fixed offset. Validation and test expressions are deduplicated and filtered
    against every earlier split so evaluation runs on unseen strings only.

    Args:
        config: Data section of the experiment config with keys: min_number,
            max_number, min_answer_digits, mode, and split mappings
            `train`, `val`, `test`, `test_ood`, each holding `num_leaves` and
            `count`.
        seed: Base random seed for expression generation.
        run: Distributed context for this worker.

    Returns:
        Tuple of (train, val, test, test_ood) expression datasets using the
        character vocabulary from `tokenizer()`.
    """
    min_number = config.get("min_number", 10)
    max_number = config.get("max_number", 99)
    min_answer_digits = config.get("min_answer_digits", 3)
    with_trace = config["mode"] == "trace"
    _, stoi = tokenizer(with_trace=with_trace)

    def sample(split: str, split_seed: int) -> pd.DataFrame:
        split_config = config.get(split, {})
        generator = ExpressionGenerator(
            min_number=min_number,
            max_number=max_number,
            seed=split_seed,
        )
        return _sample_expressions(
            split_config.get("count", 0),
            split_config.get("num_leaves", 2),
            generator,
            min_answer_digits,
            with_trace=with_trace,
            keep_roots=split != "train",
        )

    train_df = sample("train", seed)
    seen = set(train_df["expression"])

    val_df = sample("val", seed + 1)
    val_df = val_df[~val_df["expression"].isin(seen)].drop_duplicates("expression")
    seen |= set(val_df["expression"])

    test_df = sample("test", seed + 2)
    test_df = test_df[~test_df["expression"].isin(seen)].drop_duplicates("expression")
    seen |= set(test_df["expression"])

    ood_df = sample("test_ood", seed + 3)
    ood_df = ood_df[~ood_df["expression"].isin(seen)].drop_duplicates("expression")

    # Split first so intermediate states cannot change the held-out prompts.
    if config["mode"] == "rewrite":
        del seen
        train_df = rewrite_pairs(train_df)
        val_df = rewrite_pairs(val_df)

    datasets = (
        ExpressionDataset(train_df, stoi),
        ExpressionDataset(val_df, stoi),
        ExpressionDataset(test_df, stoi),
        ExpressionDataset(ood_df, stoi),
    )

    split_names = ("train", "val", "test", "test_ood")
    split_sizes = ", ".join(
        f"{name}={len(dataset)}"
        for name, dataset in zip(split_names, datasets, strict=True)
    )
    if run.is_main:
        logger.info(f"Dataset split: {split_sizes}")

    return datasets


def _run_training(  # noqa: PLR0913
    run: DistributedRun,
    train_dataset: ExpressionDataset,
    val_dataset: ExpressionDataset,
    model_config: dict[str, Any],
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
        model_config: Model section of the experiment config with keys:
            model_dim, num_heads, num_decoder_layers, ffn_dim, dropout,
            max_length, use_weight_tying.
        training_config: Training section of the experiment config with keys:
            epochs, early_stopping, learning_rate, weight_decay, warmup_steps,
            cosine_decay, grad_clip_norm, label_smoothing, checkpoint_dir,
            checkpoint_every, model_path, show_progress.
        data_config: Data section with batch_size.
        seed: Shared seed for distributed shuffling.

    Returns:
        Tuple of (prepared model, trainer, training history dict with
        "train_loss" and "val_loss" per-epoch lists).
    """
    stoi = train_dataset.stoi
    pad_id = stoi["<PAD>"]

    model = TransformerCalculator(
        stoi=stoi,
        model_dim=int(model_config.get("model_dim", 256)),
        num_heads=int(model_config.get("num_heads", 8)),
        num_decoder_layers=int(model_config.get("num_decoder_layers", 4)),
        ffn_dim=model_config.get("ffn_dim"),
        dropout=float(model_config.get("dropout", 0.1)),
        max_length=int(model_config.get("max_length", 1024)),
        use_weight_tying=bool(model_config.get("use_weight_tying", True)),
    )
    parameters = sum(p.numel() for p in model.parameters())
    if run.is_main:
        logger.info(f"Model: {type(model).__name__} (parameters={parameters})")

    prepared = run.prepare(model)

    learning_rate = float(training_config.get("learning_rate", 3e-4))
    weight_decay = float(training_config.get("weight_decay", 0.01))
    optimizer = torch.optim.AdamW(
        prepared.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    label_smoothing = float(training_config.get("label_smoothing", 0.1))
    loss = make_token_loss(pad_id, label_smoothing=label_smoothing)

    batch_size = int(data_config.get("batch_size", 64))
    collate_fn = make_collate_fn(pad_id)
    train_loader = run.loader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        seed=seed,
        collate_fn=collate_fn,
    )
    val_loader = run.loader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
    )

    epochs = int(training_config.get("epochs", 1))
    scheduler: Warmup | TorchLRSchedule | None = None
    warmup_steps = int(training_config.get("warmup_steps", 0))
    if training_config.get("cosine_decay", False):
        decay_steps = epochs * len(train_loader) - warmup_steps
        if decay_steps <= 0:
            raise ValueError(
                "Cosine decay requires more training steps than warmup steps"
            )
        scheduler = TorchLRSchedule(
            torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=decay_steps),
            every="step",
        )
    if warmup_steps > 0:
        scheduler = Warmup(optimizer, warmup_steps, then=scheduler)

    optimization_config = OptimizationConfig(
        grad_clip_norm=training_config.get("grad_clip_norm", 1.0),
        amp="auto",
    )

    if run.is_main:
        logger.info(
            f"Optimizer: AdamW(lr={learning_rate}, weight_decay={weight_decay}), "
            f"Loss: CrossEntropyLoss(ignore_index={pad_id}, "
            f"label_smoothing={label_smoothing}), "
            f"warmup_steps={warmup_steps}"
        )

    show_progress = bool(training_config.get("show_progress", True))
    trainer: Trainer[Batch] = run.trainer(
        prepared,
        loss.loss_fn,
        optimizer,
        config=optimization_config,
        scheduler=scheduler,
        loss_tracker=loss.loss_tracker,
        progress=TqdmProgress() if show_progress else NullProgress(),
    )

    checkpoint_dir = training_config.get("checkpoint_dir", "")
    model_path = training_config["model_path"]
    stopping_config = training_config.get("early_stopping")
    early_stopping = (
        ValLossEarlyStopping(
            patience=int(stopping_config["patience"]),
            min_delta=float(stopping_config.get("min_delta", 0.0)),
            restore_best_weights=True,
        )
        if stopping_config
        else None
    )
    trainer.fit(
        train_loader,
        val_loader,
        schedule=DistributedEpochSchedule(epochs),
        early_stopping=early_stopping,
        checkpointer=(
            DistributedCheckpointer(
                checkpoint_dir, int(training_config.get("checkpoint_every", 1))
            )
            if checkpoint_dir
            else None
        ),
    )
    history = trainer.state_store.history

    if run.is_main and early_stopping and early_stopping.best_score is not None:
        logger.info(
            f"Restored epoch {early_stopping.best_interval} "
            f"with val_loss={early_stopping.best_score:.6f}"
        )
    save_full_model(prepared, model_path, is_main=run.is_main)

    return prepared, trainer, history


def _save_plots(
    history: dict[str, list[float]],
    visualization_config: dict[str, Any],
    variant: str,
) -> None:
    """Save the train/val loss plot to the configured figures directory.

    Args:
        history: Training history dict with "train_loss" and "val_loss" lists.
        visualization_config: Visualization section of the experiment config with
            keys: figures_dir, show_fig.
        variant: Name of the trained target format.
    """
    figures_dir = Path(visualization_config.get("figures_dir", "reports/figures"))
    figures_dir.mkdir(parents=True, exist_ok=True)
    figure_path = figures_dir / f"{variant}_loss.png"

    plot_training_history(
        history["train_loss"],
        history["val_loss"],
        filename=str(figure_path),
        show_fig=visualization_config.get("show_fig", False),
    )
    logger.info(f"Saved training plot: {figure_path}")


def main(config_path: str = DEFAULT_CONFIG, mode: str | None = None) -> None:
    """Train the mode selected in YAML or overridden on the command line."""
    config = config_for_mode(LoadConfig(config_path).config, mode)
    seed = int(config.get("seed", 42))
    data_config = config["data"]
    variant = VARIANTS[data_config["mode"]]
    logging_config = config.get("logging", {}).copy()
    if logging_config.get("log_path"):
        logging_config["log_path"] = logging_config["log_path"].format(variant=variant)
    setup_logger(LoggerConfig(**logging_config))

    with distributed(DistributedConfig(strategy="auto")) as run:
        if run.is_main:
            logger.info(
                f"Calculator mode={data_config['mode']}, "
                f"weights={config['training']['model_path']}"
            )
        seed_everything(seed)

        train_dataset, val_dataset, _, _ = _generate_datasets(data_config, seed, run)
        _, _, history = _run_training(
            run,
            train_dataset=train_dataset,
            val_dataset=val_dataset,
            model_config=config.get("model", {}),
            training_config=config.get("training", {}),
            data_config=data_config,
            seed=seed,
        )

        if run.is_main and history:
            logger.info(
                f"Last epoch losses: train={history['train_loss'][-1]:.4f}, "
                f"val={history['val_loss'][-1]:.4f}"
            )
            _save_plots(history, config.get("visualization", {}), variant)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--mode", choices=tuple(VARIANTS), help="Override data.mode")
    args = parser.parse_args()
    main(args.config, args.mode)
