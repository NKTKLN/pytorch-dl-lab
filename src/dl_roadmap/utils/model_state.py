"""Collect and save full model weights from distributed workers."""

from pathlib import Path

import torch
from loguru import logger
from torch import nn
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_model_state_dict,
)


def save_full_model(
    model: nn.Module,
    path: str | Path,
    *,
    is_main: bool,
) -> Path | None:
    """Gather weights from every rank and write them from the main rank.

    Call on every worker: sharded models need all ranks to materialize a
    complete state dict. Only the main worker writes the file.

    Args:
        model: Prepared model, possibly wrapped by DDP or FSDP2.
        path: File path for the full state dict.
        is_main: Whether this worker owns shared output.

    Returns:
        The written path on the main worker, otherwise None.
    """
    state = get_model_state_dict(
        model,
        options=StateDictOptions(full_state_dict=True, cpu_offload=True),
    )

    if not is_main:
        return None

    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, target)
    logger.debug(f"Saved model weights: {target}")

    return target
