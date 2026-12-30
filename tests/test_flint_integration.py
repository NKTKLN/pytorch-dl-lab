from pathlib import Path

import torch
from flint.distributed import DistributedConfig, DistributedEpochSchedule, distributed
from flint.utils import load_model
from torch import nn
from torch.utils.data import TensorDataset

from dl_roadmap.utils import save_full_model


def test_flint_auto_training_runs_on_one_device() -> None:
    with distributed(DistributedConfig(strategy="auto")) as run:
        torch.manual_seed(0)
        model = nn.Linear(2, 1)
        prepared = run.prepare(model)
        optimizer = torch.optim.SGD(prepared.parameters(), lr=0.1)
        trainer = run.trainer(prepared, nn.MSELoss(), optimizer)

        dataset = TensorDataset(torch.randn(8, 2), torch.randn(8, 1))
        loader = run.loader(dataset, batch_size=4, shuffle=False)

        trainer.fit(loader, loader, schedule=DistributedEpochSchedule(1))

        assert len(trainer.state_store.history["train_loss"]) == 1
        assert len(trainer.state_store.history["val_loss"]) == 1


def test_save_full_model_roundtrip(tmp_path: Path) -> None:
    model = nn.Linear(2, 1)
    path = tmp_path / "model.pt"

    written = save_full_model(model, path, is_main=True)

    assert written == path
    restored = nn.Linear(2, 1)
    load_model(restored, path)
    assert torch.equal(restored.weight, model.weight)
    assert torch.equal(restored.bias, model.bias)
