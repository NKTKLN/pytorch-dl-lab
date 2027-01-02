from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import yaml

from dl_roadmap.chapters.calculator import (
    ExpressionDataset,
    ExpressionGenerator,
    TransformerCalculator,
    generate_expressions,
)
from dl_roadmap.chapters.calculator.train import (
    DEFAULT_CONFIG,
    config_for_mode,
    tokenizer,
)


def test_trace_keeps_answers_and_supervises_only_the_suffix() -> None:
    direct = generate_expressions(10, 4, generator=ExpressionGenerator(seed=42))
    traced = generate_expressions(
        10, 4, generator=ExpressionGenerator(seed=42), with_trace=True
    )
    assert traced.expression.equals(direct.expression)
    assert traced.answer.equals(direct.answer)
    itos, stoi = tokenizer(with_trace=True)
    assert tokenizer(with_trace=False)[0] == {
        i: t for i, t in itos.items() if t != "\n"
    }
    dataset = ExpressionDataset(traced, stoi)
    for i, row in enumerate(traced.itertuples()):
        inputs, targets = dataset[i]
        assert inputs.shape == targets.shape
        prompt_length = len(str(row.expression))
        assert str(row.trace).splitlines()[-1] == row.answer
        assert targets[:prompt_length].eq(stoi["<PAD>"]).all()
        suffix = "".join(itos[idx] for idx in targets[prompt_length:].tolist())
        assert suffix == f"\n{row.trace}<EOS>"


def test_calculate_returns_only_the_final_line_of_a_long_trace() -> None:
    _, stoi = tokenizer(with_trace=True)
    model = TransformerCalculator(
        stoi, model_dim=8, num_heads=2, num_decoder_layers=1, max_length=64
    )
    prompt = "(10-20)*30="
    trace = "\n10-20=-10\n(-10)*30=-300\n-300"
    generated = torch.tensor(
        [[stoi["<BOS>"], *(stoi[ch] for ch in prompt + trace), stoi["<EOS>"]]]
    )
    with patch.object(model, "generate", return_value=generated) as generate:
        assert model.calculate(prompt) == "-300"
        assert generate.call_args.kwargs["max_new_tokens"] >= len(trace) + 1


def test_calculator_modes_share_early_stopping_and_isolate_weights() -> None:
    config = yaml.safe_load(Path(DEFAULT_CONFIG).read_text())
    direct = config_for_mode(config, "direct")
    trace = config_for_mode(config, "trace")
    rewrite = config_for_mode(config, "rewrite")
    profiles = [direct, trace, rewrite]

    assert len({p["training"]["model_path"] for p in profiles}) == 3
    assert len({p["training"]["checkpoint_dir"] for p in profiles}) == 3
    for profile in profiles:
        assert (
            profile["training"]["early_stopping"]
            == config["training"]["early_stopping"]
        )
        assert profile["data"]["train"] == config["data"]["train"]
    assert config_for_mode(config)["data"]["mode"] == config["data"]["mode"]
    rewrite["training"]["early_stopping"]["patience"] = 99
    assert direct["training"]["early_stopping"]["patience"] != 99
    with pytest.raises(ValueError, match="Unknown calculator mode"):
        config_for_mode(config, "invalid")
