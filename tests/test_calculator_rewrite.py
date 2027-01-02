from unittest.mock import patch

import pandas as pd
import torch

from dl_roadmap.chapters.calculator import (
    ExpressionDataset,
    ExpressionGenerator,
    TransformerCalculator,
)
from dl_roadmap.chapters.calculator.dataset import rewrite_pairs, rewrite_steps
from dl_roadmap.chapters.calculator.rewrite import generate_rewrites
from dl_roadmap.chapters.calculator.train import tokenizer


def test_rewrite_training_pairs_and_mask() -> None:
    frame = pd.DataFrame({"expression": ["(12+13)*14+25="]})
    pairs = rewrite_pairs(frame)
    assert pairs.expression.tolist() == ["(12+13)*14+25=", "25*14+25=", "350+25="]
    assert pairs.answer.tolist() == ["25*14+25=", "350+25=", "375"]
    itos, stoi = tokenizer(with_trace=False)
    ds = ExpressionDataset(pairs, stoi)
    for i, (prompt, target) in enumerate(zip(pairs.expression, pairs.answer)):
        inputs, targets = ds[i]
        assert "".join(itos[t] for t in inputs.tolist()) == "<BOS>" + prompt + target
        assert targets[: len(prompt)].eq(stoi["<PAD>"]).all()
        assert "".join(itos[t] for t in targets[len(prompt) :].tolist()) == (
            target + "<EOS>"
        )


def test_rewrites_follow_visible_precedence_and_preserve_negative_operands() -> None:
    assert list(rewrite_steps("10+20+30=")) == ["30+30=", "60"]
    assert list(rewrite_steps("42-(10-20)*30=")) == [
        "42-(-10)*30=",
        "42-(-300)=",
        "342",
    ]
    generator = ExpressionGenerator(10, 99, seed=42)
    for leaves in range(2, 9):
        for _ in range(20):
            tree = generator.generate(leaves)
            prompt = str(tree)
            steps = list(rewrite_steps(prompt))
            assert len(steps) == leaves - 1
            assert steps[-1] == str(tree.evaluate())
            for step in steps:
                assert next(rewrite_steps(prompt)) == step
                prompt = step


def test_inference_reuses_even_an_incorrect_prediction_without_solving() -> None:
    itos, stoi = tokenizer(with_trace=False)
    model = TransformerCalculator(
        stoi, model_dim=8, num_heads=2, num_decoder_layers=1, max_length=64
    ).eval()
    calls = []

    def predict(x: torch.Tensor, max_new_tokens: int) -> torch.Tensor:
        calls.append("".join(itos[t] for t in x[0, 1:].tolist()))
        reply = {"10+20+30=": "31+30=", "31+30=": "61", "12+13=": "12+13="}[calls[-1]]
        continuation = torch.tensor([[*(stoi[c] for c in reply), stoi["<EOS>"]]])
        assert continuation.size(1) <= max_new_tokens
        return torch.cat([x, continuation], dim=1)

    with patch.object(model, "generate", side_effect=predict):
        outputs = generate_rewrites(model, ["10+20+30=", "12+13="])
    assert outputs == ["31+30=\n61", "12+13="]
    assert calls == ["10+20+30=", "12+13=", "31+30="]
