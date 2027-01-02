"""Run an expression-rewriting decoder without an external arithmetic engine."""

import re
from collections import defaultdict

import torch

from dl_roadmap.chapters.calculator.model import TransformerCalculator


def _decode(tokens: list[int], itos: dict[int, str], eos: int) -> str:
    """Reject cut-off predictions even if the last emitted token is a digit."""
    if eos not in tokens:
        return "<truncated>"
    return "".join(itos[t] for t in tokens[: tokens.index(eos)])


@torch.inference_mode()
def generate_rewrites(
    model: TransformerCalculator,
    expressions: list[str],
    *,
    max_steps: int = 16,
    batch_size: int = 128,
) -> list[str]:
    """Feed each predicted expression back unchanged until the model emits an integer.

    The decoder chooses the operation, copies the remaining expression and
    generates all result digits. Each new call starts at BOS. Return the emitted
    lines in input order, leaving incomplete attempts without a numeric answer.
    """
    if model.training:
        raise ValueError("Call model.eval() before decoding")
    if max_steps < 1 or batch_size < 1:
        raise ValueError("max_steps and batch_size must be positive")

    stoi = model.stoi
    itos = {idx: token for token, idx in stoi.items()}
    device = model.embedding.weight.device
    context = model.positional_encoding.pe_matrix.size(1)
    lines: list[list[str]] = [[] for _ in expressions]
    active = dict(enumerate(expressions))

    for _ in range(max_steps):
        if not active:
            break
        groups: dict[int, list[int]] = defaultdict(list)
        for i, prompt in active.items():
            groups[len(prompt)].append(i)
        following = {}
        for width, indices in groups.items():
            if width >= context:
                continue
            for start in range(0, len(indices), batch_size):
                rows = indices[start : start + batch_size]
                ids = [[stoi["<BOS>"], *(stoi[ch] for ch in active[i])] for i in rows]
                inputs = torch.tensor(ids, device=device)
                output = model.generate(inputs, max_new_tokens=context - width)
                for i, tokens in zip(
                    rows, output[:, width + 1 :].tolist(), strict=True
                ):
                    text = _decode(tokens, itos, stoi["<EOS>"])
                    if (
                        re.fullmatch(r"[0-9+*()-]+=", text)
                        and text != expressions[i]
                        and text not in lines[i]
                    ):
                        following[i] = text
                    lines[i].append(text)
        active = following

    return ["\n".join(steps) for steps in lines]
