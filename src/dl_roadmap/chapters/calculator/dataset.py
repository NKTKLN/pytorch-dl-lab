"""Expression generation and dataset helpers for the calculator chapter."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from random import Random

import pandas as pd
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

ExpressionBatch = tuple[torch.Tensor, torch.Tensor]


@dataclass
class Node:
    """A binary arithmetic expression with integer leaves."""

    is_leaf: bool
    operator: str | None = None
    number: int | None = None
    left: Node | None = None
    right: Node | None = None

    def __str__(self) -> str:
        """Render the expression as a prompt ending with an equals sign."""
        return self._to_str() + "="

    def _to_str(self) -> str:
        """Render the expression with parentheses preserving precedence."""
        if self.is_leaf:
            if self.number is None:
                raise ValueError("Leaf node is missing its number")
            return str(self.number)

        left_node = self._child(self.left)
        right_node = self._child(self.right)
        left = left_node._to_str()
        right = right_node._to_str()

        if self.operator == "*":
            if not left_node.is_leaf and left_node.operator != "*":
                left = f"({left})"

            if not right_node.is_leaf and right_node.operator != "*":
                right = f"({right})"

        elif self.operator == "-" and right_node.operator in ("+", "-"):
            right = f"({right})"

        return f"{left}{self.operator}{right}"

    def evaluate(self) -> int:
        """Evaluate the expression recursively using integer arithmetic."""
        if self.is_leaf:
            if self.number is None:
                raise ValueError("Leaf node is missing its number")
            return self.number

        left = self._child(self.left).evaluate()
        right = self._child(self.right).evaluate()

        match self.operator:
            case "+":
                return left + right
            case "-":
                return left - right
            case "*":
                return left * right
            case _:
                raise ValueError(f"Unsupported operator: {self.operator!r}")

    @staticmethod
    def _child(node: Node | None) -> Node:
        """Return a required child node, rejecting a missing branch."""
        if node is None:
            raise ValueError("Operator node is missing a child")
        return node


class ExpressionGenerator:
    """Generate random binary arithmetic expressions with integer leaves."""

    def __init__(
        self,
        min_number: int = 0,
        max_number: int = 100,
        seed: int | None = None,
    ) -> None:
        """Configure the operand range and an independent random generator.

        Args:
            min_number: Inclusive lower bound for integer leaves.
            max_number: Inclusive upper bound for integer leaves.
            seed: Random seed for reproducible sequences; None uses system entropy.
        """
        self._random = Random(seed)  # noqa: S311
        self.min_number = min_number
        self.max_number = max_number

        self._operators = ("+", "-", "*")
        self._operator_weights = (0.4, 0.3, 0.3)

    def generate(self, num_leaves: int) -> Node:
        """Generate an expression with exactly `num_leaves` integer leaves.

        Args:
            num_leaves: Positive number of integer operands.

        Returns:
            The root of the generated expression tree.

        Raises:
            ValueError: If the requested number of leaves is not positive.
        """
        if num_leaves < 1:
            raise ValueError("num_leaves must be positive")

        if num_leaves == 1:
            number = self._random.randint(self.min_number, self.max_number)
            return Node(is_leaf=True, number=number)

        left_leaves = self._random.randint(1, num_leaves - 1)

        return Node(
            is_leaf=False,
            operator=self._random.choices(
                population=self._operators,
                weights=self._operator_weights,
                k=1,
            )[0],
            left=self.generate(left_leaves),
            right=self.generate(num_leaves - left_leaves),
        )


def generate_expressions(
    count: int | list[int],
    num_leaves: int | list[int],
    generator: ExpressionGenerator | None = None,
) -> pd.DataFrame:
    """Generate expressions together with their string answers and AST roots.

    Args:
        count: Number of expressions to generate per configuration.
        num_leaves: Number of leaves per expression, given either as one
            value for all expressions or as a list aligned with `count`.
        generator: Expression generator to draw from; a fresh default
            generator is created when omitted.

    Returns:
        DataFrame with columns ``expression`` (prompt ending in ``=``),
        ``answer`` (the result as a string), and ``root`` (the root `Node`).

    Raises:
        ValueError: If `count` and `num_leaves` are lists of differing lengths.
    """
    if generator is None:
        generator = ExpressionGenerator()

    if isinstance(num_leaves, int):
        num_leaves = [num_leaves]

    if isinstance(count, int):
        count = [count]

    if len(num_leaves) != len(count):
        raise ValueError("count and num_leaves must have the same length")

    expressions: list[str] = []
    answers: list[str] = []
    roots: list[Node] = []

    for amount, leaves in zip(count, num_leaves, strict=True):
        for _ in range(amount):
            expression = generator.generate(leaves)
            expressions.append(str(expression))
            answers.append(str(expression.evaluate()))
            roots.append(expression)

    return pd.DataFrame({"expression": expressions, "answer": answers, "root": roots})


class ExpressionDataset(Dataset[ExpressionBatch]):
    """Expression-answer pair dataset for calculator training."""

    def __init__(self, df: pd.DataFrame, stoi: dict[str, int]) -> None:
        """Initialize the dataset.

        Args:
            df: DataFrame with ``expression`` and ``answer`` string columns.
            stoi: Character-to-token-id mapping, including ``<PAD>``,
                ``<BOS>``, ``<EOS>``, and ``<UNK>``.
        """
        super().__init__()

        self.df = df.copy()
        self.stoi = stoi

        self._pad_id = stoi["<PAD>"]
        self._unk_id = stoi.get("<UNK>", -1)

    def __len__(self) -> int:
        """Return the number of expression-answer pairs in the dataset."""
        return len(self.df)

    def __getitem__(self, idx: int) -> ExpressionBatch:
        """Return causal-LM inputs and targets for one pair.

        The full sequence is ``<BOS> + expression + answer + <EOS>``.
        Inputs are the sequence without its last token, while targets are
        shifted by one position. Target positions that predict expression
        tokens are replaced with ``<PAD>`` so the loss only scores the answer
        and the trailing ``<EOS>``.

        Args:
            idx: Index of the pair in the dataset.

        Returns:
            Tuple of equally long input and target token id tensors.
        """
        row = self.df.iloc[idx]
        expression_text, answer_text = row["expression"], row["answer"]

        expression_chars = list(expression_text)
        sentence_chars = [
            "<BOS>",
            *expression_chars,
            *list(answer_text),
            "<EOS>",
        ]
        token_ids = [self.stoi.get(ch, self._unk_id) for ch in sentence_chars]

        inputs = torch.tensor(token_ids[:-1], dtype=torch.long)
        targets = torch.tensor(token_ids[1:], dtype=torch.long)
        targets[: len(expression_chars)] = self._pad_id

        return inputs, targets


def make_collate_fn(
    pad_id: int,
) -> Callable[[list[ExpressionBatch]], ExpressionBatch]:
    """Build a collate function padding with `pad_id`.

    Args:
        pad_id: Token id used to pad every sequence in the batch.

    Returns:
        A collate function for `DataLoader`.
    """

    def collate_fn(batch: list[ExpressionBatch]) -> ExpressionBatch:
        """Pad a batch of input and target token id sequences.

        Args:
            batch: Per-example pairs of variable-length sequences.

        Returns:
            Tuple of padded inputs and targets, both shaped
                ``batch_size x max_seq_len``.
        """
        sources, targets = zip(*batch, strict=True)

        return (
            pad_sequence(list(sources), batch_first=True, padding_value=pad_id),
            pad_sequence(list(targets), batch_first=True, padding_value=pad_id),
        )

    return collate_fn
