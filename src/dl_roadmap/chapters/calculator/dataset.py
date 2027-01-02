"""Expression generation and dataset helpers for the calculator chapter."""

from __future__ import annotations

import ast
from collections.abc import Callable, Iterator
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
            return self._format_operand(self.number)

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
            return self._leaf_number()

        left = self._child(self.left).evaluate()
        right = self._child(self.right).evaluate()

        return self._apply_operator(left, right)

    def evaluate_steps(self, steps: list[str]) -> int:
        """Evaluate the expression and append each operation to `steps`.

        Steps are recorded in post-order, so both operands are already
        evaluated when their operation is appended. Negative operands are
        wrapped in parentheses to keep each step unambiguous.

        Args:
            steps: Mutable list that receives one ``left op right=result``
                string per internal node.

        Returns:
            The integer value of the expression.

        Raises:
            ValueError: If a leaf lacks its number or an operator is unsupported.
        """
        if self.is_leaf:
            return self._leaf_number()

        left = self._child(self.left).evaluate_steps(steps)
        right = self._child(self.right).evaluate_steps(steps)
        result = self._apply_operator(left, right)

        steps.append(
            f"{self._format_operand(left)}{self.operator}"
            f"{self._format_operand(right)}={result}"
        )

        return result

    def trace(self) -> str:
        """Return evaluation steps followed by the final answer.

        Returns:
            Newline-joined steps from `evaluate_steps`, with the final answer
            appended as a separate last line.
        """
        steps: list[str] = []
        answer = self.evaluate_steps(steps)
        steps.append(str(answer))

        return "\n".join(steps)

    def _apply_operator(self, left: int, right: int) -> int:
        """Apply this node's operator to already evaluated operands."""
        match self.operator:
            case "+":
                return left + right
            case "-":
                return left - right
            case "*":
                return left * right
            case _:
                raise ValueError(f"Unsupported operator: {self.operator!r}")

    def _leaf_number(self) -> int:
        """Return the leaf value, rejecting a leaf without a number."""
        if self.number is None:
            raise ValueError("Leaf node is missing its number")
        return self.number

    @staticmethod
    def _format_operand(value: int) -> str:
        """Wrap negative operands in parentheses for readable steps."""
        return f"({value})" if value < 0 else str(value)

    @staticmethod
    def _child(node: Node | None) -> Node:
        """Return a required child node, rejecting a missing branch."""
        if node is None:
            raise ValueError("Operator node is missing a child")
        return node


def _parse_training_tree(node: ast.expr) -> Node:
    """Recover precedence from the visible prompt, independent of its hidden tree."""
    if isinstance(node, ast.Constant) and isinstance(node.value, int):
        return Node(is_leaf=True, number=node.value)
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, ast.USub)
        and isinstance(node.operand, ast.Constant)
        and isinstance(node.operand.value, int)
    ):
        return Node(is_leaf=True, number=-node.operand.value)
    if isinstance(node, ast.BinOp):
        symbol = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*"}.get(type(node.op))
        if symbol:
            return Node(
                is_leaf=False,
                operator=symbol,
                left=_parse_training_tree(node.left),
                right=_parse_training_tree(node.right),
            )
    raise ValueError("Expected integer operands and binary +, - or *")


def rewrite_steps(expression: str) -> Iterator[str]:
    """Build training labels by collapsing one operation per step.

    Parse only the printed expression. For example, both trees behind
    ``10+20+30=`` yield ``30+30=`` followed by ``60``. Inference never calls
    this function.
    """
    root = _parse_training_tree(
        ast.parse(expression.removesuffix("="), mode="eval").body
    )

    def reduce_node(node: Node) -> Iterator[str]:
        if node.is_leaf:
            return
        if node.left is None or node.right is None:
            raise ValueError("Missing operand")
        yield from reduce_node(node.left)
        yield from reduce_node(node.right)
        node.number = node.evaluate()
        node.is_leaf = True
        node.operator = None
        node.left = node.right = None
        yield str(node.number) if node is root else str(root)

    yield from reduce_node(root)


def rewrite_pairs(frame: pd.DataFrame) -> pd.DataFrame:
    """Expand each expression into independent next-state training examples."""
    prompts: list[str] = []
    targets: list[str] = []
    for expression in frame["expression"]:
        prompt = expression
        for target in rewrite_steps(expression):
            prompts.append(prompt)
            targets.append(target)
            prompt = target
    return pd.DataFrame({"expression": prompts, "answer": targets})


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
    *,
    with_trace: bool = False,
) -> pd.DataFrame:
    """Generate expressions together with their string answers and AST roots.

    Args:
        count: Number of expressions to generate per configuration.
        num_leaves: Number of leaves per expression, given either as one
            value for all expressions or as a list aligned with `count`.
        generator: Expression generator to draw from; a fresh default
            generator is created when omitted.
        with_trace: Whether to add a ``trace`` column with newline-separated
            evaluation steps followed by the final answer on its own line.

    Returns:
        DataFrame with columns ``expression`` (prompt ending in ``=``),
        ``answer`` (the result as a string), ``root`` (the root `Node`), and,
        when `with_trace` is True, ``trace``.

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
    traces: list[str] = []
    roots: list[Node] = []

    for amount, leaves in zip(count, num_leaves, strict=True):
        for _ in range(amount):
            expression = generator.generate(leaves)
            expressions.append(str(expression))
            if with_trace:
                trace = expression.trace()
                traces.append(trace)
                answers.append(trace.rsplit("\n", 1)[-1])
            else:
                answers.append(str(expression.evaluate()))
            roots.append(expression)

    if with_trace:
        return pd.DataFrame(
            {
                "expression": expressions,
                "answer": answers,
                "trace": traces,
                "root": roots,
            }
        )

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
        self._has_trace = "trace" in self.df.columns

    def __len__(self) -> int:
        """Return the number of expression-answer pairs in the dataset."""
        return len(self.df)

    def __getitem__(self, idx: int) -> ExpressionBatch:
        """Return causal-LM inputs and targets for one pair.

        Without a trace column the full sequence is
        ``<BOS> + expression + answer + <EOS>``. With a trace column it is
        ``<BOS> + expression + newline + trace + <EOS>``. Inputs are the
        sequence without its last token, while targets are shifted by one
        position. Target positions that predict expression tokens are replaced
        with ``<PAD>`` so the loss only scores the answer (or trace) and the
        trailing ``<EOS>``.

        Args:
            idx: Index of the pair in the dataset.

        Returns:
            Tuple of equally long input and target token id tensors.
        """
        row = self.df.iloc[idx]
        expression_chars = list(row["expression"])

        suffix = ["\n", *list(row["trace"])] if self._has_trace else list(row["answer"])

        sentence_chars = [
            "<BOS>",
            *expression_chars,
            *suffix,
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
