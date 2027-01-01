"""Decoder-only Transformer blocks without cross-attention."""

import torch
from torch import nn

from dl_roadmap.layers.transformers.attention import MultiHeadAttention
from dl_roadmap.layers.transformers.transformer import FFN


class TransformerDecoderOnlyLayer(nn.Module):
    """Pre-norm decoder-only block: masked self-attention and FFN."""

    def __init__(
        self,
        model_dim: int,
        num_heads: int,
        ffn_dim: int | None = None,
        dropout: float = 0.1,
    ) -> None:
        """Initializes the self-attention, FFN, and normalization sub-layers.

        Args:
            model_dim: Size of the input and output embeddings.
            num_heads: Number of self-attention heads.
            ffn_dim: Hidden size of the feed-forward network. Defaults to
                ``4 * model_dim`` inside ``FFN``.
            dropout: Dropout probability applied after each sub-layer.
        """
        super().__init__()

        self.self_attention = MultiHeadAttention(model_dim, num_heads, dropout)

        self.ffn = FFN(model_dim, ffn_dim)

        self.norm_1 = nn.LayerNorm(model_dim)
        self.norm_2 = nn.LayerNorm(model_dim)

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Applies masked pre-norm self-attention followed by a pre-norm FFN.

        Args:
            x: Tensor of shape ``batch_size x seq_len x model_dim``.
            key_padding_mask: Bool mask of shape ``batch_size x seq_len``,
                ``True`` at padded positions to exclude as keys.

        Returns:
            The updated hidden states, same shape as ``x``.
        """
        # Self-attention
        hidden = self.norm_1(x)
        self_output, _ = self.self_attention(
            hidden,
            hidden,
            hidden,
            causal=True,
            key_padding_mask=key_padding_mask,
        )

        x = x + self.dropout(self_output)

        # FFN
        hidden = self.norm_2(x)
        ffn_output = self.ffn(hidden)

        output: torch.Tensor = x + self.dropout(ffn_output)

        return output


class TransformerDecoderOnly(nn.Module):
    """Stack of causal decoder-only blocks with a final normalization."""

    def __init__(
        self,
        model_dim: int,
        num_heads: int,
        num_layers: int,
        ffn_dim: int | None = None,
        dropout: float = 0.1,
    ) -> None:
        """Initializes the stack of decoder-only blocks and the final norm.

        Args:
            model_dim: Size of the input/output embeddings.
            num_heads: Number of attention heads per block.
            num_layers: Number of stacked decoder blocks.
            ffn_dim: Hidden size of each block's feed-forward network.
                Defaults to ``4 * model_dim`` inside ``FFN``.
            dropout: Dropout probability passed to every block.
        """
        super().__init__()

        self.layers = nn.ModuleList(
            [
                TransformerDecoderOnlyLayer(model_dim, num_heads, ffn_dim, dropout)
                for _ in range(num_layers)
            ]
        )
        self.norm = nn.LayerNorm(model_dim)

    def forward(
        self,
        x: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Runs the input through every causal block and a final norm.

        Args:
            x: Decoder input of shape ``batch_size x seq_len x model_dim``.
            key_padding_mask: Bool mask of shape ``batch_size x seq_len``,
                ``True`` at padded positions to exclude as keys.

        Returns:
            The decoder output, same shape as ``x``.
        """
        for layer in self.layers:
            x = layer(x, key_padding_mask=key_padding_mask)

        normalized: torch.Tensor = self.norm(x)

        return normalized
