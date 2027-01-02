"""Transformer calculator model."""

import math

import torch
from torch import nn

from dl_roadmap.layers.transformers import PositionalEncoding, TransformerDecoderOnly


class TransformerCalculator(nn.Module):
    """Decoder-only Transformer calculator."""

    def __init__(  # noqa: PLR0913
        self,
        stoi: dict[str, int],
        model_dim: int = 256,
        num_heads: int = 8,
        num_decoder_layers: int = 4,
        ffn_dim: int | None = None,
        dropout: float = 0.1,
        max_length: int = 1024,
        use_weight_tying: bool = True,
    ) -> None:
        """Initializes the embeddings, decoder stack, and output projection.

        Args:
            stoi: Token-to-id mapping containing the ``<PAD>`` token.
            model_dim: Size of the token embeddings and hidden states.
            num_heads: Number of attention heads per decoder block.
            num_decoder_layers: Number of stacked decoder-only blocks.
            ffn_dim: Hidden size of the block feed-forward networks.
                Defaults to ``4 * model_dim`` inside ``FFN``.
            dropout: Dropout probability passed to the decoder and embeddings.
            max_length: Maximum sequence length supported by positional encoding.
            use_weight_tying: Whether the output projection shares its weight
                matrix with the token embedding.

        Raises:
            ValueError: If `stoi` does not contain the ``<PAD>`` token.
        """
        super().__init__()

        if "<PAD>" not in stoi:
            raise ValueError("stoi must contain the '<PAD>' token")

        self.stoi = stoi
        self.pad_id = stoi["<PAD>"]
        self.model_dim = model_dim
        self.use_weight_tying = use_weight_tying

        self.embedding = nn.Embedding(
            num_embeddings=len(stoi),
            embedding_dim=model_dim,
            padding_idx=self.pad_id,
        )
        self.positional_encoding = PositionalEncoding(
            model_dim=model_dim,
            max_length=max_length,
        )

        self.decoder = TransformerDecoderOnly(
            model_dim=model_dim,
            num_heads=num_heads,
            num_layers=num_decoder_layers,
            ffn_dim=ffn_dim,
            dropout=dropout,
        )

        self.dropout = nn.Dropout(dropout)

        self.output_projection = nn.Linear(model_dim, len(stoi))

        # Weight tying: the projection keeps its own bias either way.
        if use_weight_tying:
            self.output_projection.weight = self.embedding.weight

        self._init_weights()

    def _init_weights(self) -> None:
        """Rescales the token embeddings to match the ``sqrt(model_dim)`` scaling.

        An untied output projection is drawn from the same distribution, so
        that toggling `use_weight_tying` changes the sharing and nothing else.
        """
        nn.init.normal_(self.embedding.weight, mean=0.0, std=self.model_dim**-0.5)

        if not self.use_weight_tying:
            nn.init.normal_(
                self.output_projection.weight, mean=0.0, std=self.model_dim**-0.5
            )

        with torch.no_grad():
            self.embedding.weight[self.pad_id].zero_()

    def _embed(self, x: torch.Tensor) -> torch.Tensor:
        """Embeds token ids, adds positional encoding, and applies dropout.

        Args:
            x: Token ids of shape ``batch_size x seq_len``.

        Returns:
            The embedded, positionally encoded tensor, shaped
            ``batch_size x seq_len x model_dim``.
        """
        x = self.embedding(x) * math.sqrt(self.model_dim)
        x = self.positional_encoding(x)
        embedded: torch.Tensor = self.dropout(x)

        return embedded

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Computes next-token logits for each position of the input sequence.

        Args:
            x: Token ids of shape ``batch_size x seq_len``.

        Returns:
            Logits of shape ``batch_size x seq_len x vocab_size``.
        """
        key_padding_mask = x == self.pad_id

        decoder_output = self.decoder(self._embed(x), key_padding_mask=key_padding_mask)
        logits: torch.Tensor = self.output_projection(decoder_output)

        return logits

    @torch.no_grad()
    def generate(self, x: torch.Tensor, max_new_tokens: int = 16) -> torch.Tensor:
        """Generates a greedy continuation for each sequence in the batch.

        Args:
            x: Prompt token ids of shape ``batch_size x seq_len``.
            max_new_tokens: Maximum number of new tokens to generate.

        Returns:
            Token ids of shape ``batch_size x (seq_len + generated_len)``,
            including the prompt. Generation stops early once every sequence
            has produced ``<EOS>``.
        """
        eos_id = self.stoi["<EOS>"]
        generated = x
        finished = torch.zeros(x.shape[0], dtype=torch.bool, device=x.device)

        for _ in range(max_new_tokens):
            logits = self(generated)
            next_token = logits[:, -1, :].argmax(dim=-1)
            next_token = next_token.masked_fill(finished, eos_id)
            generated = torch.cat([generated, next_token.unsqueeze(1)], dim=1)
            finished = finished | (next_token == eos_id)

            if finished.all():
                break

        return generated

    def calculate(self, expression: str, max_new_tokens: int | None = None) -> str:
        """Computes the answer to an expression prompt ending with ``=``.

        Args:
            expression: Arithmetic expression string, for example ``"23+45="``.
            max_new_tokens: Maximum tokens including steps and EOS. Defaults to
                the remaining context for trace models and 16 otherwise.

        Returns:
            The last generated line, excluding intermediate steps.
        """
        bos_id = self.stoi["<BOS>"]
        eos_id = self.stoi["<EOS>"]
        prompt_ids = [bos_id, *(self.stoi[ch] for ch in expression)]
        prompt = torch.tensor(
            [prompt_ids],
            dtype=torch.long,
            device=self.embedding.weight.device,
        )

        available = self.positional_encoding.pe_matrix.size(1) - len(prompt_ids) + 1
        if available < 1:
            raise ValueError("Expression exceeds the model context length")
        if max_new_tokens is None:
            max_new_tokens = available if "\n" in self.stoi else 16
        generated = self.generate(prompt, max_new_tokens=min(max_new_tokens, available))
        answer_ids = generated[0, len(prompt_ids) :].tolist()

        itos = {idx: token for token, idx in self.stoi.items()}
        answer: list[str] = []
        for token_id in answer_ids:
            if token_id == eos_id:
                break
            answer.append(itos[token_id])

        return "".join(answer).rsplit("\n", 1)[-1]
