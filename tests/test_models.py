import torch

from dl_roadmap.chapters.char_rnn import CharRNN
from dl_roadmap.chapters.fashion_cnn import CnnFashionMNIST
from dl_roadmap.chapters.imdb import ImdbLSTM
from dl_roadmap.chapters.mnist_mlp import MLP_MNIST


def test_mlp_mnist_forward_shape() -> None:
    model = MLP_MNIST()
    logits = model(torch.randn(2, 1, 28, 28))
    assert tuple(logits.shape) == (2, 10)


def test_cnn_fashion_mnist_forward_shape() -> None:
    model = CnnFashionMNIST()
    logits = model(torch.randn(2, 1, 28, 28))
    assert tuple(logits.shape) == (2, 10)


def test_char_rnn_forward_shape() -> None:
    model = CharRNN(vocab_size=12)
    logits = model(torch.randint(0, 12, (2, 5)))
    assert tuple(logits.shape) == (2, 5, 12)


def test_imdb_lstm_forward_shape() -> None:
    model = ImdbLSTM(vocab_size=20, pad_id=0)
    tokens = torch.tensor([[1, 2, 3, 0], [4, 5, 0, 0]])
    logits = model(tokens)
    assert tuple(logits.shape) == (2, 2)
