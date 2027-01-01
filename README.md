# PyTorch DL Lab 🧪

[![Python](https://img.shields.io/badge/Python-3.13+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.13+-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FLINT](https://img.shields.io/badge/training-flint--torch-0A9EDC)](https://github.com/NKTKLN/flint)
[![Jupyter](https://img.shields.io/badge/Jupyter-notebooks-F37626?logo=jupyter&logoColor=white)](https://jupyter.org/)
[![uv](https://img.shields.io/badge/uv-managed-DE5FE9?logo=uv&logoColor=white)](https://docs.astral.sh/uv/)
[![Ruff](https://img.shields.io/badge/linting-ruff-D7FF64?logo=ruff&logoColor=black)](https://docs.astral.sh/ruff/)
[![Tested with pytest](https://img.shields.io/badge/testing-pytest-0A9EDC?logo=pytest&logoColor=white)](https://docs.pytest.org/)
[![pre-commit](https://img.shields.io/badge/pre--commit-enabled-FAB040?logo=pre-commit&logoColor=black)](https://pre-commit.com/)
[![Conventional Commits](https://img.shields.io/badge/Conventional%20Commits-1.0.0-FE5196?logo=conventionalcommits&logoColor=white)](https://www.conventionalcommits.org/)
[![CI](https://github.com/NKTKLN/pytorch-dl-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/NKTKLN/pytorch-dl-lab/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](./LICENSE.md)

**English** · [Русский](./README.ru.md)

This is my deep learning playground built around PyTorch. I use it to move from
basic tensor operations to complete neural networks, implementing the important
parts myself instead of treating the framework as a black box.

The project is organized as ten Jupyter notebook chapters. It starts with a
linear regression training loop, continues through MLPs, CNNs and recurrent
networks, and ends with machine translation and Russian news summarization.

The long-term goal is to bring all of these pieces together and build a small
language model from scratch — from tokenization and Transformer blocks to the
training loop and text generation.

## 📚 What's inside

- tensor basics and data preparation;
- linear regression trained with a handwritten loop;
- MLPs for MNIST and Fashion-MNIST;
- a CNN and a direct comparison with a fully connected network;
- simple RNN, LSTM and GRU models;
- sequence-to-sequence models with teacher forcing and Bahdanau attention;
- a Transformer encoder-decoder for abstractive summarization;
- Optuna experiments for tuning the summarizer.

The later chapters reuse code from `src/dl_roadmap/`. The training loop,
schedules, checkpoints, metrics, losses, plots and general utilities come from
the [FLINT](https://github.com/NKTKLN/flint) library (`flint-torch`), which is
installed as a dependency. This repository keeps only the learning material:
models, layers, chapter data helpers and CLI entry points on top of FLINT.

## 🧱 Built from scratch

The main reusable pieces include:

- multi-head and Bahdanau attention;
- sinusoidal positional encoding;
- pre-norm Transformer encoder and decoder blocks;
- chapter models and datasets.

Attention is assembled from four `nn.Linear` projections, a mask and a softmax.
`nn.Transformer` and `nn.MultiheadAttention` are not used anywhere in `src`.
Training, beam search and distributed execution are delegated to FLINT. The
recurrent chapters use `nn.RNN`, `nn.LSTM` and `nn.GRU` on purpose: those
chapters are about the sequence-to-sequence structure, not the cell.

PyTorch handles tensors, automatic differentiation and low-level operations.
Reimplementing those teaches nothing that the layers above them do not.

## 📊 Results

The values below come from saved notebook outputs.

| Chapter | Model | Dataset | Result |
| --- | --- | --- | --- |
| 04 | MLP | MNIST | accuracy 0.9810 |
| 05 | MLP | Fashion-MNIST | accuracy 0.8795, 235,146 parameters |
| 05 | CNN | Fashion-MNIST | accuracy 0.9040, 14,274 parameters |
| 07 | LSTM | IMDb | accuracy 0.8891, F1 0.8909 |
| 09 | GRU + Bahdanau attention | OPUS-100 en–ru | validation loss 4.123 |
| 10 | Transformer | Gazeta | ROUGE-1 0.1249, BLEU 0.1082 |

The chapter 05 comparison is a good example of what this project is about: the
CNN performs better than the MLP on the same data while using roughly 16 times
fewer parameters.

The summarizer is still an experiment in progress. Its current checkpoint was
tuned with Optuna and trained with beam-search decoding, but there is still room
to improve the context window and generation strategy.

## 🚀 Getting started

You will need Python 3.13+, [uv](https://docs.astral.sh/uv/), and optionally
[Task](https://taskfile.dev/).

```sh
git clone https://github.com/NKTKLN/pytorch-dl-lab.git
cd pytorch-dl-lab
task init
uv run jupyter lab
```

If you do not use Task, replace `task init` with:

```sh
uv sync --all-groups
uv run pre-commit install --install-hooks
```

> [!NOTE]
> **Tesla V100 (Volta, `sm_70`)**. On Linux x86-64, `uv` installs PyTorch
> `2.14.1+cu126` and torchvision `0.29.1+cu126` from the CUDA 12.6 index.
> The PyTorch `2.15.0+cu132` build lacks V100 kernels. If you already have
> an environment, run `uv sync --locked` after pulling these changes.

Start with `notebooks/01_tensor_practice.ipynb` and follow the chapter numbers.
Datasets from torchvision and Hugging Face are downloaded automatically on the
first run.

## 🏋️ Running training from the terminal

Three chapters also have command-line entry points:

```sh
task train:linear  # Linear regression
task train:mlp     # MLP on MNIST
task train:cnn     # CNN on Fashion-MNIST
```

Their settings live in `configs/`. For example, the CNN can load an existing
model instead of training again:

```sh
uv run python -m dl_roadmap.chapters.fashion_cnn.train --skip-training
```

All three training entry points use FLINT's automatic multi-GPU system
(`flint.distributed` with `strategy="auto"`). A plain Python run uses one CPU or
one CUDA device and picks DDP, HSDP or FSDP2 automatically when launched with
`torchrun`:

```sh
uv run torchrun --standalone --nproc-per-node=2 -m dl_roadmap.chapters.mnist_mlp.train
```

Long-running jobs can optionally send a Telegram notification when training
finishes or fails. Copy `.env.example` to `.env` and provide
`TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` to enable it.

## 🧪 Tests

The repository keeps small CPU smoke tests for the models, data helpers and
FLINT integration in `tests/`:

```sh
task test
```

The trainer, distributed execution and optimizer internals are tested in the
[FLINT](https://github.com/NKTKLN/flint) repository itself.

GitHub Actions runs `task ci-frozen` (lint, type check, tests and the package
build against the dependencies locked in `uv.lock`) on every push and pull
request to `develop` and `main`.

`task test-cov` enforces the 90% coverage gate from `pyproject.toml`, measured
over the whole `dl_roadmap` package. The smoke tests do not reach that gate, so
CI runs `task test` instead.

## 🛠️ Useful commands

| Command | What it does |
| --- | --- |
| `task init` | Installs dependencies and Git hooks |
| `task sync` | Synchronizes dependencies |
| `task sync-frozen` | Installs the versions pinned in `uv.lock` |
| `task fmt` | Formats code and applies safe Ruff fixes |
| `task lint` | Runs Ruff, the formatting check and mypy |
| `task test` | Runs the test suite |
| `task test-cov` | Runs the tests with a coverage report |
| `task ci` | Runs lint, tests and the package build, as CI does |
| `task audit` | Checks dependencies for known vulnerabilities |
| `task precommit-run` | Runs all pre-commit hooks |

Run `task --list` to see every available command.

## 📁 Project structure

```text
.
├── notebooks/      # Ten learning chapters and a notebook template
├── experiments/    # Hyperparameter-search experiments
├── configs/        # YAML configuration for CLI training
├── src/dl_roadmap/ # Models, layers and chapter code on top of FLINT
├── tests/          # Smoke tests for models, data helpers and FLINT integration
├── data/            # Downloaded and example datasets
└── reports/figures/ # Generated plots
```

## 📜 License

This project is available under the [MIT License](./LICENSE.md).
