# Chess AI: a bot that plays like me

Chess engines look for the best move. This bot looks for **my** move, the one I'd actually play, mistakes included.
Three models learned from 3,420 of my Lichess games, and each runs in the browser with no server.

**[Play it](https://chess-ai-bot-beta.vercel.app/)** · **[Write-up](https://antares-scorpiii.github.io/Chess-AI-model/)** · **[Setup](SETUP.md)**

## What's going on

Predicting one person's moves is a small-data problem: ~118k positions, from one player who doesn't always play the
same move in the same spot. So the project compares three ways to get there:

- **behavioral**: a ResNet trained from scratch on my games only. How far does one person's history go on its own?
- **maia**: [Maia](https://arxiv.org/abs/2006.01855), a model of human play trained on millions of Lichess games at
  one rating band, then finetuned on my games.
- **maia3**: [maia3](https://arxiv.org/abs/2605.19091), CSSLab's 23M-parameter transformer that also takes both
  players' ratings, then finetuned on my games.

## Results

![Each model before and after training on my games](docs/assets/graph-headline.svg)

| Model | Top-1 before → after my games | Top-5 before → after | Served size | Per move in the browser |
|---|---|---|---|---|
| behavioral | n/a → 37.0% | n/a → 69.7% | 5.4 MB | 3.5 ms |
| maia (1200 band) | 52.0% → 55.5% | 86.9% → 90.2% | 12.2 MB | 8.8 ms |
| maia3 23M | 55.6% → 58.5% | 90.4% → 91.8% | 24.8 MB | 82 ms |

**Top-1**: how often the model's first choice among legal moves is the move I played; **top-5**: how often my move
is among its five best. Both on 342 held-out games (12,222 positions) that no model trained on. Strong human-move models land in the 50s, because people aren't
consistent.

**How the numbers were made honest:**
- Games are split 80/10/10 into train, validation and test, so no game spans two splits. The model deployed before
  this work had been tested on a random position-level split: it scored 50.7% on these test games, largely because
  it had trained on most of them. A retrain of the same network scores 37.0%.
- Every choice (hyperparameters, early stopping, which run ships) uses validation only. Untouched pretrained models
  compete with the finetunes, so finetuning ships only if it wins.
- Confidence intervals come from resampling whole test games.
- Every run is recorded in [`experiments/runs/`](experiments/runs/), and one command regenerates each number,
  graph and table.

**What I learned:** pretraining beats my data. maia3 predicts me better before seeing a single game of mine than a
network trained on 2,700 of them. Finetuning adds about three points on top (both gains hold up under resampling), and longer finetuning just memorises. Two
silent input bugs had made maia play plausible chess at half its real accuracy; only measuring against my real moves
exposed them. The details, the overfitting checks and the limits of each model are in the
[write-up](https://antares-scorpiii.github.io/Chess-AI-model/).

## The data and the compute

| | |
|---|---|
| Games | 3,420 rapid and blitz games on Lichess, median rating 1289 (`demo/games.pgn`) |
| Positions where I was to move | 118,278: 94,825 train / 11,231 validation / 12,222 test |
| Hardware | One laptop: GTX 1660 Ti (6 GB), Ryzen 5 4600H |
| behavioral sweep | 9 runs, about 73 minutes; 5–15 minutes per run |
| maia | 9 baselines plus 7 finetunes, about 7 minutes of training in all; under 75 s per finetune |
| maia3 | about 25 minutes per epoch, about 70 minutes per 3-epoch finetune |
| Datasets on disk | behavioral 50 MB, maia 1.7 GB, maia3 730 MB |
| Deployed site | 43 MB in total; a visitor downloads only the model they pick |

## Run it

```bash
uv sync && make serve           # play locally: http://localhost:8080
make data sweep site            # retrain and ship all three models (GPU)
```

To train on your own games (from Lichess or any PGN file), or only one of the models, see **[SETUP.md](SETUP.md)**.

## What lives where

```
README.md               this file
SETUP.md                how to run, retrain, or train on your own games
Makefile                every pipeline command
config.example.yaml     which games (username, pgn_path), split seed, behavioral baseline settings
demo/games.pgn          the demo data: my Lichess games

src/                    the library: everything importable; never imports from scripts/
  core/data/            Lichess download, PGN parsing, board and move encodings, behavioral dataset
  core/model/           ResNet (behavioral), Lc0 SE-ResNet (maia), Lc0 weight loader, dataset reader
  core/experiment.py    the protocol: game-level split, legal-move metrics, run records, best-run rule
  behavioral/train.py   training from scratch
  maia/                 maia data prep (Lc0 planes) and finetuning
  maia3/                maia3 data prep (tokens + ratings), finetuning, CSSLab model loader
  deployment/           ONNX export for maia and maia3, int8 quantization

scripts/                entry points built on src/; nothing imports them
  sweep.py              runs experiments/sweep.yaml, writes docs/results.md + experiments/summary.csv
  ship.py               make site: best run per model → weights/ → static/
  bootstrap.py          game-level bootstrap confidence intervals
  make_graphs.py        hand-drawn graphs for the write-up
  make_doc_figures.py   board diagrams and the example prediction
  verify_maia3.py       maia3 inputs vs CSSLab's engine
  check_js_parity.py    browser encoders vs Python encoders
  score_deployed.py     scores the models live before this work (needs the old weights; author only)

experiments/
  sweep.yaml            every run, with the reason for each round
  runs/                 one folder per run: config, per-epoch history, metrics
  summary.csv           every run in one table

weights/                the shipped weights and the run each came from (manifest.json)
static/                 the site: index.html, js/ (game, board, inference, maia3 Web Worker), css/, int8 models
docs/                   the write-up (MkDocs); results.md and assets/ are generated

Not tracked (made by make):
data/                   datasets
models/                 weights for every run, FP32 ONNX exports
external/               maia-chess, maia3 code + weights, fonts
```

`src/` follows the [src layout](https://packaging.python.org/en/latest/discussions/src-layout-vs-flat-layout/):
everything importable lives there, and `scripts/` depends on it, never the other way round.

## Acknowledgements

[Maia](https://github.com/CSSLab/maia-chess) (McIlroy-Young et al., KDD 2020) and
[maia3](https://github.com/CSSLab/maia3) (Monroe et al., ICLR 2026) from CSSLab, University of Toronto, for the
pretrained models; [Chessground](https://github.com/lichess-org/chessground) and
[chess.js](https://github.com/jhlywa/chess.js) for the board and rules;
[ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/) for in-browser inference.

## License

[GPL-3.0](LICENSE). maia3's code is AGPL-3.0; the site links to this repository as its source.
