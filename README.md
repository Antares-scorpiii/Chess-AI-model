# Chess AI

A chess AI that plays like me: not like Stockfish, not like a generic bot. It makes the moves I would make, mistakes included.

It does this in two ways, both trained on my Lichess game history:

- **Behavioral cloning**: a small residual network trained from scratch to predict my move in each position I faced.
- **Maia finetuning**: [Maia](https://maiachess.com/), a human-like model built on the Lc0 architecture, finetuned on my games from the checkpoint closest to my rating.

Both models are exported to ONNX, INT8-quantized and run entirely in the browser with ONNX Runtime Web. There is no backend and no GPU, and you can switch models mid-game.

## Features

- End-to-end pipeline: download games → build dataset → train → evaluate → export → quantize → serve
- Two architectures: `ChessNet` (ResNet, 19-plane input, 4096 from-to outputs) and `MaiaNet` (SE-ResNet, Lc0 112-plane input, 1858-move policy)
- A PyTorch loader for Maia's Lc0 `.pb.gz` weights
- Browser-safe INT8 quantization: only MatMul/Gemm are quantized, because ONNX Runtime Web has no `ConvInteger` kernel
- A Lichess-style frontend (Chessground + chess.js) with clocks, sounds, a dark/light theme and PGN export
- MLflow experiment tracking for both training runs

## Quickstart

Requirements: Python 3.13, [uv](https://docs.astral.sh/uv/) and git. A `stockfish` binary is optional and only needed for `behav-evaluate`.

```bash
git clone https://github.com/Antares-scorpiii/Chess-AI-model.git
cd Chess-AI-model
uv sync
cp config.example.yaml config.yaml
```

### Demo data or your own games

The repo ships `demo/games.pgn`, a snapshot of my 3,424 Lichess games and the data behind the models on the live site. The default config trains on it, so the pipelines below reproduce those models with no network access beyond cloning `maia-chess`.

To train on your own games, set `username`, `pgn_path: "data/games.pgn"` and `ELO` (closest Maia checkpoint, 1100–1900) in `config.yaml`, then run:

```bash
make download          # your rapid/blitz games from the Lichess API → data/games.pgn
```

### Behavioral model

```bash
make behav-dataset     # encode positions as 19-plane tensors → HDF5 (with left-right flip augmentation)
make behav-train       # train ChessNet (cosine LR, early stopping), logged to MLflow
make behav-evaluate    # Stockfish centipawn loss: model's moves vs yours (needs a stockfish binary)
make behav-export      # export to ONNX (opset 17)
make behav-quantize    # INT8-quantize MatMul/Gemm only

make behav-all         # all of the above
```

### Maia finetuning

```bash
make maia-download     # clone CSSLab/maia-chess into external/ (weights + Lc0 policy tables)
make maia-dataset      # encode your positions as 112-plane Lc0 tensors → .npz
make maia-finetune     # finetune from the base checkpoint for your ELO, logged to MLflow
make maia-evaluate     # move-match rate on your moves: base Maia vs finetuned
make maia-export       # export to ONNX (opset 17, legacy exporter)
make maia-quantize     # INT8-quantize MatMul/Gemm only

make maia-all          # all of the above
```

### Play

```bash
make serve             # http://localhost:8080
```

`static/` is a self-contained static site, ready to deploy to Vercel or any static host.

## Model sizes

| Model | ONNX (FP32) | Quantized (served) |
|---|---|---|
| Behavioral (`ChessNet`, 64ch × 4 blocks) | 17.2 MB | 5.2 MB |
| Maia (`MaiaNet`, 64ch × 6 SE blocks) | 39.6 MB | 11.7 MB |

Most of the Maia file is the fixed 5120 × 1858 Lc0 policy map, not learned weights.

## Project structure

```
demo/              demo training data (my Lichess games)
src/
  core/data/       Lichess download, PGN parsing, board/move encodings
  core/model/      ChessNet, MaiaNet, Lc0 weight loader, HDF5 dataset
  behavioral/      behavioral cloning training loop
  maia/            Maia data prep and finetuning
  evaluation/      Stockfish centipawn eval, Maia move-match comparison
  deployment/      ONNX export and quantization
static/            browser frontend and served ONNX models
docs/              MkDocs documentation
```

## Why two models

The behavioral model is simple and quick to train. It maps a position straight to a move using cross-entropy on your games, so it learns your patterns but has nothing to fall back on in positions you have rarely seen.

Maia was built to predict human moves at a given rating, so finetuning starts from a model that already plays like a human. Finetuning then shifts it toward your own tendencies.

## Known limitations

- The Maia input encoding fills only the current position. Lc0 also expects the 7 previous positions, and plane 12 (repetition) is set to 1 instead of 0. On a sample of my games, base Maia matched 25% of my moves with this encoding and 54% with the full Lc0 encoding. The finetuned models learn to work around the difference, but fixing it in both `features.py` and `ai.js` and then retraining should give a stronger model.
- The behavioral model always promotes to a queen.

## Documentation

```bash
make docs              # http://localhost:8000
```

Covers the board encodings, both architectures, export and quantization decisions, browser inference and the frontend.

## Acknowledgements

- [Maia Chess](https://github.com/CSSLab/maia-chess) (McIlroy-Young et al., KDD 2020) for the pretrained weights and Lc0 policy tables
- [Chessground](https://github.com/lichess-org/chessground) and [chess.js](https://github.com/jhlywa/chess.js) for the board and game logic
- [ONNX Runtime Web](https://onnxruntime.ai/docs/tutorials/web/) for in-browser inference

## License

[GPL-3.0](LICENSE), matching Maia Chess and Chessground, which this project builds on.
