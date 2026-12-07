# Getting Started

## Prerequisites

- Python 3.13 (the project pins `>=3.13, <=3.14`)
- [uv](https://docs.astral.sh/uv/) for dependency management
- git (to clone the `maia-chess` dependency)
- A Lichess account with some rapid or blitz games
- Optional: a `stockfish` binary, for `make behav-evaluate`

## Clone and install

```bash
git clone https://github.com/Antares-scorpiii/Chess-AI-model.git
cd Chess-AI-model
uv sync
```

`uv sync` reads `pyproject.toml` and installs everything into `.venv`. This includes PyTorch, ONNX Runtime, MLflow, MkDocs, and TensorFlow plus the plotting libraries that the `maia-chess` backend imports.

## Config

The project is driven by a single `config.yaml`, created from the committed template (any `make` target also creates it if it is missing):

```bash
cp config.example.yaml config.yaml
```

Out of the box the config trains on **demo data**: `demo/games.pgn`, a snapshot of my 3,424 Lichess games, from which the models on the live site were trained (`username: "JarJarAmidala"`, `ELO: 1300`). Running the pipelines unchanged reproduces those models.

### Training on your own games

Edit three lines in `config.yaml`:

```yaml
username: "your_lichess_username"
pgn_path: "data/games.pgn"
ELO: 1100        # 1100–1900 in steps of 100: the Maia checkpoint closest to your rating
```

Then fetch your games before running the pipelines:

```bash
make download    # your rapid/blitz games (up to 20,000) from the Lichess API → data/games.pgn
```

`make download` refuses to run while `pgn_path` still points at the demo games, so the demo file can't be overwritten by accident.

### Other settings

| Key | Default | Used by |
|---|---|---|
| `seed` | 42 | train/val split for both models |
| `channels`, `num_res_blocks`, `dropout`, `use_value_head` | 64, 4, 0.15, false | ChessNet architecture |
| `batch_size`, `lr`, `lr_scheduler`, `weight_decay`, `epochs` | 128, 1e-4, cosine, 5e-4, 30 | behavioral training |
| `finetune_epochs`, `finetune_lr`, `finetune_batch_size` | 20, 1e-5, 128 | Maia finetuning |
| `dataset_path`, `checkpoint_path`, `onnx_output_path`, `quantized_output_path` | `data/…`, `checkpoints/…`, `static/behavioral_model/…` | behavioral file paths |

The `ELO` field selects the base checkpoint at `external/maia-chess/move_prediction/model_files/<ELO>/`.

## Running the full pipelines

### Behavioral model

```bash
make behav-all
```

This runs: dataset → train → evaluate → export → quantize, on the PGN at `pgn_path`.

Or step by step:

```bash
make behav-dataset     # parses PGN, encodes your positions as 19-plane tensors (+ left-right flips), saves to HDF5
make behav-train       # trains ChessNet, logs metrics to MLflow
make behav-evaluate    # Stockfish (depth 15) centipawn loss of the model's moves vs yours, on 200 positions
make behav-export      # exports to ONNX (opset 17)
make behav-quantize    # quantizes to INT8 (MatMul/Gemm only)
```

### Maia model

```bash
make maia-all
```

Or step by step:

```bash
make maia-download     # clones CSSLab/maia-chess into external/ (checkpoints + Lc0 policy tables)
make maia-dataset      # converts your moves in the PGN into Lc0-format numpy arrays
make maia-finetune     # runs finetuning, logs to MLflow
make maia-evaluate     # move-match rate on your moves (first 100 games): base vs finetuned Maia
make maia-export       # exports to ONNX using the legacy TorchScript exporter (opset 17)
make maia-quantize     # quantizes to INT8 (MatMul/Gemm only)
```

### Serve

```bash
make serve
```

Opens at `http://localhost:8080`. The page loads whichever model `static/model_config.json` points to (Maia by default), then you can toggle in the UI. `uv run python scripts/set_model.py behavior|maia` changes the default.

## Viewing training metrics

Both training scripts log to MLflow. To view the runs:

```bash
uv run mlflow ui
```

Opens at `http://localhost:5000`. Go to the relevant experiment (`chess-behavioral-cloning` or `maia-fine-tuning`), click a run, and use the Charts tab to see loss/accuracy curves. You can download charts as PNG from there.

## External dependency: maia-chess

The Maia finetuning pipeline depends on the [maia-chess](https://github.com/CSSLab/maia-chess) repository for the policy index and Lc0 policy map. It needs to live at `external/maia-chess/`. `make maia-download` clones it there; the repository also contains the pretrained checkpoints, so nothing else needs downloading.

## Documentation

```bash
make docs    # serves these docs at http://localhost:8000
```
