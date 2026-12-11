# Setup

How to run the site, retrain the three models, or train them on your own games. What the models are, how
they did, and what lives where in the repo: [README](README.md).

## Requirements

- Python 3.13 and [uv](https://docs.astral.sh/uv/). Everything installs into `.venv`, nothing system-wide.
- git and curl, to fetch the pretrained models.
- An NVIDIA GPU with 6 GB or more to train. Playing and `make site` run on CPU.
- Optional: node, for `scripts/check_js_parity.py`.

## Play

The trained models are committed, so this works straight after cloning:

```bash
git clone https://github.com/Antares-scorpiii/Chess-AI-model.git && cd Chess-AI-model
uv sync
make serve      # http://localhost:8080
```

## The pipeline

One PGN in, three models out. Every run is recorded, the best run of each model is picked on validation, and only
that one goes to the site.

```mermaid
flowchart TB
    PGN["PGN: demo/games.pgn or your own"]

    subgraph B["behavioral"]
        B1["make data<br/>19 planes + the player's clock,<br/>plus mirrored copies"] --> B2["make sweep<br/>train a ResNet from scratch,<br/>one run per sweep entry"]
    end

    subgraph M["maia"]
        M0["9 pretrained rating bands<br/>(CSSLab/maia-chess)"] --> M2
        M1["make data<br/>Lc0 112 planes,<br/>last 8 positions"] --> M2["make sweep<br/>score every band untouched,<br/>finetune the best one"]
    end

    subgraph T["maia3"]
        T0["23M transformer<br/>(CSSLab/maia3)"] --> T2
        T1["make data<br/>64 square tokens, last 8<br/>positions, both ratings"] --> T2["make sweep<br/>score it untouched,<br/>then finetune it"]
    end

    PGN --> B1 & M1 & T1
    B2 & M2 & T2 --> REC["experiments/runs/<br/>config, per-epoch history, val + test metrics for every run"]
    REC --> SITE["make site<br/>best run per model on validation → weights/ → ONNX → int8"]
    SITE --> WEB["static/ + models.json → browser (make serve, any static host)"]
```

| Command | What it does | Writes |
|---|---|---|
| `make data` | Encodes every position where the player was to move, once per model | `data/` |
| `make sweep` | Trains and scores every run in `experiments/sweep.yaml` (GPU) | `experiments/runs/`, `models/runs/`, `docs/results.md` |
| `make site` | Best run per model → weights → ONNX → int8, plus the start-screen data | `weights/`, `static/` |
| `make graphs` | Bootstrap intervals and every figure in the write-up | `experiments/bootstrap.json`, `docs/assets/` |
| `make serve` | Serves the site locally | |
| `make docs` | Serves the write-up locally | |

`make sweep` skips runs already recorded for the same games, so on the demo data it only trains runs you add.
Pretrained models are fetched the first time they're needed. Training is the slow step; the maia3 finetunes are the
slowest.

**How the best run is picked** (`src/core/experiment.py: pick_best`): highest validation top-1 over legal moves;
runs within 0.5 points count as tied and the lower validation loss wins. Untouched pretrained models compete too,
so a finetune ships only if it beats them. Test numbers are reported, never used to choose.

## Train on your own games

Copy the config and set two lines:

```bash
cp config.example.yaml config.yaml
```

```yaml
username: "your name as it appears in your PGN"
pgn_path: "data/games.pgn"
```

Then get your games into `pgn_path`, either way:

```bash
make download                 # Lichess: your rapid and blitz games (up to 20,000) from the Lichess API
```

or put any PGN file there yourself: an export from chess.com, a database, over-the-board games. `data/` is
gitignored, so it doesn't exist in a fresh clone:

```bash
mkdir -p data && cp ~/Downloads/my_games.pgn data/games.pgn
```

Several sources can be joined into one file (`cat a.pgn b.pgn > data/games.pgn`); if your name is spelt differently
between them (more or fewer words), make it the same in the headers. `pgn_path` can also point anywhere else. Then:

```bash
make data sweep site serve
```

`make data` starts with `make check-pgn`, which stops with a clear message if the file is missing or none of its
games has `username` as White or Black. Case, punctuation and word order are ignored (`Gukesh,D` matches
`Gukesh D`), but every word must match, and `_` and `-` count, as in Lichess usernames. What is read from the PGN:

| PGN field | Used for | If it's missing |
|---|---|---|
| `[White]`, `[Black]` | Which side is you; only your moves are learned | The game is skipped |
| moves | Every position where you were to move | |
| `[WhiteElo]`, `[BlackElo]` | maia3's rating inputs | Rating 1500 is used |
| `{[%clk ...]}` comments, `[TimeControl]` | behavioral's clock input (share of your time left) | Clock counts as full |

- `make download` refuses to run while `pgn_path` points at the demo file, so it can't be overwritten.
- Every run record stores the `username` and `pgn_path` it came from, and only records for the current games
  count. So the whole sweep runs on yours, the demo records with the same names are overwritten, and the results
  page, graphs and site all describe your games.
- maia finetuning starts from whichever rating band predicts you best on validation (`ELO: best`).
- The three datasets need a few GB of disk; maia's is the largest.

## One model only

Each step can be limited to one model. For maia3:

```bash
make maia3-dataset          # only maia3's data
make sweep ONLY=maia3       # only maia3's runs: the untouched baseline, then the finetunes
make site                   # ships every model that has runs for these games
make serve
```

Likewise `behav-dataset` with `ONLY=behavioral`, and `maia-dataset` with `ONLY=maia`. On your own games, `make site`
then lists only that model on the start screen. The demo's other models stay in `static/`, unused; delete their
folders (`static/behavioral_model/`, `static/maia_model/`) before deploying if you don't want to ship them. Scoring
the untouched maia3 runs on CPU; finetuning it needs the GPU.

## Change the experiments

Each line in `experiments/sweep.yaml` is one run: a name plus the settings it changes from `config.yaml`. Add a
line and run `make sweep`; only the new run trains. Each run writes `experiments/runs/<model>/<run>/`:

| File | Contents |
|---|---|
| `config.yaml` | Every setting the run used, including which games |
| `history.csv` | Train and validation metrics per epoch |
| `metrics.json` | Final validation and test metrics from the best epoch, including top-1, top-3 and top-5 |
| `test_predictions.csv` | maia3 only: for each test position, the move played, its probability and rank, and the model's top 3 |

`uv run python -m scripts.sweep --summary-only` rebuilds `docs/results.md` and `experiments/summary.csv`.

## Checks

```bash
uv run python -m scripts.verify_maia3           # maia3 inputs vs CSSLab's own inference code
uv run python -m scripts.check_js_parity        # the browser encodes positions exactly like training (node)
uv run python -m src.core.model.maia_weights    # Lc0 weight loader self-check
```

## Deploy

- **Site**: `static/` is the whole site, with no build step. Deploy that folder to any static host. It holds only
  the int8 models; full-precision exports stay in `models/onnx/`.
- **Write-up**: `uv run mkdocs gh-deploy` publishes `docs/` to GitHub Pages.

## Licenses

GPL-3.0 for this repository. maia3's code comes from [CSSLab/maia3](https://github.com/CSSLab/maia3) (AGPL-3.0)
and its weights from CSSLab's [Hugging Face release](https://huggingface.co/UofTCSSLab/Maia3-23M); a deployed site
must offer its source. maia's code and weights come from [CSSLab/maia-chess](https://github.com/CSSLab/maia-chess)
(GPL-3.0).

---

Papers, books and libraries behind the models: [References](https://antares-scorpiii.github.io/Chess-AI-model/references/).
