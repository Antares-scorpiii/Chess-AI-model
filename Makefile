CONFIG   = config.yaml
USERNAME = $(shell grep "^username:" $(CONFIG) | cut -d '"' -f 2)
PGN      = $(shell grep "^pgn_path:" $(CONFIG) | cut -d '"' -f 2)
PB = PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python

.PHONY: install download check-pgn data behav-dataset maia-dataset maia3-dataset maia-download maia3-download \
        sweep site fonts graphs serve docs

# The whole pipeline:  make data  →  make sweep  →  make site  →  make serve

install:
	uv sync

$(CONFIG):
	cp config.example.yaml $(CONFIG)

# ── Data ───────────────────────────────────────────────────────────────────────
# Lichess only, and only to train on your own games: set username and pgn_path in config.yaml first.
# Games from anywhere else: put the PGN at pgn_path yourself and skip this.
download: $(CONFIG)
	@case "$(PGN)" in demo/*) echo "pgn_path points at the demo games; set it to data/games.pgn in $(CONFIG)"; exit 1;; esac
	uv run python -m src.core.data.download --username "$(USERNAME)" --output "$(PGN)"

# Any PGN works (Lichess, chess.com, over-the-board...): it must exist and name you in its White/Black headers
check-pgn: $(CONFIG)
	@test -f "$(PGN)" || { echo "No PGN at $(PGN). Put your games there (any source), or run make download (Lichess)."; exit 1; }
	@n=$$(uv run python -m src.core.data.parse "$(PGN)" "$(USERNAME)"); \
	 test "$$n" -gt 0 || { echo "No games for '$(USERNAME)' in $(PGN): username in $(CONFIG) must match the White/Black name in its headers (case, punctuation and word order are ignored)."; exit 1; }; \
	 echo "$(PGN): $$n games with $(USERNAME)"

data: behav-dataset maia-dataset maia3-dataset

behav-dataset: $(CONFIG) check-pgn
	mkdir -p data
	uv run python -m src.core.data.build_dataset --pgn "$(PGN)" --username "$(USERNAME)" --output data/dataset.h5

maia-dataset: $(CONFIG) check-pgn maia-download
	$(PB) uv run python -m src.maia.prepare_data_custom --input "$(PGN)" --output data/maia_chunks --config $(CONFIG)

maia3-dataset: $(CONFIG) check-pgn maia3-download
	uv run python -m src.maia3.prepare_data --config $(CONFIG)

# ── Pretrained models (not vendored) ───────────────────────────────────────────
maia-download:
	test -d external/maia-chess || git clone --depth 1 https://github.com/CSSLab/maia-chess.git external/maia-chess

# CSSLab/maia3 is AGPL-3.0
maia3-download:
	test -d external/maia3 || git clone --depth 1 https://github.com/CSSLab/maia3.git external/maia3
	mkdir -p external/maia3-weights
	test -f external/maia3-weights/maia3-23m.pt || curl -fL -o external/maia3-weights/maia3-23m.pt https://huggingface.co/UofTCSSLab/Maia3-23M/resolve/main/maia3-23m.pt

# ── Train, pick, ship ──────────────────────────────────────────────────────────
# Every run in experiments/sweep.yaml; runs already recorded for these games are skipped. One family: make sweep ONLY=maia
sweep: $(CONFIG) maia-download maia3-download
	PYTHONUNBUFFERED=1 $(PB) uv run python -m scripts.sweep --config $(CONFIG) $(if $(ONLY),--only $(ONLY))

# Best run per model on validation → weights/ → ONNX → int8 → static/ + static/models.json
site: $(CONFIG) maia-download maia3-download
	$(PB) uv run python -m scripts.ship

# ── Docs ───────────────────────────────────────────────────────────────────────
# Comic Neue (SIL OFL 1.1) for the hand-drawn graphs
fonts:
	mkdir -p external/fonts
	for w in Regular Bold; do test -f external/fonts/ComicNeue-$$w.ttf || curl -fL -o external/fonts/ComicNeue-$$w.ttf https://github.com/google/fonts/raw/main/ofl/comicneue/ComicNeue-$$w.ttf; done

# Every figure and table in docs/ that is generated from the run records
graphs: fonts
	$(PB) uv run python -m scripts.bootstrap
	uv run python -m scripts.make_doc_figures
	uv run python -m scripts.make_graphs

serve:
	uv run python -m http.server 8080 --directory static

docs:
	uv run python -m mkdocs serve
