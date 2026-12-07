CONFIG   = config.yaml
USERNAME = $(shell grep "^username:" $(CONFIG) | cut -d '"' -f 2)
ELO      = $(shell grep "^ELO:" $(CONFIG) | awk '{print $$2}')
PGN      = $(shell grep "^pgn_path:" $(CONFIG) | cut -d '"' -f 2)
MAIA_WEIGHTS = external/maia-chess/move_prediction/model_files/$(ELO)/final_$(ELO)-40.pb.gz
MAIA_MODEL   = models/maia_$(ELO)_finetuned.pt
PB = PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python

.PHONY: install download behav-dataset behav-train behav-evaluate behav-export behav-quantize \
        behav-all maia-download maia-dataset maia-finetune maia-evaluate maia-export \
        maia-quantize maia-all serve docs

install:
	uv sync

$(CONFIG):
	cp config.example.yaml $(CONFIG)

# ── Data ───────────────────────────────────────────────────────────────────────
# Only needed to train on your own games: set username and pgn_path in config.yaml first.
download: $(CONFIG)
	@case "$(PGN)" in demo/*) echo "pgn_path points at the demo games; set it to data/games.pgn in $(CONFIG)"; exit 1;; esac
	uv run python -m src.core.data.download --username $(USERNAME) --output $(PGN)

# ── Behavioral pipeline ────────────────────────────────────────────────────────
behav-dataset: $(CONFIG)
	mkdir -p data
	uv run python -m src.core.data.build_dataset --pgn $(PGN) --username $(USERNAME) --output data/dataset.h5

behav-train: $(CONFIG)
	uv run python -m src.behavioral.train --config $(CONFIG)

behav-evaluate: $(CONFIG)
	uv run python -m src.evaluation.evaluate --config $(CONFIG) --samples 200

behav-export: $(CONFIG)
	uv run python -m src.deployment.export --config $(CONFIG)

behav-quantize: $(CONFIG)
	uv run python -m src.deployment.quantize --config $(CONFIG) --input static/behavioral_model/model.onnx --output static/behavioral_model/model_quantized.onnx --op-types MatMul,Gemm

behav-all: behav-dataset behav-train behav-evaluate behav-export behav-quantize

# ── Maia pipeline ──────────────────────────────────────────────────────────────
maia-download:
	test -d external/maia-chess || git clone --depth 1 https://github.com/CSSLab/maia-chess.git external/maia-chess

maia-dataset: $(CONFIG) maia-download
	$(PB) uv run python -m src.maia.prepare_data_custom --input $(PGN) --output data/maia_chunks --config $(CONFIG)

maia-finetune: $(CONFIG) maia-download
	$(PB) uv run python -m src.maia.finetune_pytorch --weights $(MAIA_WEIGHTS) --data data/maia_chunks/training_data.npz --output $(MAIA_MODEL) --config $(CONFIG)

maia-evaluate: $(CONFIG) maia-download
	$(PB) uv run python -m src.evaluation.compare_maia --original $(MAIA_WEIGHTS) --finetuned $(MAIA_MODEL) --pgn $(PGN) --username $(USERNAME) --samples 100

maia-export: maia-download
	$(PB) uv run python -m src.deployment.maia_to_onnx --weights $(MAIA_MODEL) --output static/maia_model/maia_model.onnx

maia-quantize: $(CONFIG)
	uv run python -m src.deployment.quantize --config $(CONFIG) --input static/maia_model/maia_model.onnx --output static/maia_model/maia_model_quantized.onnx --op-types MatMul,Gemm

maia-all: maia-download maia-dataset maia-finetune maia-evaluate maia-export maia-quantize

# ── Serve ──────────────────────────────────────────────────────────────────────
serve:
	uv run python -m http.server 8080 --directory static

docs:
	uv run python -m mkdocs serve
