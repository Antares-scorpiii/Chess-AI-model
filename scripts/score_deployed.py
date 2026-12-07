#!/usr/bin/env python3
"""Score the models that were live on the site before this sweep, on the same val/test games.

Author-only: the old weights live in archive-files/old-deployed/ (gitignored); without them this does nothing.
These were trained with the old random split, so most of the "test" games were in their training
data: treat the numbers as an optimistic reference, not a fair comparison. Recorded as
experiments/runs/behavioral/b00-deployed and experiments/runs/maia/maia-deployed.

  uv run python -m scripts.score_deployed
"""
import os

import numpy as np
import torch
import yaml

from src.core.data.features import board_to_maia_tensor_legacy, move_to_index, move_to_maia_index
from src.core.experiment import RunRecorder, classification_metrics, collect_logits, split_by_game

OLD = "archive-files/old-deployed"
NOTE = "Deployed before the game-level split; trained on most of these test games, so optimistic."


def record(family, run_name, config, metrics):
    data = {k: CFG[k] for k in ("username", "pgn_path")}
    rec = RunRecorder(family, run_name, {**data, **config, "note": NOTE})
    rec.finish({"run_name": run_name, "model": family, "note": NOTE, "best_epoch": None,
                "epochs_run": None, "train_seconds": None, **metrics})
    print(f"{family}/{run_name}: test legal top-1 {metrics['test_legal_top1_acc']:.4f}")


def behavioral(config, device):
    from src.core.model.chess_net import ChessNet
    from src.core.model.dataset import ChessDataset
    ds = ChessDataset(config["dataset_path"])
    _, val_idx, test_idx = split_by_game(ds.game_ids, config.get("seed", 42))
    model = ChessNet(channels=64, num_res_blocks=4).to(device)
    model.load_state_dict(torch.load(f"{OLD}/behavioral_best_model.pt", map_location=device))
    metrics = {"params": sum(p.numel() for p in model.parameters())}
    for name, idx in (("val", val_idx), ("test", test_idx)):
        idx = idx[~ds.flipped[idx]]
        batches = [(ds.boards[idx[i:i + 1024]], ds.moves[idx[i:i + 1024]]) for i in range(0, len(idx), 1024)]
        logits, moves = collect_logits(model, batches, device)
        metrics.update(classification_metrics(logits, moves, ds.fens[idx], lambda mv, b: move_to_index(mv), f"{name}_"))
    record("behavioral", "b00-deployed", {"checkpoint": f"{OLD}/behavioral_best_model.pt", "channels": 64, "num_res_blocks": 4}, metrics)


def maia(config, device):
    import chess
    from src.core.model.maia_arch import MaiaNet
    data = np.load("data/maia_chunks/training_data.npz")
    _, val_idx, test_idx = split_by_game(data["game_ids"], config.get("seed", 42))
    path = f"{OLD}/maia_1300_finetuned.pt"
    model = MaiaNet().to(device)
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    metrics = {"params": sum(p.numel() for p in model.parameters()), "base_weights": "final_1300-40.pb.gz"}
    for name, idx in (("val", val_idx), ("test", test_idx)):
        fens = data["fens"][idx]
        # The deployed model was trained on the legacy (current-position-only) encoding, so score it that way
        boards = torch.from_numpy(np.stack([board_to_maia_tensor_legacy(chess.Board(f)) for f in fens]))
        moves = torch.from_numpy(data["moves"][idx]).long()
        batches = [(boards[i:i + 1024], moves[i:i + 1024]) for i in range(0, len(idx), 1024)]
        logits, mv = collect_logits(model, batches, device, lambda out: out[0])
        metrics.update(classification_metrics(logits, mv, fens, move_to_maia_index, f"{name}_"))
    record("maia", "maia-deployed", {"checkpoint": path, "ELO": 1300, "encoding": "legacy"}, metrics)


if __name__ == "__main__":
    with open("config.yaml") as f:
        CFG = yaml.safe_load(f)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if os.path.exists(f"{OLD}/behavioral_best_model.pt"):
        behavioral(CFG, dev)
    if os.path.exists(f"{OLD}/maia_1300_finetuned.pt"):
        maia(CFG, dev)
