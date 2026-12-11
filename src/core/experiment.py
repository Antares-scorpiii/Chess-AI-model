"""The experiment protocol: game-level splits, legal-move metrics, run records, and how the best run is chosen.

Every training run writes experiments/runs/<model>/<run_name>/ with
config.yaml (hyperparameters), history.csv (per-epoch) and metrics.json (final).
"""
import csv
import glob
import json
import os

import chess
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from sklearn.metrics import precision_recall_fscore_support

EXPERIMENTS_DIR = "experiments/runs"
FAMILIES = ("behavioral", "maia", "maia3")
DATA_KEYS = ("username", "pgn_path")  # a run record belongs to the games it was made from
SELECT_BY = "val_legal_top1_acc"
TIE = 0.005  # runs within 0.5 pt of the best validation top-1 are tied; lowest validation loss wins
TOP_K = (3, 5)  # top-k accuracies recorded besides top-1; each k gives top{k}_acc and legal_top{k}_acc


def pick_best(rows):
    """Best run by validation only: top-1, ties (within TIE) broken by validation loss over legal moves."""
    if not rows:
        return None
    top = max(r.get(SELECT_BY, 0) for r in rows)
    tied = [r for r in rows if r.get(SELECT_BY, 0) >= top - TIE]
    return min(tied, key=lambda r: r.get("val_legal_loss", float("inf")))


def load_runs(config, model="*"):
    """[(metrics, run config)] for every recorded run made from the games in `config`."""
    out = []
    for path in sorted(glob.glob(f"{EXPERIMENTS_DIR}/{model}/*/metrics.json")):
        with open(path) as f:
            m = json.load(f)
        with open(os.path.join(os.path.dirname(path), "config.yaml")) as f:
            cfg = yaml.safe_load(f)
        if all(cfg.get(k) == config.get(k) for k in DATA_KEYS):
            out.append((m, cfg))
    return out


def split_by_game(game_ids, seed=42, val_frac=0.1, test_frac=0.1):
    """Split position indices into train/val/test so that no game spans two splits."""
    game_ids = np.asarray(game_ids)
    games = np.unique(game_ids)
    rng = np.random.default_rng(seed)
    rng.shuffle(games)
    n_test = int(len(games) * test_frac)
    n_val = int(len(games) * val_frac)
    test_g, val_g = set(games[:n_test]), set(games[n_test:n_test + n_val])
    split = np.array(["test" if g in test_g else "val" if g in val_g else "train" for g in game_ids])
    return (np.where(split == "train")[0], np.where(split == "val")[0], np.where(split == "test")[0])


@torch.no_grad()
def collect_logits(model, loader, device, policy_fn=lambda out: out):
    """Run the model over a loader yielding (boards, moves, ...); return (logits, moves) as numpy."""
    model.eval()
    all_logits, all_moves = [], []
    for batch in loader:
        boards, moves = batch[0].to(device).float(), batch[1]
        all_logits.append(policy_fn(model(boards)).float().cpu())
        all_moves.append(moves.cpu())
    return torch.cat(all_logits).numpy(), torch.cat(all_moves).numpy()


def _metrics(logits, moves):
    logits_t = torch.from_numpy(logits)
    moves_t = torch.from_numpy(moves).long()
    pred = logits.argmax(1)
    labels = np.unique(moves)
    m = {
        "loss": float(F.cross_entropy(logits_t, moves_t)),
        "top1_acc": float((pred == moves).mean()),
    }
    for k in TOP_K:
        topk = logits_t.topk(min(k, logits_t.shape[1]), dim=1).indices
        m[f"top{k}_acc"] = float((topk == moves_t.unsqueeze(1)).any(1).float().mean())
    for avg in ("macro", "weighted"):
        p, r, f, _ = precision_recall_fscore_support(moves, pred, labels=labels, average=avg, zero_division=0)
        m[f"{avg}_precision"], m[f"{avg}_recall"], m[f"{avg}_f1"] = float(p), float(r), float(f)
    return m


def mask_illegal(logits, fens, legal_index_fn):
    """Copy of logits with every move that is illegal in the position set to -inf."""
    masked = np.full_like(logits, -np.inf)
    for row, fen in enumerate(fens):
        board = chess.Board(fen)
        legal = [i for i in (legal_index_fn(mv, board) for mv in board.legal_moves) if i is not None]
        masked[row, legal] = logits[row, legal]
    return masked


def legal_argmax(logits, fens, legal_index_fn):
    """The move each position's model would play: the highest-scoring legal move (vocabulary index)."""
    return mask_illegal(logits, fens, legal_index_fn).argmax(1)


def save_predictions(path, logits, moves, fens, legal_index_fn, game_ids=None, k=3):
    """One CSV row per position: the played move, its probability and rank among legal moves, and the model's top k.

    Probabilities are a softmax over legal moves only, as the site plays.
    """
    probs = torch.softmax(torch.from_numpy(mask_illegal(logits, fens, legal_index_fn)), 1).numpy()
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["game_id", "fen", "played", "p_played", "rank"] + [f"top{i + 1}" for i in range(k)])
        for row, fen in enumerate(fens):
            board = chess.Board(fen)
            san = {legal_index_fn(mv, board): board.san(mv) for mv in board.legal_moves}
            p = probs[row]
            top = [i for i in np.argsort(-p)[:k] if i in san]
            w.writerow(["" if game_ids is None else int(game_ids[row]), fen, san.get(int(moves[row]), "?"),
                        f"{p[moves[row]]:.4f}", int((p > p[moves[row]]).sum()) + 1]
                       + [f"{san[i]} {p[i]:.4f}" for i in top] + [""] * (k - len(top)))


def classification_metrics(logits, moves, fens=None, legal_index_fn=None, prefix=""):
    """Raw metrics over the whole move vocabulary, plus `legal_*` versions if fens are given.

    legal_*: illegal moves are masked out first, which is what the site does when it plays. The loss then
    is cross-entropy over legal moves only. Precision/recall/F1 are over move classes present in the labels.
    Raw metrics penalise a model for scoring illegal moves (maia3 does not know the rules), so the legal
    ones are the fair comparison across model families.
    """
    m = {"n_positions": int(len(moves)), **_metrics(logits, moves)}
    if fens is not None:
        # Fewer than 5 legal moves: -inf entries tie at the end of topk, which can never match the label
        m.update({f"legal_{k}": v for k, v in _metrics(mask_illegal(logits, fens, legal_index_fn), moves).items()})
    return {prefix + k: v for k, v in m.items()}


class RunRecorder:
    """Writes config.yaml up front, appends history.csv each epoch, metrics.json at the end."""

    def __init__(self, model_name, run_name, config):
        self.dir = os.path.join(EXPERIMENTS_DIR, model_name, run_name)
        os.makedirs(self.dir, exist_ok=True)
        with open(os.path.join(self.dir, "config.yaml"), "w") as f:
            yaml.safe_dump(config, f, sort_keys=False)
        self.history_path = os.path.join(self.dir, "history.csv")
        # A rerun starts clean: a crash must not leave this config next to an older run's metrics
        for stale in (self.history_path, os.path.join(self.dir, "metrics.json")):
            if os.path.exists(stale):
                os.remove(stale)

    def log_epoch(self, row):
        new = not os.path.exists(self.history_path)
        with open(self.history_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)

    def finish(self, metrics):
        with open(os.path.join(self.dir, "metrics.json"), "w") as f:
            json.dump(metrics, f, indent=2)
