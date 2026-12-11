#!/usr/bin/env python3
"""Check that our maia3 inputs match CSSLab's own engine exactly.

For positions from test games, CSSLab's Maia3UCIEngine (fed `position startpos moves ...` with real history
and the players' ratings) and our pipeline (stored dataset tokens -> model) must give the same legal-move
probabilities. Also reports how often the raw argmax is an illegal move (why metrics mask illegal moves).

  uv run python -m scripts.verify_maia3 [--games 5]
"""
import argparse

import chess
import chess.pgn
import numpy as np
import torch
import yaml

from src.core.data.parse import same_player
from src.core.experiment import split_by_game
from src.maia3.common import MOVES, forward, load_model, move_to_index
from maia3.uci import Maia3UCIEngine, parse_args  # on sys.path via src.maia3.common

WEIGHTS = "external/maia3-weights/maia3-23m.pt"


def main(n_games):
    with open("config.yaml") as f:
        cfg = yaml.safe_load(f)
    data = np.load("data/maia3/training_data.npz")
    _, _, test_idx = split_by_game(data["game_ids"], cfg.get("seed", 42))
    test_games = sorted(set(data["game_ids"][test_idx].tolist()))[:n_games]

    ours = load_model(WEIGHTS).eval()
    engine = Maia3UCIEngine(parse_args(["--model", "maia3-23m", "--checkpoint-path", WEIGHTS, "--use-uci-history",
                                        "--device", "cpu", "--temperature", "0"]))
    engine.cfg.use_amp = False
    engine.multipv = 500  # the UCI option caps at 20 (clamp_multipv); report every legal move instead
    engine.ensure_model_loaded()

    games = {}
    with open(cfg["pgn_path"]) as f:
        idx = -1
        while (g := chess.pgn.read_game(f)) is not None:
            idx += 1
            if idx in test_games:
                games[idx] = g
            if idx > max(test_games):
                break

    checked, max_diff, top_agree = 0, 0.0, 0
    for gid in test_games:
        rows = np.where(data["game_ids"] == gid)[0]
        color = chess.WHITE if same_player(games[gid].headers["White"], cfg["username"]) else chess.BLACK
        board, played, r = games[gid].board(), [], 0
        for move in games[gid].mainline_moves():
            if board.turn == color and move_to_index(move, board) is not None:
                row = rows[r]
                r += 1
                assert data["fens"][row] == board.fen(), "dataset row out of sync with the game"
                engine.cmd_position("position startpos moves " + " ".join(played))
                engine.self_elo, engine.oppo_elo = int(data["self_elo"][row]), int(data["oppo_elo"][row])
                _, top = engine.score_moves()
                theirs = {m["move"].uci(): m["policy"] for m in top}

                with torch.no_grad():
                    logits = forward(ours, torch.from_numpy(data["tokens"][row:row + 1]),
                                     torch.tensor([data["self_elo"][row]]), torch.tensor([data["oppo_elo"][row]]))[0]
                legal = {mv.uci(): move_to_index(mv, board) for mv in board.legal_moves}
                legal = {u: i for u, i in legal.items() if i is not None}
                probs = torch.softmax(logits[list(legal.values())], 0).numpy()
                mine = dict(zip(legal, probs))

                assert set(mine) == set(theirs), "different legal move sets"
                max_diff = max(max_diff, max(abs(mine[u] - theirs[u]) for u in mine))
                top_agree += max(mine, key=mine.get) == max(theirs, key=theirs.get)
                checked += 1
            played.append(move.uci())
            board.push(move)

    print(f"{checked} positions from {len(test_games)} test games: top move agrees {top_agree}/{checked}, "
          f"max |p_ours - p_engine| = {max_diff:.2e}")
    assert top_agree == checked and max_diff < 1e-3, "our maia3 inputs differ from CSSLab's engine"

    # How often is the unmasked argmax an illegal move? (test split, our model)
    sample = test_idx[:2000]
    with torch.no_grad():
        logits = forward(ours, torch.from_numpy(data["tokens"][sample]),
                         torch.from_numpy(data["self_elo"][sample].astype(np.int64)),
                         torch.from_numpy(data["oppo_elo"][sample].astype(np.int64)))
    illegal = 0
    for row, best in zip(sample, logits.argmax(1).tolist()):
        board = chess.Board(data["fens"][row])
        legal = {move_to_index(mv, board) for mv in board.legal_moves}
        illegal += best not in legal
    print(f"raw argmax is an illegal move in {illegal}/{len(sample)} test positions ({illegal / len(sample):.1%}); "
          f"vocabulary size {len(MOVES)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=5)
    main(parser.parse_args().games)
