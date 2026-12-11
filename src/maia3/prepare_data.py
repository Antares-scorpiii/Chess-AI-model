"""PGN → maia3 training arrays for one player's moves.

Saves data/maia3/training_data.npz with
  tokens    (N, 64, 96) uint8   last 8 positions, 12 piece planes each
  self_elo  (N,) int16          the player's rating in that game (PGN header)
  oppo_elo  (N,) int16          the opponent's rating
  moves     (N,) int16          index into the 4352-move vocabulary
  game_ids  (N,) int32          PGN game order, same numbering as the other datasets
  fens      (N,) str            position, for legal-move metrics
"""
import argparse
import os

import chess
import chess.pgn
import numpy as np
import yaml

from src.core.data.parse import same_player
from src.maia3.common import game_tokens, move_to_index

DEFAULT_ELO = 1500  # used only when a PGN header has no rating


def rating(headers, key):
    try:
        return int(headers.get(key, ""))
    except ValueError:
        return None


def prepare(pgn_path, output_dir, username):
    cols = {k: [] for k in ("tokens", "self_elo", "oppo_elo", "moves", "game_ids", "fens")}
    missing_elo = 0
    game_idx = -1
    with open(pgn_path) as f:
        while (game := chess.pgn.read_game(f)) is not None:
            game_idx += 1
            h = game.headers
            if same_player(h.get("White", ""), username):
                color, me, opp = chess.WHITE, rating(h, "WhiteElo"), rating(h, "BlackElo")
            elif same_player(h.get("Black", ""), username):
                color, me, opp = chess.BLACK, rating(h, "BlackElo"), rating(h, "WhiteElo")
            else:
                continue
            missing_elo += me is None or opp is None
            for board, move, tokens in game_tokens(game):
                if board.turn != color:
                    continue
                idx = move_to_index(move, board)
                if idx is None:
                    continue
                cols["tokens"].append(tokens)
                cols["self_elo"].append(me or DEFAULT_ELO)
                cols["oppo_elo"].append(opp or DEFAULT_ELO)
                cols["moves"].append(idx)
                cols["game_ids"].append(game_idx)
                cols["fens"].append(board.fen())
            if game_idx % 500 == 0:
                print(f"{game_idx} games, {len(cols['moves'])} positions", flush=True)

    os.makedirs(output_dir, exist_ok=True)
    out = os.path.join(output_dir, "training_data.npz")
    np.savez(out,
             tokens=np.stack(cols["tokens"]).astype(np.uint8),
             self_elo=np.array(cols["self_elo"], dtype=np.int16),
             oppo_elo=np.array(cols["oppo_elo"], dtype=np.int16),
             moves=np.array(cols["moves"], dtype=np.int16),
             game_ids=np.array(cols["game_ids"], dtype=np.int32),
             fens=np.array(cols["fens"]))
    print(f"{len(cols['moves'])} positions from {len(set(cols['game_ids']))} games → {out} "
          f"({missing_elo} games without a rating header, given {DEFAULT_ELO})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--output", default="data/maia3")
    args = parser.parse_args()
    with open(args.config) as f:
        config = yaml.safe_load(f)
    prepare(config["pgn_path"], args.output, config["username"])
