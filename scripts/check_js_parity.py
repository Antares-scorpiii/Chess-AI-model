#!/usr/bin/env python3
"""The browser must build exactly the tensors the models were trained on. This replays test games through the
Python encoders (src/core/data/features.py) and the JavaScript ones (static/js/ai.js, run in node with chess.js
0.10.3, the version the site loads) and compares every position.

  uv run python -m scripts.check_js_parity [--games 3]      (needs node)
"""
import argparse
import json
import os
import subprocess
import urllib.request

import chess
import chess.pgn
import numpy as np
import yaml

from src.core.data.features import board_to_maia_tensor, board_to_tensor
from src.core.experiment import split_by_game
from src.maia3.common import game_tokens, move_to_index as maia3_move_index

CHESS_JS = "external/js/chess-0.10.3.min.js"
CHESS_JS_URL = "https://cdnjs.cloudflare.com/ajax/libs/chess.js/0.10.3/chess.min.js"
CASES = "external/js/parity-cases.json"

NODE = r"""
const fs = require('fs');
const { Chess } = require(process.argv[1]);  // node -e: arguments start at argv[1]
const AIEngine = new Function('Chess', fs.readFileSync('static/js/ai.js', 'utf8') + '; return AIEngine;')(Chess);
const cases = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
const engine = new AIEngine();
let worst = { maia: 0, behavioral: 0, maia3: 0 }, n = 0, badMoves = 0;
for (const c of cases) {
  const game = new Chess();
  for (const uci of c.moves) game.move({ from: uci.slice(0, 2), to: uci.slice(2, 4), promotion: uci[4] });
  const maia = AIEngine.maiaLc0Board(game);
  engine.encoding = 'from_to_64x64';
  const behav = engine.boardToTensor(game, c.clock);
  const maia3 = AIEngine.maia3Tokens(game);
  if (c.next) {
    const mv = game.moves({ verbose: true }).find(m => m.from + m.to + (m.promotion || '') === c.next);
    if (AIEngine.maia3MoveIndex(mv, game.turn()) !== c.maia3_move) badMoves++;
  }
  for (const [name, got, want] of [['maia', maia, c.maia], ['behavioral', behav, c.behavioral], ['maia3', maia3, c.maia3]]) {
    for (let i = 0; i < want.length; i++) worst[name] = Math.max(worst[name], Math.abs(got[i] - want[i]));
  }
  n++;
}
console.log(JSON.stringify({ positions: n, max_abs_diff: worst, maia3_move_index_mismatches: badMoves }));
"""


def main(n_games):
    os.makedirs("external/js", exist_ok=True)
    if not os.path.exists(CHESS_JS):
        urllib.request.urlretrieve(CHESS_JS_URL, CHESS_JS)

    with open("config.yaml") as f:
        cfg = yaml.safe_load(f)
    data = np.load("data/maia3/training_data.npz")  # any dataset works: only game ids are needed
    _, _, test_idx = split_by_game(data["game_ids"], cfg.get("seed", 42))
    wanted = sorted(set(data["game_ids"][test_idx].tolist()))[:n_games]

    cases, idx = [], -1
    with open(cfg["pgn_path"]) as f:
        while (g := chess.pgn.read_game(f)) is not None and idx < max(wanted):
            idx += 1
            if idx not in wanted:
                continue
            board, moves = g.board(), []
            for i, (_, move, tokens) in enumerate(game_tokens(g)):
                clock = round(0.1 + 0.9 * (i % 10) / 10, 2)
                cases.append({"moves": list(moves), "clock": clock, "next": move.uci(),
                              "maia3_move": maia3_move_index(move, board),
                              "maia": board_to_maia_tensor(board).ravel().tolist(),
                              "behavioral": board_to_tensor(board, clock).ravel().tolist(),
                              "maia3": tokens.astype(float).ravel().tolist()})
                moves.append(move.uci())
                board.push(move)
    with open(CASES, "w") as f:
        json.dump(cases, f)

    out = subprocess.run(["node", "-e", NODE, os.path.abspath(CHESS_JS), CASES], capture_output=True, text=True)
    if out.returncode:
        raise SystemExit(out.stderr)
    result = json.loads(out.stdout)
    print(f"{result['positions']} positions from {len(wanted)} test games, max |js - python|: {result['max_abs_diff']}")
    assert all(v < 1e-6 for v in result["max_abs_diff"].values()), "browser encoders differ from training encoders"
    assert result["maia3_move_index_mismatches"] == 0, "browser maia3 move indices differ"
    print("ok: browser inputs match training inputs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=3)
    main(parser.parse_args().games)
