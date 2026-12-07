#!/usr/bin/env python3
"""Board figures for the docs, rendered with python-chess into docs/assets/.

  uv run python -m scripts.make_doc_figures
"""
import os

import chess
import chess.svg

OUT = "docs/assets"
SIZE = 260
LIGHT, DARK = "#f0d9b5", "#b58863"  # Lichess brown board, as on the site
COLORS = {"square light": LIGHT, "square dark": DARK}
# Italian Game after 1.e4 e5 2.Nf3 Nc6 3.Bc4 (white has just moved, black to play)
ITALIAN = ["e2e4", "e7e5", "g1f3", "b8c6", "f1c4"]


def board_after(moves):
    board = chess.Board()
    for m in moves:
        board.push_uci(m)
    return board


def save(name, svg):
    with open(os.path.join(OUT, name), "w") as f:
        f.write(svg)
    print(f"wrote {OUT}/{name}")


def main():
    os.makedirs(OUT, exist_ok=True)
    board = board_after(ITALIAN)

    # behavioral: left-right mirrored copy used as training augmentation
    save("aug-original.svg", chess.svg.board(board, size=SIZE, colors=COLORS, coordinates=True))
    save("aug-mirrored.svg", chess.svg.board(board.transform(chess.flip_horizontal), size=SIZE,
                                             colors=COLORS, coordinates=True))

    # maia / maia3: the board is always shown to the model from the side to move (black here)
    save("persp-actual.svg", chess.svg.board(board, size=SIZE, colors=COLORS, coordinates=True))
    save("persp-model.svg", chess.svg.board(board.mirror(), size=SIZE, colors=COLORS, coordinates=True))



def example_prediction():
    """A real test position: maia3's (no finetuning) top-3 legal moves as arrows, my actual move in green.
    Writes the figure and a caption snippet with the exact probabilities (included by the overview page)."""
    import numpy as np
    import torch
    import yaml
    from src.core.experiment import split_by_game
    from src.maia3.common import forward, load_model, move_to_index

    if not os.path.exists("data/maia3/training_data.npz"):
        return print("skip example: run make maia3-dataset first")
    with open("config.yaml") as f:
        seed = yaml.safe_load(f).get("seed", 42)
    data = np.load("data/maia3/training_data.npz")
    _, _, test_idx = split_by_game(data["game_ids"], seed)
    model = load_model("external/maia3-weights/maia3-23m.pt").eval()
    for row in test_idx:
        board = chess.Board(data["fens"][row])
        if board.fullmove_number < 14 or len(board.piece_map()) < 24:
            continue  # want a real middlegame, not an opening book move
        with torch.no_grad():
            logits = forward(model, torch.from_numpy(data["tokens"][row:row + 1]),
                             torch.tensor([data["self_elo"][row]]), torch.tensor([data["oppo_elo"][row]]))[0]
        legal = [mv for mv in board.legal_moves if move_to_index(mv, board) is not None]
        probs = torch.softmax(logits[[move_to_index(mv, board) for mv in legal]], 0)
        order = probs.argsort(descending=True)[:3].tolist()
        top = [(legal[i], float(probs[i])) for i in order]
        mine = next(mv for mv in legal if move_to_index(mv, board) == int(data["moves"][row]))
        if top[0][0] != mine or not 0.3 < top[0][1] < 0.6:
            continue  # a correct prediction that wasn't obvious
        arrows = [chess.svg.Arrow(mv.from_square, mv.to_square, color="#5b8c3acc" if mv == mine else "#8a8a8a99")
                  for mv, _ in top]
        save("example-prediction.svg", chess.svg.board(board, size=320, colors=COLORS, coordinates=True,
                                                       arrows=arrows, flipped=board.turn == chess.BLACK))
        names = ", ".join(f"**{board.san(mv)}** {100 * p:.0f}%" for mv, p in top)
        caption = (f"A position from one of my test games ({'Black' if board.turn == chess.BLACK else 'White'} to move). "
                   f"maia3's three most likely moves, before any finetuning: {names}. "
                   f"I played **{board.san(mine)}** (green).\n")
        with open(os.path.join(OUT, "example-prediction.md"), "w") as f:
            f.write(caption)
        return print(f"wrote {OUT}/example-prediction.md: {caption.strip()}")


if __name__ == "__main__":
    main()
    example_prediction()
