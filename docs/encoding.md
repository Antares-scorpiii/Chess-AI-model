# Board Encoding

Each model sees the board differently, and in every case a wrong input still produces legal-looking moves, just
worse ones. That makes encoding bugs silent; the checks listed at the end are how they are caught.

| | behavioral | maia | maia3 |
|---|---|---|---|
| Shape | 19 × 8 × 8 | 112 × 8 × 8 | 64 tokens × 96 + 2 ratings |
| History | current position only | last 8 positions | last 8 positions |
| Orientation | absolute (White at the bottom) | side to move at the bottom | side to move at the bottom |
| Extra inputs | castling, side to move, 50-move counter, my clock | castling, side to move, 50-move counter, repetitions | both players' ratings |
| Moves | 4,096 from-to pairs | 1,858 Lc0 moves | 4,352 (from-to + promotions) |
| Code | `board_to_tensor` | `board_to_maia_tensor` | CSSLab's `tokenize_board` |

The Python encoders live in `src/core/data/features.py` (maia3 imports CSSLab's own code via
`src/maia3/common.py`). The browser has matching encoders in `static/js/ai.js`.

## behavioral: 19 planes

| Planes | Content |
|---|---|
| 0–5 | White P, N, B, R, Q, K |
| 6–11 | Black p, n, b, r, q, k |
| 12–15 | Castling rights: White O-O, White O-O-O, Black O-O, Black O-O-O (whole plane 0 or 1) |
| 16 | Side to move (1 = White) |
| 17 | 50-move counter / 100 |
| 18 | Clock: remaining time / starting time for the side to move |

`tensor[plane, rank, file]` with a1 = (0, 0). chess.js lists the board from rank 8 down, so the browser maps
row `r`, column `c` to `(7 − r) * 8 + c`.

## maia: Lc0 112 planes

Lc0's classical input format, which maia was trained on:

| Planes | Content |
|---|---|
| 13·h + 0–5 | Own pieces, *h* plies ago (h = 0 … 7) |
| 13·h + 6–11 | Opponent's pieces, *h* plies ago |
| 13·h + 12 | 1 if that position had already occurred earlier in the game |
| 104, 105 | Own queenside, kingside castling |
| 106, 107 | Opponent's queenside, kingside castling |
| 108 | 1 if Black is to move |
| 109 | 50-move counter (raw ply count) |
| 110 | 0 |
| 111 | all ones |

**Orientation.** Every history step is drawn from the perspective of the side to move *now*. When Black is to
move, `board.mirror()` flips the ranks and swaps the colours, so "own pieces" are always planes 0–5 and the side
to move always plays up the board. Moves are mirrored the same way before lookup in Lc0's move list (e7e5 → e2e4).

**History.** The encoder needs the game so far, so it reads `board.move_stack`. Steps before the first move are left at 0.

The original encoder (`board_to_maia_tensor_legacy`) filled only h = 0 and set the repetition plane to 1. It is kept
only to score the maia model that was on the site before this work, which was trained with it; see
[Models › maia](models.md).

## maia3: square tokens

Each of the 64 squares is one token. A token holds the square's contents in each of the last 8 positions:
12 one-hot piece types × 8 = 96 values, oldest first. Every position is mirrored when Black is to move in it, as in
CSSLab's engine. Early in a game, the first position is repeated to fill the 8 slots.

The two ratings aren't board features. Each becomes a learned embedding that is concatenated onto every token
before the first layer (see [Models › maia3](models.md)).

Moves are scored from the side to move's perspective, so a Black move is mirrored before lookup, as with maia.

## Checks

- `python -m src.core.model.maia_weights`: base maia, loaded and fed the start position, must open with a
  mainstream move and produce sane logits.
- `python -m scripts.verify_maia3`: our maia3 inputs give the same move probabilities as CSSLab's own engine.
- `python -m scripts.check_js_parity`: the browser's encoders (`static/js/ai.js`) build exactly the tensors the
  Python ones do, position by position, for all three models.
- Accuracy against my actual moves, which is what exposed both maia bugs. A wrong encoding doesn't crash; it
  just scores lower.
