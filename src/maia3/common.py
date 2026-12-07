"""maia3 helpers. The model, tokenizer and move vocabulary come from CSSLab/maia3 (AGPL-3.0),
cloned into external/maia3 by `make maia3-download`; we import them rather than copy them so the
encoding can never drift from what the released weights were trained on."""
import os
import sys
import types
from collections import deque

import chess
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.getcwd(), "external/maia3"))
from maia3.dataset import get_historical_tokens, tokenize_board  # noqa: E402
from maia3.model_registry import MODEL_SPECS  # noqa: E402
from maia3.models import MAIA3Model  # noqa: E402
from maia3.utils import get_all_possible_moves, mirror_move  # noqa: E402

MOVES = get_all_possible_moves()  # 4352 = 64*64 from-to + 256 promotions, side-to-move perspective
MOVE_INDEX = {m: i for i, m in enumerate(MOVES)}
HISTORY = 8


def model_config(size="maia3-23m"):
    return types.SimpleNamespace(**next(s for s in MODEL_SPECS if s.name == size).config)


def load_model(weights_path, size="maia3-23m", device="cpu"):
    """Build the architecture for `size` and load either a released checkpoint or our finetuned state dict."""
    model = MAIA3Model(model_config(size))
    sd = torch.load(weights_path, map_location="cpu", weights_only=True)
    sd = sd.get("model_state_dict", sd)
    missing, unexpected = model.load_state_dict({k.replace("smolgen", "gab"): v for k, v in sd.items()}, strict=False)
    assert not missing and not unexpected, f"checkpoint mismatch: {missing[:3]} {unexpected[:3]}"
    return model.to(device)


def move_to_index(move: chess.Move, board: chess.Board):
    """Vocabulary index of `move` played in `board` (mirrored for black, as the model sees it)."""
    uci = move.uci() if board.turn == chess.WHITE else mirror_move(move.uci())
    return MOVE_INDEX.get(uci)


def game_tokens(game):
    """Yield (board, move, tokens[64, 12*HISTORY] uint8) for every move of a game.
    History is the real game history (oldest first), padded with the first position early on."""
    board = game.board()
    history = deque([tokenize_board(board)], maxlen=HISTORY)
    for move in game.mainline_moves():
        tokens = get_historical_tokens(history, model_config(), 0, 0, 0, 0)[:, :12 * HISTORY]
        yield board.copy(), move, tokens.to(torch.uint8).numpy()
        board.push(move)
        history.append(tokenize_board(board))


def forward(model, tokens, self_elo, oppo_elo):
    """tokens (B, 64, 96) uint8/float → move logits (B, 4352). Appends the unused clock column."""
    tokens = tokens.float()
    tokens = torch.cat([tokens, torch.zeros(*tokens.shape[:2], 1, device=tokens.device)], dim=-1)
    logits, _, _ = model(tokens, self_elo.long(), oppo_elo.long())
    return logits
