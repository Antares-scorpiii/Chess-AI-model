import re
import sys

import chess
import chess.pgn
import io
from typing import Iterator, Tuple


def name_key(name: str) -> frozenset:
    """A name as a set of lowercase words: 'Gukesh,D', 'Gukesh D' and 'D Gukesh' are one player."""
    return frozenset(re.findall(r"[\w-]+", name.lower()))  # _ and - belong to Lichess usernames


def same_player(name: str, username: str) -> bool:
    """True if a PGN White/Black header names `username` (case, punctuation and word order ignored)."""
    return bool(name_key(username)) and name_key(name) == name_key(username)


def parse_games(pgn_path: str, your_username: str) -> Iterator[Tuple[chess.Board, chess.Move, float, str, int]]:
    """
    Yields (board_state, move_played, clock_ratio, result, game_idx) for each position in your games.
    game_idx counts games in PGN order and is used to split train/val/test by game.
    """
    game_idx = -1
    with open(pgn_path) as f:
        while True:
            game = chess.pgn.read_game(f)
            if game is None:
                break
            game_idx += 1
            
            white = game.headers.get("White", "")
            black = game.headers.get("Black", "")
            result = game.headers.get("Result", "*")
            
            time_control = game.headers.get("TimeControl", "300+3")
            try:
                initial_seconds = float(time_control.split("+")[0])
                if initial_seconds <= 0:
                    initial_seconds = 300.0 # Fallback for pure increment or 0-time games
            except:
                initial_seconds = 300.0 # Default if unknown

            if not (same_player(white, your_username) or same_player(black, your_username)):
                continue
            
            you_are_white = same_player(white, your_username)
            board = game.board()
            
            node = game
            while not node.is_end():
                next_node = node.variation(0)
                move = next_node.move
                
                is_your_turn = (board.turn == chess.WHITE) == you_are_white
                
                if is_your_turn:
                    clock = next_node.clock()
                    if clock is None:
                        clock_ratio = 1.0
                    else:
                        clock_ratio = min(1.0, clock / initial_seconds)
                    
                    yield board.copy(), move, clock_ratio, result, game_idx
                
                board.push(move)
                node = next_node


if __name__ == "__main__":
    # make check-pgn: python -m src.core.data.parse <pgn> <username> prints how many games name the player
    with open(sys.argv[1]) as f:
        print(sum(same_player(h.get("White", ""), sys.argv[2]) or same_player(h.get("Black", ""), sys.argv[2])
                  for h in iter(lambda: chess.pgn.read_headers(f), None)))
