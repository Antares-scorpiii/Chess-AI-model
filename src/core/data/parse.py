import chess
import chess.pgn
import io
from typing import Iterator, Tuple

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
            
            white = game.headers.get("White", "").lower()
            black = game.headers.get("Black", "").lower()
            result = game.headers.get("Result", "*")
            
            time_control = game.headers.get("TimeControl", "300+3")
            try:
                initial_seconds = float(time_control.split("+")[0])
                if initial_seconds <= 0:
                    initial_seconds = 300.0 # Fallback for pure increment or 0-time games
            except:
                initial_seconds = 300.0 # Default if unknown

            if your_username.lower() not in [white, black]:
                continue
            
            you_are_white = your_username.lower() == white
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
