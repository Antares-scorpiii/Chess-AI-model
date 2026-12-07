import h5py
import numpy as np
import argparse
from tqdm import tqdm
from .parse import parse_games
from .features import board_to_tensor, move_to_index, tensor_flip_horizontal, move_index_flip_horizontal

def build_dataset(pgn_path: str, username: str, output_path: str):
    """Build HDF5 dataset from PGN file."""
    boards, moves, results, game_ids, flipped, fens = [], [], [], [], [], []
    
    print(f"Parsing games from {pgn_path} for {username}...")
    
    positions_count = 0

    for board, move, clock_ratio, result, game_idx in tqdm(parse_games(pgn_path, username)):
        tensor = board_to_tensor(board, clock_ratio)
        idx = move_to_index(move)
        result_val = {"1-0": 1.0, "0-1": -1.0, "1/2-1/2": 0.0}.get(result, 0.0)
        
        # Original
        boards.append(tensor)
        moves.append(idx)
        results.append(result_val)
        game_ids.append(game_idx)
        flipped.append(False)
        fens.append(board.fen())

        # Flipped (augmentation; kept in the same game so it never leaks across splits)
        boards.append(tensor_flip_horizontal(tensor))
        moves.append(move_index_flip_horizontal(idx))
        results.append(result_val)
        game_ids.append(game_idx)
        flipped.append(True)
        fens.append(board.fen())

        positions_count += 2
    
    if positions_count == 0:
        print("No games found for the user. Check the username and PGN contents.")
        return

    boards = np.array(boards, dtype=np.float32)
    moves = np.array(moves, dtype=np.int64)
    results = np.array(results, dtype=np.float32)
    
    print(f"Saving {positions_count} positions to {output_path}...")
    with h5py.File(output_path, "w") as f:
        f.create_dataset("boards", data=boards, compression="gzip")
        f.create_dataset("moves", data=moves, compression="gzip")
        f.create_dataset("results", data=results, compression="gzip")
        f.create_dataset("game_ids", data=np.array(game_ids, dtype=np.int32), compression="gzip")
        f.create_dataset("flipped", data=np.array(flipped, dtype=bool), compression="gzip")
        f.create_dataset("fens", data=np.array(fens, dtype=object), dtype=h5py.string_dtype(), compression="gzip")
        f.attrs["num_positions"] = len(moves)
        f.attrs["username"] = username
    
    print(f"Dataset complete! {len(moves):,} positions → {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pgn", required=True)
    parser.add_argument("--username", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    
    build_dataset(args.pgn, args.username, args.output)
