import chess
import numpy as np

PIECE_TO_PLANE = {
    (chess.PAWN,   chess.WHITE): 0,
    (chess.KNIGHT, chess.WHITE): 1,
    (chess.BISHOP, chess.WHITE): 2,
    (chess.ROOK,   chess.WHITE): 3,
    (chess.QUEEN,  chess.WHITE): 4,
    (chess.KING,   chess.WHITE): 5,
    (chess.PAWN,   chess.BLACK): 6,
    (chess.KNIGHT, chess.BLACK): 7,
    (chess.BISHOP, chess.BLACK): 8,
    (chess.ROOK,   chess.BLACK): 9,
    (chess.QUEEN,  chess.BLACK): 10,
    (chess.KING,   chess.BLACK): 11,
}

# --- Maia/Lc0 Specific Encoding ---
MAIA_POLICY_INDEX = None

def get_maia_policy_index():
    global MAIA_POLICY_INDEX
    if MAIA_POLICY_INDEX is None:
        import sys
        import os
        maia_path = os.path.join(os.getcwd(), "external/maia-chess/move_prediction")
        if maia_path not in sys.path:
            sys.path.append(maia_path)
        try:
            from maia_chess_backend.maia.policy_index import policy_index
            MAIA_POLICY_INDEX = policy_index
        except ImportError:
            # Fallback or error
            raise ImportError("Could not find maia-chess external repository. Run 'make maia-download' first.")
    return MAIA_POLICY_INDEX

def board_to_tensor(board: chess.Board, clock_ratio: float = 0.0) -> np.ndarray:
    """
    Convert board to (19, 8, 8) float32 tensor (Behavioral standard).
    Planes 0-11: Piece placement
    Planes 12-15: Castling rights
    Plane 16: Side to move
    Plane 17: 50-move rule
    Plane 18: Clock ratio (time remaining)
    """
    tensor = np.zeros((19, 8, 8), dtype=np.float32)
    
    # Current board pieces (Planes 0-11)
    for square in chess.SQUARES:
        piece = board.piece_at(square)
        if piece:
            plane = PIECE_TO_PLANE[(piece.piece_type, piece.color)]
            row, col = divmod(square, 8)
            tensor[plane, row, col] = 1.0
            
    # Castling rights (Planes 12-15)
    tensor[12, :, :] = float(board.has_kingside_castling_rights(chess.WHITE))
    tensor[13, :, :] = float(board.has_queenside_castling_rights(chess.WHITE))
    tensor[14, :, :] = float(board.has_kingside_castling_rights(chess.BLACK))
    tensor[15, :, :] = float(board.has_queenside_castling_rights(chess.BLACK))
    
    # Side to move (Plane 16)
    tensor[16, :, :] = float(board.turn == chess.WHITE)
    
    # 50-move rule (Plane 17)
    tensor[17, :, :] = board.halfmove_clock / 100.0

    # Clock ratio (Plane 18)
    tensor[18, :, :] = clock_ratio
    
    return tensor

def move_to_index(move: chess.Move) -> int:
    """Encode move as integer index 0-4095 (from_sq * 64 + to_sq). Used for behavioral models."""
    return move.from_square * 64 + move.to_square

def move_to_maia_index(move: chess.Move, board: chess.Board) -> int:
    """Encode move as Maia/Lc0 index 0-1857."""
    # Lc0 requires moves to be from moving side's perspective
    if board.turn == chess.BLACK:
        # Flip the move for Black
        # Square mapping: 0 -> 56, 7 -> 63 etc (mirror vertical)
        from_sq = chess.square_mirror(move.from_square)
        to_sq = chess.square_mirror(move.to_square)
        m = chess.Move(from_sq, to_sq, move.promotion)
    else:
        m = move
        
    uci = m.uci()
    # Knight promotions are encoded as regular moves in Lc0 policy
    if uci.endswith('n'):
        uci = uci[:-1]
        
    idx_list = get_maia_policy_index()
    try:
        return idx_list.index(uci)
    except ValueError:
        # If move not in policy (illegal or special), return None
        return None

def board_to_maia_tensor_legacy(board: chess.Board) -> np.ndarray:
    """
    The original encoder: current position only, plane 12 set to 1. Kept only to evaluate the
    Maia model deployed before the Lc0-correct encoder below (static/js/ai.js still matches this).
    """
    # Use mirror() if it's Black's turn to get the 'through-the-eyes-of-Black' board
    perspective_board = board.mirror() if board.turn == chess.BLACK else board
    
    tensor = np.zeros((112, 8, 8), dtype=np.float32)
    
    # Lc0 v20/v21 uses 13 planes per board state
    # 0-5: US pieces, 6-11: THEM pieces, 12: All 1s
    # We populate only the current board state (first block)
    for square in chess.SQUARES:
        piece = perspective_board.piece_at(square)
        if piece:
            plane_offset = 0 if piece.color == chess.WHITE else 6
            plane = plane_offset + (piece.piece_type - 1)
            row, col = divmod(square, 8)
            tensor[plane, row, col] = 1.0
            
    # Plane 12: All ones (current side presence)
    tensor[12, :, :] = 1.0
    
    # Metadata planes (104-111)
    # 104-107: Castling rights (US-OO, US-OOO, THEM-OO, THEM-OOO)
    tensor[104, :, :] = float(perspective_board.has_kingside_castling_rights(chess.WHITE))
    tensor[105, :, :] = float(perspective_board.has_queenside_castling_rights(chess.WHITE))
    tensor[106, :, :] = float(perspective_board.has_kingside_castling_rights(chess.BLACK))
    tensor[107, :, :] = float(perspective_board.has_queenside_castling_rights(chess.BLACK))
    
    # 108: Side to move (always 1.0 in flipped perspective for US)
    tensor[108, :, :] = 1.0
    
    # 109: 50-move rule
    tensor[109, :, :] = perspective_board.halfmove_clock / 100.0
    
    # 111: All ones (Edge detection)
    tensor[111, :, :] = 1.0
    
    return tensor

def _lc0_piece_planes(tensor, board, base, flip):
    """Fill planes base..base+11 with `board` seen by the side to move in the current position."""
    view = board.mirror() if flip else board
    for square, piece in view.piece_map().items():
        plane = base + (0 if piece.color == chess.WHITE else 6) + piece.piece_type - 1
        tensor[plane, square // 8, square % 8] = 1.0


def board_to_maia_tensor(board: chess.Board) -> np.ndarray:
    """
    (112, 8, 8) tensor in Lc0's classical 112-plane input format, which Maia was trained on.
    Needs the game history in board.move_stack (pass the live game board, or a copy of it).

    Planes 13*h .. 13*h+12 for h = 0 (current) .. 7 (seven plies back):
        0-5 own pieces, 6-11 opponent pieces, 12 = 1 if that position occurred earlier in the game.
        All history steps use the *current* side to move's perspective; steps before the game start are 0.
    104/105: own queenside/kingside castling, 106/107: opponent queenside/kingside castling
    108: 1 if black is to move   109: halfmove clock (raw ply count)   110: 0   111: all ones
    """
    flip = board.turn == chess.BLACK
    tensor = np.zeros((112, 8, 8), dtype=np.float32)

    # Replay the game once to get every position and its repetition key
    replay = board.root()
    positions = [replay.copy(stack=False)]
    for move in board.move_stack:
        replay.push(move)
        positions.append(replay.copy(stack=False))
    keys = [p._transposition_key() for p in positions]

    for h in range(8):
        i = len(positions) - 1 - h
        if i < 0:
            break
        _lc0_piece_planes(tensor, positions[i], 13 * h, flip)
        if keys[i] in keys[:i]:
            tensor[13 * h + 12] = 1.0

    us, them = (chess.BLACK, chess.WHITE) if flip else (chess.WHITE, chess.BLACK)
    tensor[104] = float(board.has_queenside_castling_rights(us))
    tensor[105] = float(board.has_kingside_castling_rights(us))
    tensor[106] = float(board.has_queenside_castling_rights(them))
    tensor[107] = float(board.has_kingside_castling_rights(them))
    tensor[108] = float(flip)
    tensor[109] = float(board.halfmove_clock)
    tensor[111] = 1.0
    return tensor

def index_to_move(index: int, board: chess.Board = None) -> chess.Move:
    """Decode integer index back to Move. Auto-promotes to Queen if applicable."""
    from_sq = index // 64
    to_sq = index % 64
    
    promotion = None
    if board is not None:
        piece = board.piece_at(from_sq)
        if piece and piece.piece_type == chess.PAWN:
            # Check if moving to rank 1 (Black) or rank 8 (White)
            if chess.square_rank(to_sq) == 0 or chess.square_rank(to_sq) == 7:
                promotion = chess.QUEEN
                
    return chess.Move(from_sq, to_sq, promotion=promotion)

def tensor_flip_horizontal(tensor: np.ndarray) -> np.ndarray:
    flipped = tensor.copy()
    # Flip the 8x8 squares horizontally
    flipped = flipped[:, :, ::-1]
    # Swap castling rights (WK:12 <-> WQ:13, BK:14 <-> BQ:15)
    flipped[[12, 13], :, :] = flipped[[13, 12], :, :]
    flipped[[14, 15], :, :] = flipped[[15, 14], :, :]
    return flipped

def move_index_flip_horizontal(index: int) -> int:
    from_sq = index // 64
    to_sq = index % 64
    
    from_row, from_col = divmod(from_sq, 8)
    to_row, to_col = divmod(to_sq, 8)
    
    flipped_from_sq = from_row * 8 + (7 - from_col)
    flipped_to_sq = to_row * 8 + (7 - to_col)
    
    return flipped_from_sq * 64 + flipped_to_sq
