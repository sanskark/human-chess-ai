"""Stage 2: Chess board and move encodings.

Conventions (per PROJECT.md):
- Board encoding: 18 planes of shape (18, 8, 8):
    - Planes 0-5: Current player's pieces (P, N, B, R, Q, K)
    - Planes 6-11: Opponent's pieces (P, N, B, R, Q, K)
    - Planes 12-15: Castling rights (current K, current Q, opponent K, opponent Q)
    - Plane 16: En passant square (1 at ep_square if legal, else 0)
    - Plane 17: Side-to-move plane (constant 1.0 for current player)
- Mirroring: When Black is to move, mirror board vertically and swap colors,
  so the side to move is always White ("my pieces at the bottom").
- Move encoding: from_square * 64 + to_square (4096 classes), plus 72 extra
  classes for underpromotions (Knight, Bishop, Rook). Total classes: 4168.
- Rating normalization: (rating - 1500) / 400.
"""

from typing import Optional, Tuple
import chess
import numpy as np

# Total move classes: 4096 standard moves/queen promos + 72 underpromotions
NUM_MOVE_CLASSES = 4168
NUM_BOARD_PLANES = 18

# Piece type mapping: 1=Pawn, 2=Knight, 3=Bishop, 4=Rook, 5=Queen, 6=King
PIECE_TYPES = [
    chess.PAWN,
    chess.KNIGHT,
    chess.BISHOP,
    chess.ROOK,
    chess.QUEEN,
    chess.KING,
]

UNDERPROMOTION_PIECES = [chess.KNIGHT, chess.BISHOP, chess.ROOK]
UNDERPROMOTION_INDEX = {p: i for i, p in enumerate(UNDERPROMOTION_PIECES)}


def mirror_square(square: int) -> int:
    """Flip rank vertically (rank 1 <-> rank 8), keeping file unchanged.

    Design choice: Bitwise XOR with 56 (0b111000) flips the 3 rank bits while
    preserving the 3 file bits, giving standard vertical reflection.
    """
    return square ^ 56


def mirror_move(move: chess.Move) -> chess.Move:
    """Mirror a chess move vertically for color-agnostic representation.

    Design choice: Mirroring both squares while preserving promotion piece
    ensures moves remain valid in the mirrored board perspective.
    """
    return chess.Move(
        from_square=mirror_square(move.from_square),
        to_square=mirror_square(move.to_square),
        promotion=move.promotion,
    )


def normalize_rating(rating: float | int) -> float:
    """Normalize player Elo: (rating - 1500) / 400.

    If rating is already normalized (e.g. within [-10, 10]), returns as-is.
    """
    r = float(rating)
    if -10.0 <= r <= 10.0:
        return r
    return (r - 1500.0) / 400.0


def denormalize_rating(norm_rating: float) -> float:
    """Convert normalized rating back to Elo scalar."""
    return norm_rating * 400.0 + 1500.0


def encode_move(move: chess.Move, board: Optional[chess.Board] = None) -> int:
    """Encode a chess move into an integer index [0, 4168).

    Design choice: Maps 4096 standard moves (including queen promotions) to
    from_sq * 64 + to_sq, and 72 underpromotions (8 files x 3 directions x 3 pieces)
    to dedicated indices [4096, 4168), keeping the action space compact.
    """
    if move.promotion in UNDERPROMOTION_PIECES:
        from_file = chess.square_file(move.from_square)
        to_file = chess.square_file(move.to_square)
        direction_idx = to_file - from_file + 1  # 0: left capture, 1: push, 2: right capture
        piece_idx = UNDERPROMOTION_INDEX[move.promotion]
        return 4096 + (from_file * 3 + direction_idx) * 3 + piece_idx

    return move.from_square * 64 + move.to_square


def decode_move(index: int, board: Optional[chess.Board] = None) -> chess.Move:
    """Decode an integer index [0, 4168) back into a chess.Move.

    If board is provided, pawn moves to the 8th rank default to Queen promotion.
    """
    if not (0 <= index < NUM_MOVE_CLASSES):
        raise ValueError(f"Move index {index} out of range [0, {NUM_MOVE_CLASSES})")

    if index >= 4096:
        promo_code = index - 4096
        piece_idx = promo_code % 3
        dir_and_file = promo_code // 3
        direction_idx = dir_and_file % 3
        from_file = dir_and_file // 3
        from_sq = chess.square(from_file, 6)  # Rank 7
        to_file = from_file + direction_idx - 1
        to_sq = chess.square(to_file, 7)      # Rank 8
        promotion = UNDERPROMOTION_PIECES[piece_idx]
        return chess.Move(from_sq, to_sq, promotion=promotion)

    from_sq = index // 64
    to_sq = index % 64

    # Determine if this move is a queen promotion
    promotion = None
    if board is not None:
        piece = board.piece_at(from_sq)
        if piece is not None and piece.piece_type == chess.PAWN:
            target_rank = chess.square_rank(to_sq)
            if (board.turn == chess.WHITE and target_rank == 7) or (
                board.turn == chess.BLACK and target_rank == 0
            ):
                promotion = chess.QUEEN
    else:
        # Without board, check if move starts at rank 7 and ends at rank 8
        if chess.square_rank(from_sq) == 6 and chess.square_rank(to_sq) == 7:
            promotion = chess.QUEEN

    return chess.Move(from_sq, to_sq, promotion=promotion)


def encode_board(board: chess.Board) -> np.ndarray:
    """Encode board into an (18, 8, 8) float32 tensor from current player's perspective.

    Planes:
        0-5: Current player pieces (P, N, B, R, Q, K)
        6-11: Opponent pieces (P, N, B, R, Q, K)
        12-15: Castling rights (current K, current Q, opp K, opp Q)
        16: En passant square
        17: Side to move (constant 1.0)
    """
    tensor = np.zeros((NUM_BOARD_PLANES, 8, 8), dtype=np.float32)

    us = board.turn
    them = not us

    # Piece planes 0-5 (us) and 6-11 (them)
    for p_idx, piece_type in enumerate(PIECE_TYPES):
        for sq in board.pieces(piece_type, us):
            tensor[p_idx, chess.square_rank(sq), chess.square_file(sq)] = 1.0
        for sq in board.pieces(piece_type, them):
            tensor[6 + p_idx, chess.square_rank(sq), chess.square_file(sq)] = 1.0

    # Castling rights planes 12-15
    if board.has_kingside_castling_rights(us):
        tensor[12, :, :] = 1.0
    if board.has_queenside_castling_rights(us):
        tensor[13, :, :] = 1.0
    if board.has_kingside_castling_rights(them):
        tensor[14, :, :] = 1.0
    if board.has_queenside_castling_rights(them):
        tensor[15, :, :] = 1.0

    # En passant square plane 16
    if board.ep_square is not None and board.has_legal_en_passant():
        tensor[16, chess.square_rank(board.ep_square), chess.square_file(board.ep_square)] = 1.0

    # Side-to-move plane 17
    tensor[17, :, :] = 1.0

    return tensor


def decode_board(tensor: np.ndarray, side_to_move: chess.Color = chess.WHITE) -> chess.Board:
    """Reconstruct a chess.Board from an (18, 8, 8) tensor.

    Useful for verification and round-trip unit tests.
    """
    board = chess.Board(fen=None)  # Start completely empty
    board.clear()
    board.turn = side_to_move

    us = side_to_move
    them = not us

    # Piece planes
    for p_idx, piece_type in enumerate(PIECE_TYPES):
        us_indices = np.argwhere(tensor[p_idx] == 1.0)
        for r, c in us_indices:
            board.set_piece_at(chess.square(int(c), int(r)), chess.Piece(piece_type, us))

        them_indices = np.argwhere(tensor[6 + p_idx] == 1.0)
        for r, c in them_indices:
            board.set_piece_at(chess.square(int(c), int(r)), chess.Piece(piece_type, them))

    # Castling rights
    castling_fen_parts = []
    if tensor[12, 0, 0] == 1.0:
        castling_fen_parts.append("K" if us == chess.WHITE else "k")
    if tensor[13, 0, 0] == 1.0:
        castling_fen_parts.append("Q" if us == chess.WHITE else "q")
    if tensor[14, 0, 0] == 1.0:
        castling_fen_parts.append("k" if us == chess.WHITE else "K")
    if tensor[15, 0, 0] == 1.0:
        castling_fen_parts.append("q" if us == chess.WHITE else "Q")

    castling_str = "".join(castling_fen_parts) if castling_fen_parts else "-"
    board.set_castling_fen(castling_str)

    # En passant
    ep_indices = np.argwhere(tensor[16] == 1.0)
    if len(ep_indices) > 0:
        r, c = ep_indices[0]
        board.ep_square = chess.square(int(c), int(r))

    return board


def prepare_position(
    board: chess.Board,
    move: chess.Move,
    rating: float | int,
) -> Tuple[np.ndarray, int, float]:
    """Prepare (board tensor, move index, normalized rating) with perspective mirroring.

    Design choice: Automatically mirrors board and move if Black is to move so
    the neural net only learns from White's perspective, doubling sample efficiency.
    """
    if board.turn == chess.BLACK:
        working_board = board.mirror()
        working_move = mirror_move(move)
    else:
        working_board = board
        working_move = move

    tensor = encode_board(working_board)
    move_idx = encode_move(working_move, working_board)
    norm_rating = normalize_rating(rating)

    return tensor, move_idx, norm_rating
