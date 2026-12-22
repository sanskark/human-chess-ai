"""Unit tests for Stage 2: Board and Move Encodings."""

import chess
import numpy as np
import pytest

from src.encoding import (
    NUM_BOARD_PLANES,
    NUM_MOVE_CLASSES,
    UNDERPROMOTION_PIECES,
    decode_board,
    decode_move,
    denormalize_rating,
    encode_board,
    encode_move,
    mirror_move,
    mirror_square,
    normalize_rating,
    prepare_position,
)


class TestMirroring:
    def test_mirror_square_symmetry(self):
        for sq in range(64):
            # Mirroring twice returns original square
            assert mirror_square(mirror_square(sq)) == sq

        # Check explicit squares
        assert mirror_square(chess.E2) == chess.E7
        assert mirror_square(chess.A1) == chess.A8
        assert mirror_square(chess.H8) == chess.H1

    def test_mirror_move(self):
        move = chess.Move(chess.E2, chess.E4)
        mirrored = mirror_move(move)
        assert mirrored == chess.Move(chess.E7, chess.E5)
        # Round trip
        assert mirror_move(mirrored) == move

    def test_mirror_move_underpromotion(self):
        move = chess.Move(chess.E7, chess.E8, promotion=chess.KNIGHT)
        mirrored = mirror_move(move)
        assert mirrored == chess.Move(chess.E2, chess.E1, promotion=chess.KNIGHT)
        assert mirror_move(mirrored) == move

    def test_mirror_board_legality(self):
        # 1. e4 e5
        board = chess.Board()
        board.push_san("e4")
        # Now Black to move
        black_move = chess.Move.from_uci("e7e5")
        assert board.is_legal(black_move)

        # Mirrored board should be White to move, with mirrored move legal
        mirrored_board = board.mirror()
        assert mirrored_board.turn == chess.WHITE
        mirrored_move = mirror_move(black_move)
        assert mirrored_board.is_legal(mirrored_move)


class TestMoveEncoding:
    def test_standard_moves_round_trip(self):
        board = chess.Board()
        test_moves = [
            chess.Move(chess.E2, chess.E4),
            chess.Move(chess.G1, chess.F3),
            chess.Move(chess.B1, chess.C3),
            chess.Move(chess.E1, chess.G1),  # Kingside castle
            chess.Move(chess.E1, chess.C1),  # Queenside castle
            chess.Move(chess.A7, chess.A5),
        ]
        for move in test_moves:
            idx = encode_move(move, board)
            assert 0 <= idx < 4096
            decoded = decode_move(idx, board)
            assert decoded == move

    def test_queen_promotion_round_trip(self):
        # Setup position with pawn on 7th rank ready to promote
        board = chess.Board("8/4P3/8/8/8/8/8/4K2k w - - 0 1")
        promo_move = chess.Move(chess.E7, chess.E8, promotion=chess.QUEEN)
        idx = encode_move(promo_move, board)
        assert 0 <= idx < 4096

        decoded = decode_move(idx, board)
        assert decoded == promo_move

    def test_queen_promotion_capture_round_trip(self):
        board = chess.Board("3r4/4P3/8/8/8/8/8/4K2k w - - 0 1")
        capture_promo = chess.Move(chess.E7, chess.D8, promotion=chess.QUEEN)
        idx = encode_move(capture_promo, board)
        assert 0 <= idx < 4096

        decoded = decode_move(idx, board)
        assert decoded == capture_promo

    def test_underpromotions_round_trip(self):
        board = chess.Board("3r1r2/4P3/8/8/8/8/8/4K2k w - - 0 1")
        # Test push and capture in both directions for all underpromotion pieces
        from_sq = chess.E7
        to_squares = [chess.D8, chess.E8, chess.F8]  # left, push, right

        for to_sq in to_squares:
            for piece in UNDERPROMOTION_PIECES:
                move = chess.Move(from_sq, to_sq, promotion=piece)
                idx = encode_move(move, board)
                # Underpromotions should map to [4096, 4168)
                assert 4096 <= idx < NUM_MOVE_CLASSES

                decoded = decode_move(idx, board)
                assert decoded == move

    def test_all_possible_underpromotion_classes_unique(self):
        seen_indices = set()
        for from_file in range(8):
            for d in (-1, 0, 1):
                to_file = from_file + d
                if 0 <= to_file < 8:
                    from_sq = chess.square(from_file, 6)
                    to_sq = chess.square(to_file, 7)
                    for p in UNDERPROMOTION_PIECES:
                        m = chess.Move(from_sq, to_sq, promotion=p)
                        idx = encode_move(m)
                        assert 4096 <= idx < NUM_MOVE_CLASSES
                        assert idx not in seen_indices
                        seen_indices.add(idx)

                        decoded = decode_move(idx)
                        assert decoded == m

        assert len(seen_indices) <= 72


class TestBoardEncoding:
    def test_initial_board_round_trip(self):
        board = chess.Board()
        tensor = encode_board(board)
        assert tensor.shape == (NUM_BOARD_PLANES, 8, 8)
        assert tensor.dtype == np.float32

        decoded = decode_board(tensor, side_to_move=board.turn)
        assert decoded.piece_map() == board.piece_map()
        assert decoded.turn == board.turn
        assert decoded.has_kingside_castling_rights(chess.WHITE) == board.has_kingside_castling_rights(chess.WHITE)
        assert decoded.has_queenside_castling_rights(chess.WHITE) == board.has_queenside_castling_rights(chess.WHITE)
        assert decoded.has_kingside_castling_rights(chess.BLACK) == board.has_kingside_castling_rights(chess.BLACK)
        assert decoded.has_queenside_castling_rights(chess.BLACK) == board.has_queenside_castling_rights(chess.BLACK)

    def test_complex_tactical_position_round_trip(self):
        # Tactical position with castling rights and en passant
        fen = "r1b1k2r/pp1p1ppp/2n1pn2/q1b5/2B1P3/2N2N2/PPP2PPP/R1BQK2R w KQkq - 4 7"
        board = chess.Board(fen)
        tensor = encode_board(board)

        decoded = decode_board(tensor, side_to_move=board.turn)
        assert decoded.piece_map() == board.piece_map()
        assert decoded.turn == board.turn
        assert decoded.castling_rights == board.castling_rights

    def test_en_passant_plane(self):
        # 1. e4 c5 2. e5 d5 -> White has legal en passant capture on d6
        board = chess.Board()
        board.push_san("e4")
        board.push_san("c5")
        board.push_san("e5")
        board.push_san("d5")

        assert board.has_legal_en_passant()
        tensor = encode_board(board)

        # Plane 16 should have exactly one 1.0 at d6
        assert np.sum(tensor[16]) == 1.0
        assert tensor[16, chess.square_rank(board.ep_square), chess.square_file(board.ep_square)] == 1.0


class TestRatingNormalization:
    def test_rating_round_trip(self):
        for elo in [1000, 1400, 1500, 1600, 2000, 2500]:
            norm = normalize_rating(elo)
            restored = denormalize_rating(norm)
            assert pytest.approx(restored, abs=1e-5) == elo

    def test_convention_values(self):
        # (rating - 1500) / 400
        assert normalize_rating(1500) == 0.0
        assert normalize_rating(1900) == 1.0
        assert normalize_rating(1100) == -1.0


class TestPreparePosition:
    def test_white_to_move(self):
        board = chess.Board()
        move = chess.Move(chess.E2, chess.E4)
        tensor, move_idx, norm_rating = prepare_position(board, move, 1500)

        assert tensor.shape == (NUM_BOARD_PLANES, 8, 8)
        assert move_idx == encode_move(move, board)
        assert norm_rating == 0.0

    def test_black_to_move_mirrored(self):
        board = chess.Board()
        board.push_san("e4")  # White played e4, Black to move
        black_move = chess.Move(chess.E7, chess.E5)

        tensor, move_idx, norm_rating = prepare_position(board, black_move, 1500)

        # In mirrored board, e7-e5 is mirrored to e2-e4
        expected_mirrored_move = chess.Move(chess.E2, chess.E4)
        assert move_idx == encode_move(expected_mirrored_move)
        assert norm_rating == 0.0
