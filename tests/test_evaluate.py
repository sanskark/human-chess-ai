"""Unit tests for Stage 4: Evaluation and Baselines."""

from pathlib import Path
import chess
import numpy as np
import pytest

from src.encoding import encode_board, encode_move
from src.evaluate import (
    evaluate_random_baseline,
    find_stockfish,
    get_legal_move_indices,
    stream_test_positions,
)


class TestEvaluateHelpers:
    def test_get_legal_move_indices(self):
        board = chess.Board()
        legal_indices = get_legal_move_indices(board)
        # Starting position has exactly 20 legal moves
        assert len(legal_indices) == 20
        for idx in legal_indices:
            assert 0 <= idx < 4168

    def test_find_stockfish_detection(self):
        # find_stockfish should gracefully return path or None
        sf = find_stockfish("non_existent_engine.exe")
        # Should check fallback or return None
        assert sf is None or Path(sf).is_file()


class TestStreamAndRandomBaseline:
    @pytest.fixture
    def synthetic_test_shard(self, tmp_path: Path):
        test_dir = tmp_path / "test"
        test_dir.mkdir(parents=True)

        boards = []
        moves = []
        ratings = []
        clocks = []

        board = chess.Board()
        for move in list(board.legal_moves)[:5]:
            tensor = encode_board(board).astype(np.uint8)
            move_idx = encode_move(move, board)

            boards.append(tensor)
            moves.append(move_idx)
            ratings.append(0.0)
            clocks.append(600.0)

        np.savez_compressed(
            test_dir / "shard_00000.npz",
            boards=np.stack(boards, axis=0),
            moves=np.array(moves, dtype=np.int16),
            ratings=np.array(ratings, dtype=np.float32),
            clocks=np.array(clocks, dtype=np.float32),
        )
        return test_dir

    def test_stream_test_positions(self, synthetic_test_shard: Path):
        positions = list(stream_test_positions(synthetic_test_shard, max_positions=3))
        assert len(positions) == 3

        board, move_idx, rating, clock = positions[0]
        assert isinstance(board, chess.Board)
        assert 0 <= move_idx < 4168
        assert rating == 0.0
        assert clock == 600.0

    def test_evaluate_random_baseline(self, synthetic_test_shard: Path):
        results = evaluate_random_baseline(str(synthetic_test_shard), num_positions=5, seed=42)
        assert results["num_evaluated"] == 5
        assert 0.0 <= results["top1_accuracy"] <= 1.0
        assert "top1_pct" in results

    def test_evaluate_trained_model(self, synthetic_test_shard: Path, tmp_path: Path):
        from src.evaluate import evaluate_trained_model
        from src.model import ChessResNet, ModelConfig
        import torch

        model_cfg = ModelConfig(channels=16, num_res_blocks=1)
        model = ChessResNet(model_cfg)
        ckpt_path = tmp_path / "test_model.pt"
        torch.save({
            "model_state_dict": model.state_dict(),
            "config": {"channels": 16, "num_res_blocks": 1},
        }, ckpt_path)

        res = evaluate_trained_model(
            model_path=str(ckpt_path),
            test_dir=str(synthetic_test_shard),
            num_positions=3,
            device_str="cpu",
        )
        assert res["num_evaluated"] == 3
        assert 0.0 <= res["top1_accuracy"] <= 1.0
        assert 0.0 <= res["top3_accuracy"] <= 1.0
