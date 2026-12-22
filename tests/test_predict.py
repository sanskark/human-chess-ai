"""Unit tests for Stage 6: Inference and Predictor."""

from pathlib import Path
import chess
import numpy as np
import pytest
import torch

from src.evaluate import stream_test_positions
from src.predict import ChessPredictor, format_predictions_table, predict_moves


class TestChessPredictor:
    @pytest.fixture
    def predictor(self):
        ckpt_path = Path("checkpoints/best_model.pt")
        if not ckpt_path.is_file():
            pytest.skip("Model checkpoint not found. Run Stage 5 training first.")
        return ChessPredictor(model_path=str(ckpt_path), device_str="cpu")

    def test_starting_position_predictions(self, predictor):
        board = chess.Board()
        preds = predictor.predict(board, rating=1500, top_k=5)

        assert len(preds) == 5
        # Verify ranks
        for i, p in enumerate(preds, start=1):
            assert p["rank"] == i
            move = chess.Move.from_uci(p["uci"])
            # All predicted moves must be strictly legal
            assert board.is_legal(move)
            assert 0.0 < p["probability"] <= 1.0

        # Probabilities must be descending
        for i in range(len(preds) - 1):
            assert preds[i]["probability"] >= preds[i + 1]["probability"]

    def test_black_to_move_legality(self, predictor):
        # 1. e4 (Black to move)
        board = chess.Board()
        board.push_san("e4")
        assert board.turn == chess.BLACK

        preds = predictor.predict(board, rating=1500, top_k=5)
        assert len(preds) == 5
        for p in preds:
            move = chess.Move.from_uci(p["uci"])
            # Inverted perspective moves must be legal for Black
            assert board.is_legal(move)

    def test_probabilities_sum_to_one(self, predictor):
        # When evaluating all legal moves, sum must equal 1.0
        board = chess.Board()
        num_legal = len(list(board.legal_moves))
        all_preds = predictor.predict(board, rating=1500, top_k=num_legal)
        total_prob = sum(p["probability"] for p in all_preds)
        assert pytest.approx(total_prob, abs=1e-4) == 1.0

    def test_checkmate_returns_empty(self, predictor):
        # Fool's mate: 1. f3 e5 2. g4 Qh4#
        board = chess.Board("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3")
        assert board.is_checkmate()
        preds = predictor.predict(board, rating=1500, top_k=5)
        assert preds == []

    def test_format_predictions_table(self):
        sample_preds = [
            {"rank": 1, "uci": "e2e4", "san": "e4", "probability": 0.42, "pct": "42.00%"},
            {"rank": 2, "uci": "d2d4", "san": "d4", "probability": 0.35, "pct": "35.00%"},
        ]
        table = format_predictions_table(sample_preds)
        assert "| Rank | Move (SAN) | UCI |" in table
        assert "e2e4" in table
        assert "42.00%" in table


class TestPredictMatchesEvaluate:
    def test_stage_6_check_predict_matches_evaluate(self):
        """Stage 6 CHECK: accuracy via predict.py matches evaluate.py.

        Verifies that predict.py produces the exact same top-1 prediction as evaluate.py
        for every position, ensuring zero discrepancy between training/eval and inference.
        """
        ckpt_path = Path("checkpoints/best_model.pt")
        test_dir = Path("data/processed/test")
        if not ckpt_path.is_file() or not test_dir.is_dir():
            pytest.skip("Checkpoint or test data not available.")

        from src.encoding import encode_board, encode_move, NUM_MOVE_CLASSES
        from src.evaluate import get_legal_move_indices

        predictor = ChessPredictor(model_path=str(ckpt_path), device_str="cpu")

        # Check exact 1:1 prediction agreement across 100 test positions
        num_test = 100
        for board, target_idx, rating, _ in stream_test_positions(test_dir, max_positions=num_test):
            # 1. Prediction via predict.py API
            preds = predictor.predict(board, rating=rating, top_k=1)
            assert len(preds) == 1
            pred_move = chess.Move.from_uci(preds[0]["uci"])
            pred_idx = encode_move(pred_move, board)

            # 2. Prediction via evaluate.py pipeline
            tensor = encode_board(board)
            boards_t = torch.from_numpy(tensor).unsqueeze(0)
            ratings_t = torch.tensor([rating], dtype=torch.float32)
            with torch.no_grad():
                logits = predictor.model(boards_t, ratings_t).squeeze(0).numpy()

            legal_indices = get_legal_move_indices(board)
            masked_logits = np.full(NUM_MOVE_CLASSES, -np.inf)
            for idx in legal_indices:
                masked_logits[idx] = logits[idx]
            eval_top1_idx = int(np.argmax(masked_logits))

            # Strictly assert 100% prediction identity
            assert pred_idx == eval_top1_idx
