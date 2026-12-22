"""Unit tests for Stage 8: Best Practical Move Ranker."""

from pathlib import Path
import chess
import pytest

from src.evaluate import find_stockfish
from src.practical import PracticalMoveRanker, PracticalMoveResult, format_practical_table


class TestPracticalMath:
    def test_cp_to_win_prob_conversion(self):
        # 0 centipawns is exact 50% equality
        assert pytest.approx(PracticalMoveRanker.cp_to_win_prob(0.0), abs=1e-5) == 0.5

        # Positive evaluation gives > 50% win probability
        p_plus_400 = PracticalMoveRanker.cp_to_win_prob(400.0)
        assert p_plus_400 > 0.90

        # Negative evaluation gives < 50% win probability
        p_minus_400 = PracticalMoveRanker.cp_to_win_prob(-400.0)
        assert p_minus_400 < 0.10

        # Complementarity
        assert pytest.approx(p_plus_400 + p_minus_400, abs=1e-5) == 1.0


class TestPracticalMoveRanker:
    @pytest.fixture
    def ranker(self):
        ckpt_path = Path("checkpoints/best_model.pt")
        sf_path = find_stockfish()
        if not ckpt_path.is_file():
            pytest.skip("Model checkpoint not found. Run training first.")
        if not sf_path:
            pytest.skip("Stockfish binary not found.")
        return PracticalMoveRanker(model_path=str(ckpt_path), stockfish_path=sf_path, device_str="cpu")

    def test_rank_starting_position(self, ranker):
        board = chess.Board()
        results = ranker.rank_moves(board, rating=1500, top_candidates=2, opponent_replies_count=2, depth=4)

        assert len(results) == 2
        for r in results:
            assert isinstance(r, PracticalMoveResult)
            assert 1 <= r.rank <= 2
            assert 0.0 <= r.expected_win_pct <= 100.0
            assert len(r.opponent_replies) == 2

        # Results should be sorted by expected eval descending
        assert results[0].expected_eval_cp >= results[1].expected_eval_cp

    def test_rank_heuristic_mode_without_stockfish(self):
        ckpt_path = Path("checkpoints/best_model.pt")
        if not ckpt_path.is_file():
            pytest.skip("Model checkpoint not found.")
        ranker_heuristic = PracticalMoveRanker(model_path=str(ckpt_path), stockfish_path=None, device_str="cpu")
        board = chess.Board()
        results = ranker_heuristic.rank_moves(board, rating=1500, top_candidates=2, opponent_replies_count=2)
        assert len(results) == 2
        assert isinstance(results[0], PracticalMoveResult)

    def test_format_practical_table(self):
        dummy_results = [
            PracticalMoveResult(
                rank=1,
                move_san="e4",
                move_uci="e2e4",
                human_probability=0.45,
                human_pct="45.0%",
                expected_eval_cp=35.0,
                expected_win_pct=55.0,
                static_eval_cp=20.0,
                opponent_replies=[{"san": "e5", "pct": "60.0%", "eval_str": "+0.30"}],
            )
        ]
        table = format_practical_table(dummy_results)
        assert "Rank" in table
        assert "e4" in table
        assert "+0.35" in table
