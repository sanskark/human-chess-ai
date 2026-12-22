"""Unit tests for Option 3: Rating Persona Benchmarking."""

from pathlib import Path
import pytest

from src.benchmark_personas import benchmark_rating_personas, format_persona_table


class TestRatingPersonas:
    @pytest.fixture
    def model_available(self):
        ckpt_path = Path("checkpoints/best_model.pt")
        if not ckpt_path.is_file():
            pytest.skip("Model checkpoint not found.")
        return str(ckpt_path)

    def test_benchmark_multiple_ratings(self, model_available):
        fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
        res = benchmark_rating_personas(fen, ratings=[1200, 1500, 1800], model_path=model_available, top_k=3)

        assert 1200 in res
        assert 1500 in res
        assert 1800 in res
        assert len(res[1500]) == 3
        assert res[1500][0]["rank"] == 1

    def test_format_persona_table(self, model_available):
        fen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
        res = benchmark_rating_personas(fen, ratings=[1200, 1600], model_path=model_available, top_k=2)
        table = format_persona_table(fen, res)
        assert "MULTI-RATING PERSONA COMPARISON" in table
        assert "1200 Elo" in table
        assert "1600 Elo" in table
