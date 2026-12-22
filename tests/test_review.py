"""Unit tests for Option 2: Psychological Game Reviewer."""

from pathlib import Path
import pytest

from src.review import GameReviewer, format_review_terminal

SAMPLE_SHORT_PGN = """[Event "Casual Game"]
[White "Morphy"]
[Black "Duke"]
[Result "1-0"]

1. e4 e5 2. Nf3 d6 3. d4 Bg4 4. dxe5 Bxf3 1-0"""


class TestGameReviewer:
    @pytest.fixture
    def reviewer(self):
        ckpt_path = Path("checkpoints/best_model.pt")
        if not ckpt_path.is_file():
            pytest.skip("Model checkpoint not found.")
        return GameReviewer(model_path=str(ckpt_path), device_str="cpu")

    def test_review_short_game(self, reviewer):
        report = reviewer.review_game(SAMPLE_SHORT_PGN, rating=1500, depth=2)
        assert "summary" in report
        assert "moves" in report

        summary = report["summary"]
        assert summary["white_player"] == "Morphy"
        assert summary["black_player"] == "Duke"
        assert summary["total_moves"] == 8  # 4 moves x 2 = 8 plies

        # Move checks
        moves = report["moves"]
        assert len(moves) == 8
        first_move = moves[0]
        assert first_move["san"] == "e4"
        assert first_move["turn"] == "white"
        assert "human_prob" in first_move
        assert "classification" in first_move

    def test_invalid_pgn_raises_error(self, reviewer):
        with pytest.raises(ValueError):
            reviewer.review_game("not a valid pgn at all")

    def test_format_review_terminal(self, reviewer):
        report = reviewer.review_game(SAMPLE_SHORT_PGN, rating=1500, depth=2)
        text = format_review_terminal(report)
        assert "PSYCHOLOGICAL GAME REVIEW" in text
        assert "Morphy" in text
        assert "Move Breakdown" in text
