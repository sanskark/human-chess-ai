"""Unit tests for Option 4: Lichess Bot Connector."""

from pathlib import Path
import chess
import pytest

from src.lichess_bot import LichessBot


class TestLichessBot:
    @pytest.fixture
    def bot(self):
        ckpt_path = Path("checkpoints/best_model.pt")
        if not ckpt_path.is_file():
            pytest.skip("Model checkpoint not found.")
        return LichessBot(token="dummy_token_12345", model_path=str(ckpt_path), dry_run=True)

    def test_pick_best_move_is_legal(self, bot):
        board = chess.Board()
        move_uci = bot.pick_best_move(board)

        assert isinstance(move_uci, str)
        assert len(move_uci) in (4, 5)
        move = chess.Move.from_uci(move_uci)
        assert board.is_legal(move)

    def test_dry_run_api_request(self, bot):
        res = bot._api_request("bot/challenge/abc/accept", method="POST")
        assert res == {"status": "dry_run_ok"}
