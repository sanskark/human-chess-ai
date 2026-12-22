"""Tests for Stage 1: Game filtering."""

import io
from pathlib import Path
import chess.pgn
import pytest

from src.filter_games import (
    FilterConfig,
    filter_games,
    game_has_clock_comments,
    game_headers_match,
    parse_time_control,
)


class TestParseTimeControl:
    def test_standard_with_increment(self):
        assert parse_time_control("180+2") == (180, 2)
        assert parse_time_control("300+0") == (300, 0)
        assert parse_time_control("60+1") == (60, 1)

    def test_standard_without_increment(self):
        assert parse_time_control("600") == (600, 0)
        assert parse_time_control("180") == (180, 0)

    def test_invalid_or_untimed(self):
        assert parse_time_control("-") is None
        assert parse_time_control("?") is None
        assert parse_time_control("") is None
        assert parse_time_control(None) is None
        assert parse_time_control("invalid") is None
        assert parse_time_control("abc+def") is None


class TestGameHeadersMatch:
    @pytest.fixture
    def default_config(self):
        return FilterConfig(
            input_path="dummy.pgn",
            output_path="dummy_out.pgn",
            min_elo=1400,
            max_elo=1600,
            min_base_time=180,
            target_games=10,
        )

    def test_matching_game(self, default_config):
        headers = chess.pgn.Headers({
            "WhiteElo": "1500",
            "BlackElo": "1550",
            "TimeControl": "180+2",
        })
        assert game_headers_match(headers, default_config) is True

    def test_boundary_elo(self, default_config):
        headers = chess.pgn.Headers({
            "WhiteElo": "1400",
            "BlackElo": "1600",
            "TimeControl": "300+0",
        })
        assert game_headers_match(headers, default_config) is True

    def test_white_elo_too_low(self, default_config):
        headers = chess.pgn.Headers({
            "WhiteElo": "1399",
            "BlackElo": "1500",
            "TimeControl": "180+0",
        })
        assert game_headers_match(headers, default_config) is False

    def test_black_elo_too_high(self, default_config):
        headers = chess.pgn.Headers({
            "WhiteElo": "1500",
            "BlackElo": "1601",
            "TimeControl": "180+0",
        })
        assert game_headers_match(headers, default_config) is False

    def test_bullet_rejected(self, default_config):
        headers = chess.pgn.Headers({
            "WhiteElo": "1500",
            "BlackElo": "1500",
            "TimeControl": "60+0",
        })
        assert game_headers_match(headers, default_config) is False

    def test_missing_headers(self, default_config):
        headers = chess.pgn.Headers({"WhiteElo": "1500"})
        assert game_headers_match(headers, default_config) is False

    def test_allowed_events_filter(self):
        cfg = FilterConfig(
            input_path="dummy.pgn",
            output_path="dummy_out.pgn",
            min_base_time=600,
            allowed_events=("rapid", "classical"),
        )
        # Rapid game with 10 min (600s) -> Match
        h1 = chess.pgn.Headers({"WhiteElo": "1500", "BlackElo": "1500", "TimeControl": "600+0", "Event": "Rated Rapid game"})
        assert game_headers_match(h1, cfg) is True

        # Blitz game with 180s -> Rejected by min_base_time & allowed_events
        h2 = chess.pgn.Headers({"WhiteElo": "1500", "BlackElo": "1500", "TimeControl": "180+0", "Event": "Rated Blitz game"})
        assert game_headers_match(h2, cfg) is False

        # Classical game with 900s -> Match
        h3 = chess.pgn.Headers({"WhiteElo": "1500", "BlackElo": "1500", "TimeControl": "900+10", "Event": "Rated Classical game"})
        assert game_headers_match(h3, cfg) is True


class TestGameHasClockComments:
    def test_with_clock(self):
        pgn_text = """[Event "Test"]
[Site "Lichess"]
[Date "2023.01.01"]
[White "Player1"]
[Black "Player2"]
[Result "1-0"]

1. e4 { [%clk 0:03:00] } 1... e5 { [%clk 0:03:00] } 2. Nf3 { [%clk 0:02:58] } 1-0
"""
        game = chess.pgn.read_game(io.StringIO(pgn_text))
        assert game is not None
        assert game_has_clock_comments(game) is True

    def test_without_clock(self):
        pgn_text = """[Event "Test"]
[Site "Lichess"]
[Date "2023.01.01"]
[White "Player1"]
[Black "Player2"]
[Result "1-0"]

1. e4 { Good move } 1... e5 2. Nf3 1-0
"""
        game = chess.pgn.read_game(io.StringIO(pgn_text))
        assert game is not None
        assert game_has_clock_comments(game) is False


class TestFilterGamesEndToEnd:
    SAMPLE_PGN = """[Event "Game 1 Match"]
[Site "https://lichess.org/game1"]
[White "White1"]
[Black "Black1"]
[WhiteElo "1500"]
[BlackElo "1520"]
[TimeControl "180+2"]
[Result "1-0"]

1. e4 { [%clk 0:03:00] } 1... c5 { [%clk 0:03:00] } 2. Nf3 { [%clk 0:02:58] } 1-0

[Event "Game 2 Low Elo"]
[Site "https://lichess.org/game2"]
[White "White2"]
[Black "Black2"]
[WhiteElo "1200"]
[BlackElo "1500"]
[TimeControl "180+2"]
[Result "0-1"]

1. d4 { [%clk 0:03:00] } 1... d5 { [%clk 0:03:00] } 0-1

[Event "Game 3 Bullet"]
[Site "https://lichess.org/game3"]
[White "White3"]
[Black "Black3"]
[WhiteElo "1500"]
[BlackElo "1550"]
[TimeControl "60+0"]
[Result "1/2-1/2"]

1. e4 { [%clk 0:01:00] } 1... e5 { [%clk 0:01:00] } 1/2-1/2

[Event "Game 4 No Clock"]
[Site "https://lichess.org/game4"]
[White "White4"]
[Black "Black4"]
[WhiteElo "1500"]
[BlackElo "1550"]
[TimeControl "300+0"]
[Result "1-0"]

1. e4 e5 2. Nf3 Nc6 1-0

[Event "Game 5 Match"]
[Site "https://lichess.org/game5"]
[White "White5"]
[Black "Black5"]
[WhiteElo "1590"]
[BlackElo "1410"]
[TimeControl "600+0"]
[Result "0-1"]

1. e4 { [%clk 0:10:00] } 1... e5 { [%clk 0:10:00] } 0-1
"""

    def test_filter_pipeline(self, tmp_path: Path):
        input_file = tmp_path / "raw_sample.pgn"
        input_file.write_text(self.SAMPLE_PGN, encoding="utf-8")

        output_file = tmp_path / "filtered_sample.pgn"

        cfg = FilterConfig(
            input_path=str(input_file),
            output_path=str(output_file),
            min_elo=1400,
            max_elo=1600,
            min_base_time=180,
            target_games=10,
        )

        stats = filter_games(cfg)

        assert stats["total_scanned"] == 5
        # Games matching Elo and TimeControl: Game 1, Game 4, Game 5
        assert stats["header_matched"] == 3
        # Game 4 has no clocks, so only Game 1 and Game 5 should be saved
        assert stats["saved_games"] == 2

        # Verify output content
        with open(output_file, "r", encoding="utf-8") as fh:
            saved_game_1 = chess.pgn.read_game(fh)
            assert saved_game_1 is not None
            assert saved_game_1.headers["Event"] == "Game 1 Match"
            assert saved_game_1.headers["WhiteElo"] == "1500"
            first_node = list(saved_game_1.mainline())[0]
            assert first_node.clock() is not None

            saved_game_2 = chess.pgn.read_game(fh)
            assert saved_game_2 is not None
            assert saved_game_2.headers["Event"] == "Game 5 Match"
            assert saved_game_2.headers["WhiteElo"] == "1590"

            # No more games
            saved_game_3 = chess.pgn.read_game(fh)
            assert saved_game_3 is None

    def test_filter_pipeline_without_clock_requirement(self, tmp_path: Path):
        input_file = tmp_path / "raw_sample.pgn"
        input_file.write_text(self.SAMPLE_PGN, encoding="utf-8")

        output_file = tmp_path / "filtered_sample_no_clock.pgn"

        cfg = FilterConfig(
            input_path=str(input_file),
            output_path=str(output_file),
            min_elo=1400,
            max_elo=1600,
            min_base_time=180,
            target_games=10,
            require_clock=False,
        )

        stats = filter_games(cfg)
        # Without requiring clock, Game 1, Game 4, and Game 5 are all saved
        assert stats["saved_games"] == 3
