"""Unit tests for Stage 3: Game-level splits."""

import io
from pathlib import Path
import chess.pgn
import pytest

from src.split_dataset import (
    SplitConfig,
    assign_game_split,
    build_split_dataset,
    get_game_id,
)


class TestGetGameId:
    def test_lichess_site_urls(self):
        h1 = chess.pgn.Headers({"Site": "https://lichess.org/game/PY89MeqV"})
        assert get_game_id(h1) == "PY89MeqV"

        h2 = chess.pgn.Headers({"Site": "https://lichess.org/Kd9zgB55"})
        assert get_game_id(h2) == "Kd9zgB55"

        h3 = chess.pgn.Headers({"Site": "https://lichess.org/game/abc12345/"})
        assert get_game_id(h3) == "abc12345"

    def test_fallback_signature(self):
        h = chess.pgn.Headers({
            "White": "PlayerA",
            "Black": "PlayerB",
            "UTCDate": "2026.11.01",
            "UTCTime": "12:00:00",
        })
        assert get_game_id(h) == "PlayerA_PlayerB_2026.11.01_12:00:00"


class TestAssignGameSplit:
    def test_deterministic_assignment(self):
        game_ids = ["game1", "game2", "game3", "PY89MeqV", "another_id"]
        for gid in game_ids:
            split1 = assign_game_split(gid, seed=42)
            split2 = assign_game_split(gid, seed=42)
            assert split1 == split2
            assert split1 in {"train", "val", "test"}

    def test_distribution_ratio(self):
        counts = {"train": 0, "val": 0, "test": 0}
        total = 2000
        for i in range(total):
            split = assign_game_split(f"game_{i}", seed=42)
            counts[split] += 1

        # Train should be approximately 90% (88% - 92%)
        assert 0.88 <= counts["train"] / total <= 0.92
        # Val should be approximately 5% (3.5% - 6.5%)
        assert 0.035 <= counts["val"] / total <= 0.065
        # Test should be approximately 5% (3.5% - 6.5%)
        assert 0.035 <= counts["test"] / total <= 0.065


class TestSplitDatasetNoOverlap:
    def test_zero_leakage_end_to_end(self, tmp_path: Path):
        # Generate synthetic PGN with 20 distinct games
        games_pgn_text = []
        for i in range(20):
            games_pgn_text.append(f"""[Event "Rated Rapid game"]
[Site "https://lichess.org/synthetic_{i:03d}"]
[White "White_{i}"]
[Black "Black_{i}"]
[WhiteElo "1500"]
[BlackElo "1500"]
[TimeControl "600+0"]
[Result "1-0"]

1. e4 {{ [%clk 0:10:00] }} 1... e5 {{ [%clk 0:10:00] }} 2. Nf3 {{ [%clk 0:09:55] }} 2... Nc6 {{ [%clk 0:09:55] }}
3. Bc4 {{ [%clk 0:09:50] }} 3... Bc5 {{ [%clk 0:09:50] }} 4. c3 {{ [%clk 0:09:45] }} 4... Nf6 {{ [%clk 0:09:45] }}
5. d3 {{ [%clk 0:09:40] }} 5... d6 {{ [%clk 0:09:40] }} 6. O-O {{ [%clk 0:09:35] }} 6... O-O {{ [%clk 0:09:35] }}
7. h3 {{ [%clk 0:09:30] }} 7... h6 {{ [%clk 0:09:30] }} 8. Re1 {{ [%clk 0:09:25] }} 8... a6 {{ [%clk 0:09:25] }}
9. Nbd2 {{ [%clk 0:09:20] }} 9... Ba7 {{ [%clk 0:09:20] }} 10. Nf1 {{ [%clk 0:09:15] }} 10... Be6 {{ [%clk 0:09:15] }}
11. Bb3 {{ [%clk 0:09:10] }} 11... Qd7 {{ [%clk 0:09:05] }} 12. Ng3 {{ [%clk 0:09:00] }} 12... Rad8 {{ [%clk 0:08:55] }} 1-0
""")
        pgn_content = "\n\n".join(games_pgn_text)
        input_file = tmp_path / "synthetic_games.pgn"
        input_file.write_text(pgn_content, encoding="utf-8")

        output_dir = tmp_path / "processed_splits"

        cfg = SplitConfig(
            input_pgn_path=str(input_file),
            output_dir=str(output_dir),
            train_ratio=0.80,
            val_ratio=0.10,
            test_ratio=0.10,
            shard_size=10,
        )

        stats = build_split_dataset(cfg)
        assert stats["total_games"] == 20
        assert stats["overlap_check"] == "PASSED (0 leaks)"

        # Check that directories exist
        assert (output_dir / "train").exists()
        assert (output_dir / "val").exists()
        assert (output_dir / "test").exists()
        assert (output_dir / "split_stats.json").exists()
