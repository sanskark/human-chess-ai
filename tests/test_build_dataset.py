"""Unit tests for Stage 2: Dataset building and sharding."""

import io
from pathlib import Path
import chess.pgn
import numpy as np
import pytest

from src.build_dataset import (
    DatasetConfig,
    build_dataset,
    extract_positions_from_game,
    inspect_shard_example,
    save_shard,
)


SAMPLE_PGN_WITH_CLOCKS = """[Event "Rated Rapid game"]
[Site "https://lichess.org/test1"]
[Date "2026.11.01"]
[White "Player1"]
[Black "Player2"]
[WhiteElo "1500"]
[BlackElo "1520"]
[TimeControl "600+0"]
[Result "1-0"]

1. e4 { [%clk 0:10:00] } 1... e5 { [%clk 0:10:00] } 2. Nf3 { [%clk 0:09:55] } 2... Nc6 { [%clk 0:09:55] }
3. Bc4 { [%clk 0:09:50] } 3... Bc5 { [%clk 0:09:50] } 4. c3 { [%clk 0:09:45] } 4... Nf6 { [%clk 0:09:45] }
5. d3 { [%clk 0:09:40] } 5... d6 { [%clk 0:09:40] } 6. O-O { [%clk 0:09:35] } 6... O-O { [%clk 0:09:35] }
7. h3 { [%clk 0:09:30] } 7... h6 { [%clk 0:09:30] } 8. Re1 { [%clk 0:09:25] } 8... a6 { [%clk 0:09:25] }
9. Nbd2 { [%clk 0:09:20] } 9... Ba7 { [%clk 0:09:20] } 10. Nf1 { [%clk 0:09:15] } 10... Be6 { [%clk 0:09:15] }
11. Bb3 { [%clk 0:09:10] } 11... Qd7 { [%clk 0:09:05] } 12. Ng3 { [%clk 0:09:00] } 12... Rad8 { [%clk 0:00:20] }
13. Nh4 { [%clk 0:00:15] } 13... d5 { [%clk 0:00:10] } 1-0
"""


class TestPositionFilters:
    def test_ply_and_clock_filtering(self):
        game = chess.pgn.read_game(io.StringIO(SAMPLE_PGN_WITH_CLOCKS))
        assert game is not None

        cfg = DatasetConfig(
            input_pgn_path="dummy.pgn",
            output_dir="dummy_out",
            min_ply=20,              # Skip plies 0 to 19 (moves 1-10)
            min_clock_seconds=30.0,  # Skip clocks < 30s
        )

        positions = list(extract_positions_from_game(game, cfg))

        # Move 11 White: ply 20, clock 0:09:10 (550s >= 30s) -> EMITTED
        # Move 11 Black: ply 21, clock 0:09:05 (545s >= 30s) -> EMITTED
        # Move 12 White: ply 22, clock 0:09:00 (540s >= 30s) -> EMITTED
        # Move 12 Black: ply 23, clock 0:00:20 (20s < 30s) -> SKIPPED (time trouble)
        # Move 13 White: ply 24, clock 0:00:15 (15s < 30s) -> SKIPPED (time trouble)
        # Move 13 Black: ply 25, clock 0:00:10 (10s < 30s) -> SKIPPED (time trouble)
        assert len(positions) == 3

        # Check tensor shapes
        tensor, move_idx, norm_rating, clock_val = positions[0]
        assert tensor.shape == (18, 8, 8)
        assert tensor.dtype == np.uint8
        assert 0 <= move_idx < 4168
        assert norm_rating == 0.0  # White rating is 1500 -> (1500 - 1500) / 400 = 0.0
        assert clock_val == 550.0  # 9 min 10 sec = 550s


class TestSaveAndInspectShard:
    def test_shard_save_and_inspect(self, tmp_path: Path):
        pgn_file = tmp_path / "test_games.pgn"
        pgn_file.write_text(SAMPLE_PGN_WITH_CLOCKS, encoding="utf-8")

        output_dir = tmp_path / "shards"

        cfg = DatasetConfig(
            input_pgn_path=str(pgn_file),
            output_dir=str(output_dir),
            min_ply=20,
            min_clock_seconds=30.0,
            shard_size=2,  # Small shard size to test multi-shard creation
        )

        stats = build_dataset(cfg)
        assert stats["total_positions"] == 3
        # With shard_size=2 and 3 positions, we should have 2 shards: shard_00000 (2 pos) and shard_00001 (1 pos)
        assert stats["num_shards"] == 2

        # Check that files exist on disk
        shard_0 = output_dir / "shard_00000.npz"
        shard_1 = output_dir / "shard_00001.npz"
        assert shard_0.exists()
        assert shard_1.exists()

        # Test inspect_shard_example (Stage 2 CHECK)
        example = inspect_shard_example(shard_0, index=0)
        assert example["is_legal"] is True
        assert example["move"] == "c4b3"
        assert example["move_san"] == "Bb3"
        assert example["clock_seconds"] == 550.0
