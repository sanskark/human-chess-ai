"""Stage 3: Partition dataset by game into train/val/test splits (90/5/5).

Conventions (per PROJECT.md):
- Split BY GAME, never by position: 90% train / 5% val / 5% test.
- Shards partitioned into data/processed/{train,val,test}/
- Streaming and sharding: never load full dataset into memory.
"""

from dataclasses import dataclass, asdict
import hashlib
import json
import logging
from pathlib import Path
import random
import sys
from typing import Dict, List, Optional, Set, Tuple
import chess.pgn
import numpy as np

project_root = str(Path(__file__).resolve().parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.build_dataset import DatasetConfig, extract_positions_from_game, save_shard

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


@dataclass
class SplitConfig:
    """Configuration for game-level dataset splitting."""
    input_pgn_path: str = "data/filtered/filtered_1400_1600.pgn"
    output_dir: str = "data/processed"
    train_ratio: float = 0.90
    val_ratio: float = 0.05
    test_ratio: float = 0.05
    min_ply: int = 20
    min_clock_seconds: float = 30.0
    shard_size: int = 50_000
    max_games: Optional[int] = None
    random_seed: int = 42


def get_game_id(headers: chess.pgn.Headers) -> str:
    """Extract unique game ID from PGN headers.

    Design choice: Uses Lichess Site URL slug (e.g. PY89MeqV) for guaranteed
    uniqueness, falling back to players + date + time if absent.
    """
    site = headers.get("Site", "")
    if site and "/" in site:
        return site.rstrip("/").split("/")[-1]

    # Fallback unique signature
    white = headers.get("White", "unknown")
    black = headers.get("Black", "unknown")
    date = headers.get("UTCDate", headers.get("Date", "unknown"))
    time_str = headers.get("UTCTime", "unknown")
    return f"{white}_{black}_{date}_{time_str}"


def assign_game_split(
    game_id: str,
    seed: int = 42,
    train_ratio: float = 0.90,
    val_ratio: float = 0.05,
) -> str:
    """Deterministically assign a game_id to 'train', 'val', or 'test'.

    Design choice: Salted SHA-256 hash modulo 10,000 gives uniform, deterministic
    assignment without needing to store or coordinate IDs in RAM.
    """
    key = f"{seed}:{game_id}".encode("utf-8")
    hash_fraction = (int(hashlib.sha256(key).hexdigest(), 16) % 10000) / 10000.0

    if hash_fraction < train_ratio:
        return "train"
    elif hash_fraction < (train_ratio + val_ratio):
        return "val"
    return "test"


def build_split_dataset(config: SplitConfig) -> dict:
    """Stream games from PGN, route by game ID to train/val/test, and emit shards.

    Returns:
        Summary statistics with game counts and position counts per split.
    """
    random.seed(config.random_seed)
    logger.info("Starting split dataset build with config: %s", asdict(config))

    output_dir = Path(config.output_dir)
    splits = ["train", "val", "test"]
    split_dirs = {s: output_dir / s for s in splits}
    for s_dir in split_dirs.values():
        s_dir.mkdir(parents=True, exist_ok=True)

    # Shard buffers per split
    buffers: Dict[str, Dict[str, list]] = {
        s: {"boards": [], "moves": [], "ratings": [], "clocks": []} for s in splits
    }
    shard_indices: Dict[str, int] = {s: 0 for s in splits}
    game_counts: Dict[str, int] = {s: 0 for s in splits}
    position_counts: Dict[str, int] = {s: 0 for s in splits}
    recorded_game_ids: Dict[str, Set[str]] = {s: set() for s in splits}

    dataset_cfg = DatasetConfig(
        input_pgn_path=config.input_pgn_path,
        output_dir=config.output_dir,
        min_ply=config.min_ply,
        min_clock_seconds=config.min_clock_seconds,
        shard_size=config.shard_size,
        random_seed=config.random_seed,
    )

    total_games = 0

    with open(config.input_pgn_path, "r", encoding="utf-8", errors="replace") as pgn_file:
        while True:
            if config.max_games is not None and total_games >= config.max_games:
                break

            game = chess.pgn.read_game(pgn_file)
            if game is None:
                break

            total_games += 1
            game_id = get_game_id(game.headers)
            split = assign_game_split(
                game_id,
                seed=config.random_seed,
                train_ratio=config.train_ratio,
                val_ratio=config.val_ratio,
            )

            game_counts[split] += 1
            recorded_game_ids[split].add(game_id)

            buf = buffers[split]
            for tensor_u8, move_idx, norm_rating, clock_val in extract_positions_from_game(game, dataset_cfg):
                buf["boards"].append(tensor_u8)
                buf["moves"].append(move_idx)
                buf["ratings"].append(norm_rating)
                buf["clocks"].append(clock_val)
                position_counts[split] += 1

                if len(buf["moves"]) >= config.shard_size:
                    save_shard(
                        split_dirs[split],
                        shard_indices[split],
                        buf["boards"],
                        buf["moves"],
                        buf["ratings"],
                        buf["clocks"],
                    )
                    shard_indices[split] += 1
                    buf["boards"].clear()
                    buf["moves"].clear()
                    buf["ratings"].clear()
                    buf["clocks"].clear()

            if total_games % 10_000 == 0:
                logger.info(
                    "Processed %d games | train: %d pos, val: %d pos, test: %d pos",
                    total_games,
                    position_counts["train"],
                    position_counts["val"],
                    position_counts["test"],
                )

    # Flush remaining positions in all split buffers
    for split in splits:
        buf = buffers[split]
        if buf["moves"]:
            save_shard(
                split_dirs[split],
                shard_indices[split],
                buf["boards"],
                buf["moves"],
                buf["ratings"],
                buf["clocks"],
            )
            shard_indices[split] += 1

    # Stage 3 Check: Verify zero overlap across game ID sets
    train_val_overlap = recorded_game_ids["train"] & recorded_game_ids["val"]
    train_test_overlap = recorded_game_ids["train"] & recorded_game_ids["test"]
    val_test_overlap = recorded_game_ids["val"] & recorded_game_ids["test"]

    assert len(train_val_overlap) == 0, f"Leak: {len(train_val_overlap)} games in train & val!"
    assert len(train_test_overlap) == 0, f"Leak: {len(train_test_overlap)} games in train & test!"
    assert len(val_test_overlap) == 0, f"Leak: {len(val_test_overlap)} games in val & test!"
    logger.info("CHECK PASSED: Zero game ID overlap across splits!")

    stats = {
        "total_games": total_games,
        "split_games": game_counts,
        "split_positions": position_counts,
        "split_shards": shard_indices,
        "overlap_check": "PASSED (0 leaks)",
    }

    # Save summary metadata file
    meta_path = output_dir / "split_stats.json"
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2)

    logger.info("Splits completed. Summary saved to %s:\n%s", meta_path, json.dumps(stats, indent=2))
    return stats


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Split chess dataset by game into train/val/test.")
    parser.add_argument("--input", default="data/filtered/filtered_1400_1600.pgn", help="Path to filtered PGN")
    parser.add_argument("--output-dir", default="data/processed", help="Directory for output split folders")
    parser.add_argument("--train-ratio", type=float, default=0.90, help="Train ratio (default: 0.90)")
    parser.add_argument("--val-ratio", type=float, default=0.05, help="Val ratio (default: 0.05)")
    parser.add_argument("--shard-size", type=int, default=50_000, help="Positions per shard")
    parser.add_argument("--max-games", type=int, default=None, help="Optional max games to process")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")

    args = parser.parse_args()
    cfg = SplitConfig(
        input_pgn_path=args.input,
        output_dir=args.output_dir,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        shard_size=args.shard_size,
        max_games=args.max_games,
        random_seed=args.seed,
    )
    build_split_dataset(cfg)
