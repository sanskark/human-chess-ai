"""Stage 2: Build dataset of (board tensor, move index, rating, clock) shards.

Conventions (per PROJECT.md):
- Position filters: skip first 10 moves (20 plies); skip moves played with < 30s on clock.
- Streaming and sharding: never load full dataset into memory.
- Perspective mirroring: side to move is always White in encoded tensors.
"""

from dataclasses import dataclass, asdict
import logging
from pathlib import Path
import random
from typing import Iterator, List, Optional, Tuple
import chess
import chess.pgn
import numpy as np

import sys
from pathlib import Path

# Ensure project root is in sys.path when running script directly
project_root = str(Path(__file__).resolve().parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.encoding import (
    NUM_BOARD_PLANES,
    decode_board,
    decode_move,
    prepare_position,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


@dataclass
class DatasetConfig:
    """Configuration for building position shards from filtered PGN."""
    input_pgn_path: str
    output_dir: str
    min_ply: int = 20              # Skip first 10 moves (20 half-moves/plies)
    min_clock_seconds: float = 30.0 # Skip moves played with < 30s remaining
    shard_size: int = 50_000       # Positions per shard
    max_games: Optional[int] = None # Optional limit for debugging/testing
    random_seed: int = 42


def extract_positions_from_game(
    game: chess.pgn.Game,
    config: DatasetConfig,
) -> Iterator[Tuple[np.ndarray, int, float, float]]:
    """Yield (board_tensor_uint8, move_index, norm_rating, clock_seconds) for valid positions.

    Design choice: Checks ply >= min_ply and clock >= 30s before encoding to skip
    opening book moves and low-time blunder scrambles.
    """
    try:
        white_elo = int(game.headers.get("WhiteElo", "1500"))
        black_elo = int(game.headers.get("BlackElo", "1500"))
    except ValueError:
        return

    board = game.board()
    ply = 0

    for node in game.mainline():
        move = node.move
        clock = node.clock()

        # Position filters
        is_opening = ply < config.min_ply
        is_time_trouble = clock is not None and clock < config.min_clock_seconds

        if not is_opening and not is_time_trouble:
            player_elo = white_elo if board.turn == chess.WHITE else black_elo
            tensor, move_idx, norm_rating = prepare_position(board, move, player_elo)

            # Store board as uint8 (0 or 1) to save 75% disk and RAM
            tensor_uint8 = tensor.astype(np.uint8)
            clock_val = float(clock) if clock is not None else -1.0

            yield tensor_uint8, move_idx, norm_rating, clock_val

        board.push(move)
        ply += 1


def save_shard(
    output_dir: Path,
    shard_idx: int,
    boards: List[np.ndarray],
    moves: List[int],
    ratings: List[float],
    clocks: List[float],
) -> Path:
    """Save a shard of collected positions to disk as a compressed .npz archive.

    Design choice: np.savez_compressed keeps disk usage minimal while loading
    fast without needing complex external databases.
    """
    shard_path = output_dir / f"shard_{shard_idx:05d}.npz"
    np.savez_compressed(
        shard_path,
        boards=np.stack(boards, axis=0),        # (N, 18, 8, 8) uint8
        moves=np.array(moves, dtype=np.int16),   # (N,) int16
        ratings=np.array(ratings, dtype=np.float32),  # (N,) float32
        clocks=np.array(clocks, dtype=np.float32),    # (N,) float32
    )
    logger.info("Saved shard %s (%d positions)", shard_path.name, len(moves))
    return shard_path


def build_dataset(config: DatasetConfig) -> dict:
    """Stream games from PGN file and emit position shards.

    Returns:
        Summary statistics dictionary.
    """
    random.seed(config.random_seed)
    logger.info("Starting dataset build with config: %s", asdict(config))

    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    boards_buf: List[np.ndarray] = []
    moves_buf: List[int] = []
    ratings_buf: List[float] = []
    clocks_buf: List[float] = []

    total_games = 0
    total_positions = 0
    shard_idx = 0

    with open(config.input_pgn_path, "r", encoding="utf-8", errors="replace") as pgn_file:
        while True:
            if config.max_games is not None and total_games >= config.max_games:
                break

            game = chess.pgn.read_game(pgn_file)
            if game is None:
                break

            total_games += 1

            for tensor_u8, move_idx, norm_rating, clock_val in extract_positions_from_game(game, config):
                boards_buf.append(tensor_u8)
                moves_buf.append(move_idx)
                ratings_buf.append(norm_rating)
                clocks_buf.append(clock_val)
                total_positions += 1

                if len(moves_buf) >= config.shard_size:
                    save_shard(output_dir, shard_idx, boards_buf, moves_buf, ratings_buf, clocks_buf)
                    shard_idx += 1
                    boards_buf.clear()
                    moves_buf.clear()
                    ratings_buf.clear()
                    clocks_buf.clear()

            if total_games % 10_000 == 0:
                logger.info(
                    "Processed %d games, collected %d positions in %d shards",
                    total_games,
                    total_positions,
                    shard_idx,
                )

    # Save any remaining positions in the buffer
    if moves_buf:
        save_shard(output_dir, shard_idx, boards_buf, moves_buf, ratings_buf, clocks_buf)
        shard_idx += 1

    stats = {
        "total_games": total_games,
        "total_positions": total_positions,
        "num_shards": shard_idx,
        "output_dir": str(output_dir),
    }
    logger.info("Dataset build completed. Summary: %s", stats)
    return stats


def inspect_shard_example(shard_path: str | Path, index: int = 0) -> dict:
    """Helper for Stage 2 CHECK: decode one example from shard and return details."""
    data = np.load(shard_path)
    board_tensor = data["boards"][index].astype(np.float32)
    move_idx = int(data["moves"][index])
    rating = float(data["ratings"][index])
    clock = float(data["clocks"][index])

    decoded_board = decode_board(board_tensor, side_to_move=chess.WHITE)
    decoded_move = decode_move(move_idx, decoded_board)

    return {
        "index": index,
        "fen": decoded_board.fen(),
        "move": decoded_move.uci(),
        "move_san": decoded_board.san(decoded_move) if decoded_board.is_legal(decoded_move) else "ILLEGAL",
        "is_legal": decoded_board.is_legal(decoded_move),
        "rating_norm": rating,
        "clock_seconds": clock,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Build position shards from filtered chess games.")
    parser.add_argument("--input", default="data/filtered/filtered_1400_1600.pgn", help="Path to filtered PGN")
    parser.add_argument("--output-dir", default="data/processed", help="Directory for output .npz shards")
    parser.add_argument("--min-ply", type=int, default=20, help="Minimum ply to include (20 = skip first 10 moves)")
    parser.add_argument("--min-clock", type=float, default=30.0, help="Minimum clock time in seconds")
    parser.add_argument("--shard-size", type=int, default=50_000, help="Positions per shard")
    parser.add_argument("--max-games", type=int, default=None, help="Optional maximum games to process")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")

    args = parser.parse_args()
    cfg = DatasetConfig(
        input_pgn_path=args.input,
        output_dir=args.output_dir,
        min_ply=args.min_ply,
        min_clock_seconds=args.min_clock,
        shard_size=args.shard_size,
        max_games=args.max_games,
        random_seed=args.seed,
    )
    build_dataset(cfg)
