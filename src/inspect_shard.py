"""Inspect a decoded example from a dataset shard for Stage 2 CHECK."""

import sys
from pathlib import Path

project_root = str(Path(__file__).resolve().parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

import chess
from src.build_dataset import inspect_shard_example
from src.encoding import denormalize_rating


def main():
    shard_path = Path("data/processed/shard_00000.npz")
    if not shard_path.exists():
        print(f"Shard not found: {shard_path}")
        return

    example = inspect_shard_example(shard_path, index=0)
    print("=== Stage 2 CHECK: Decoded Shard Example (Index 0) ===")
    print(f"Decoded FEN:       {example['fen']}")
    print(f"Decoded Move (UCI): {example['move']}")
    print(f"Decoded Move (SAN): {example['move_san']}")
    print(f"Move is legal:     {example['is_legal']}")
    print(f"Normalized rating: {example['rating_norm']:.4f} (Original Elo: {denormalize_rating(example['rating_norm']):.0f})")
    print(f"Clock remaining:   {example['clock_seconds']:.1f}s ({example['clock_seconds'] / 60:.1f} minutes)")

    board = chess.Board(example['fen'])
    print("\nBoard state (White to move, my pieces at bottom):")
    print(board)


if __name__ == "__main__":
    main()
