"""Option 3: Multi-Rating Persona Benchmark.

Demonstrates how move probabilities and tactical choices shift across
different human Elo ratings (e.g. 1100 vs 1500 vs 1900).
"""

from pathlib import Path
import sys
from typing import Dict, List
import chess
import numpy as np

project_root = str(Path(__file__).resolve().parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.predict import ChessPredictor, DEFAULT_MODEL_PATH


def benchmark_rating_personas(
    fen: str,
    ratings: List[int] = [1100, 1500, 1900],
    model_path: str = DEFAULT_MODEL_PATH,
    top_k: int = 3,
) -> Dict:
    """Compare move predictions across different player Elo ratings for the same position."""
    predictor = ChessPredictor(model_path=model_path, device_str="auto")
    board = chess.Board(fen)

    results = {}
    for r in ratings:
        preds = predictor.predict(board, rating=r, top_k=top_k)
        results[r] = preds

    return results


def format_persona_table(fen: str, benchmark_results: Dict) -> str:
    """Format multi-rating comparison as a clean table."""
    board = chess.Board(fen)
    lines = [
        "=" * 65,
        "MULTI-RATING PERSONA COMPARISON",
        f"FEN: {fen}",
        "-" * 65,
        f"{'Rating':<12} {'Rank 1 Move':<18} {'Rank 2 Move':<18} {'Rank 3 Move':<18}",
        "-" * 65,
    ]

    for rating, preds in benchmark_results.items():
        move_strs = []
        for p in preds[:3]:
            move_strs.append(f"{p['san']} ({p['pct']})")
        while len(move_strs) < 3:
            move_strs.append("N/A")

        lines.append(f"{rating} Elo{'':<4} {move_strs[0]:<18} {move_strs[1]:<18} {move_strs[2]:<18}")

    lines.append("=" * 65)
    return "\n".join(lines)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Benchmark multi-rating persona sensitivity.")
    parser.add_argument(
        "--fen",
        default="r1bqk2r/ppppbppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
        help="Board FEN to test",
    )
    parser.add_argument("--ratings", nargs="+", type=int, default=[1100, 1500, 1900], help="Elo ratings to compare")

    args = parser.parse_args()
    res = benchmark_rating_personas(args.fen, ratings=args.ratings)
    print("\n" + format_persona_table(args.fen, res) + "\n")
