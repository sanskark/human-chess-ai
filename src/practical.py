"""Stage 8: Best Practical Move Ranker.

Combines the human prediction model with Stockfish engine evaluations
to rank moves by expected psychological outcome against human opponents.

Formula:
  E[Eval(move)] = sum_j ( P_human(opponent_reply_j) * Stockfish_Eval(resulting_position_j) )
"""

from dataclasses import dataclass, asdict
import logging
from pathlib import Path
import shutil
import sys
from typing import Dict, List, Optional, Tuple, Union
import chess
import chess.engine
import numpy as np

project_root = str(Path(__file__).resolve().parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.evaluate import find_stockfish, DEFAULT_STOCKFISH_PATH, evaluate_board_heuristics
from src.predict import ChessPredictor, DEFAULT_MODEL_PATH

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


@dataclass
class PracticalMoveResult:
    rank: int
    move_san: str
    move_uci: str
    human_probability: float
    human_pct: str
    expected_eval_cp: float
    expected_win_pct: float
    static_eval_cp: float
    opponent_replies: List[Dict]


class PracticalMoveRanker:
    """Ranks candidate moves by expected practical outcome against human opponents."""

    def __init__(
        self,
        model_path: str = DEFAULT_MODEL_PATH,
        stockfish_path: Optional[str] = None,
        device_str: str = "auto",
        predictor: Optional[ChessPredictor] = None,
    ):
        if predictor is not None:
            self.predictor = predictor
        else:
            self.predictor = ChessPredictor(model_path=model_path, device_str=device_str)

        self.stockfish_path = find_stockfish(stockfish_path)
        if self.stockfish_path:
            logger.info("PracticalMoveRanker initialized with Stockfish: %s", self.stockfish_path)
        else:
            logger.info("PracticalMoveRanker initialized in pure-neural / heuristic mode (no Stockfish binary).")

    def _eval_position(
        self,
        engine: Optional[chess.engine.SimpleEngine],
        board: chess.Board,
        perspective: chess.Color,
        depth: int = 6,
    ) -> float:
        """Evaluate position from perspective's point of view in centipawns."""
        if board.is_checkmate():
            return 10000.0 if board.turn != perspective else -10000.0
        if board.is_game_over():
            return 0.0

        if engine is not None:
            try:
                info = engine.analyse(board, chess.engine.Limit(depth=depth))
                score = info["score"].pov(perspective)
                if score.is_mate():
                    mate_in = score.mate()
                    return 10000.0 if mate_in > 0 else -10000.0
                return float(score.score())
            except Exception:
                pass

        # Zero-overhead pure Python heuristic evaluation
        white_score = evaluate_board_heuristics(board)
        return white_score if perspective == chess.WHITE else -white_score

    @staticmethod
    def cp_to_win_prob(cp: float) -> float:
        """Convert centipawn evaluation to expected winning probability [0, 1]."""
        # Standard logistic conversion used by Lichess and modern engines
        return 1.0 / (1.0 + 10.0 ** (-cp / 400.0))

    def rank_moves(
        self,
        board_or_fen: Union[str, chess.Board],
        rating: float | int = 1500,
        top_candidates: int = 3,
        opponent_replies_count: int = 3,
        depth: int = 6,
    ) -> List[PracticalMoveResult]:
        """Rank candidate moves by expected practical outcome.

        Design choice: Samples human opponent replies weighted by human probability,
        calculating E[V] across real-world responses rather than minimax perfection.
        """
        if isinstance(board_or_fen, str):
            board = chess.Board(board_or_fen)
        else:
            board = board_or_fen.copy()

        if board.is_game_over():
            return []

        perspective = board.turn

        # 1. Get top candidate moves from human model
        candidate_predictions = self.predictor.predict(board, rating=rating, top_k=top_candidates)
        if not candidate_predictions:
            return []

        results = []
        engine = None
        if self.stockfish_path:
            try:
                engine = chess.engine.SimpleEngine.popen_uci(self.stockfish_path)
                engine.configure({"Threads": 1, "Hash": 16})
            except Exception:
                engine = None

        try:
            for cand in candidate_predictions:
                move = chess.Move.from_uci(cand["uci"])

                # Make the move to reach state S_i (opponent to move)
                test_board = board.copy()
                test_board.push(move)

                # Static engine evaluation right after our move
                static_eval = self._eval_position(engine, test_board, perspective, depth=depth)

                # Check if opponent is already checkmated
                if test_board.is_checkmate():
                    results.append(PracticalMoveResult(
                        rank=0,
                        move_san=cand["san"],
                        move_uci=cand["uci"],
                        human_probability=cand["probability"],
                        human_pct=cand["pct"],
                        expected_eval_cp=10000.0,
                        expected_win_pct=100.0,
                        static_eval_cp=10000.0,
                        opponent_replies=[],
                    ))
                    continue

                # 2. Sample opponent's most likely responses using human model
                opp_predictions = self.predictor.predict(
                    test_board,
                    rating=rating,
                    top_k=opponent_replies_count,
                )

                # Renormalize opponent probabilities across the top sampled replies
                total_opp_prob = sum(op["probability"] for op in opp_predictions)
                if total_opp_prob > 0:
                    for op in opp_predictions:
                        op["norm_prob"] = op["probability"] / total_opp_prob
                else:
                    for op in opp_predictions:
                        op["norm_prob"] = 1.0 / len(opp_predictions)

                # 3. Score each opponent reply and compute expectation
                weighted_eval = 0.0
                weighted_win_prob = 0.0
                evaluated_replies = []

                for op in opp_predictions:
                    opp_move = chess.Move.from_uci(op["uci"])
                    response_board = test_board.copy()
                    response_board.push(opp_move)

                    reply_eval = self._eval_position(engine, response_board, perspective, depth=depth)
                    reply_win_prob = self.cp_to_win_prob(reply_eval)

                    weighted_eval += op["norm_prob"] * reply_eval
                    weighted_win_prob += op["norm_prob"] * reply_win_prob

                    evaluated_replies.append({
                        "san": op["san"],
                        "uci": op["uci"],
                        "probability": op["probability"],
                        "pct": op["pct"],
                        "eval_cp": reply_eval,
                        "eval_str": f"{reply_eval / 100:+.2f}",
                    })

                results.append(PracticalMoveResult(
                    rank=0,
                    move_san=cand["san"],
                    move_uci=cand["uci"],
                    human_probability=cand["probability"],
                    human_pct=cand["pct"],
                    expected_eval_cp=round(weighted_eval, 1),
                    expected_win_pct=round(weighted_win_prob * 100.0, 1),
                    static_eval_cp=round(static_eval, 1),
                    opponent_replies=evaluated_replies,
                ))

        finally:
            if engine:
                try:
                    engine.quit()
                except Exception:
                    pass

        # 4. Rank by Expected Outcome (highest practical eval first)
        results.sort(key=lambda r: r.expected_eval_cp, reverse=True)
        for i, res in enumerate(results, start=1):
            res.rank = i

        return results


def rank_practical_moves(
    fen: str = chess.STARTING_FEN,
    rating: float = 1500.0,
    top_candidates: int = 3,
    opponent_replies: int = 3,
    depth: int = 6,
    model_path: str = DEFAULT_MODEL_PATH,
    stockfish_path: Optional[str] = None,
) -> List[PracticalMoveResult]:
    """Convenience functional wrapper."""
    ranker = PracticalMoveRanker(model_path=model_path, stockfish_path=stockfish_path)
    return ranker.rank_moves(
        board_or_fen=fen,
        rating=rating,
        top_candidates=top_candidates,
        opponent_replies_count=opponent_replies,
        depth=depth,
    )


def format_practical_table(results: List[PracticalMoveResult]) -> str:
    """Format practical move ranking as a detailed table."""
    lines = [
        "| Rank | Move | Human % | Expected Eval | Win Rate | Static Eval | Most Likely Opponent Reply |",
        "|:---:|:---:|:---:|:---:|:---:|:---:|:---|",
    ]
    for r in results:
        top_reply_str = "None"
        if r.opponent_replies:
            top_rep = r.opponent_replies[0]
            top_reply_str = f"**{top_rep['san']}** ({top_rep['pct']} → {top_rep['eval_str']})"

        eval_str = f"{r.expected_eval_cp / 100:+.2f}"
        static_str = f"{r.static_eval_cp / 100:+.2f}"
        lines.append(
            f"| {r.rank} | **{r.move_san}** (`{r.move_uci}`) | {r.human_pct} | **{eval_str}** | {r.expected_win_pct:.1f}% | {static_str} | {top_reply_str} |"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Rank best practical moves using human model + Stockfish.")
    parser.add_argument("--fen", default=chess.STARTING_FEN, help="Board position in FEN format")
    parser.add_argument("--rating", type=float, default=1500.0, help="Human rating level")
    parser.add_argument("--candidates", type=int, default=3, help="Number of candidate human moves to evaluate")
    parser.add_argument("--replies", type=int, default=3, help="Number of opponent replies to sample per move")
    parser.add_argument("--depth", type=int, default=6, help="Stockfish evaluation depth")
    parser.add_argument("--stockfish", default=None, help="Optional Stockfish path")

    args = parser.parse_args()

    board = chess.Board(args.fen)
    turn_str = "White" if board.turn == chess.WHITE else "Black"

    print("\n" + "=" * 65)
    print(f"PRACTICAL MOVE ANALYSIS: {turn_str} to move (Rating: {args.rating:.0f})")
    print(f"FEN: {args.fen}\n")
    print(board)
    print("\n" + "=" * 65)
    print("Ranking moves by Expected Practical Outcome against human opponents...\n")

    ranker = PracticalMoveRanker(stockfish_path=args.stockfish)
    practical_results = ranker.rank_moves(
        board,
        rating=args.rating,
        top_candidates=args.candidates,
        opponent_replies_count=args.replies,
        depth=args.depth,
    )

    print(format_practical_table(practical_results))
    print("=" * 65 + "\n")
