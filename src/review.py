"""Option 2: Psychological Game Reviewer & Blunder Analyzer.

Analyzes full chess games to evaluate move quality through both:
1. Pure objective engine evaluations (Centipawn loss, blunders, mistakes)
2. Psychological human likelihoods (Natural moves, Atypical moves, Missed Practical Traps)
"""

from dataclasses import dataclass, asdict
import io
import logging
from pathlib import Path
import sys
from typing import Dict, List, Optional, Union
import chess
import chess.engine
import chess.pgn

project_root = str(Path(__file__).resolve().parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.evaluate import find_stockfish, evaluate_board_heuristics
from src.predict import ChessPredictor, DEFAULT_MODEL_PATH

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


@dataclass
class MoveReview:
    ply: int
    turn: str                       # 'white' or 'black'
    move_num: int
    san: str
    uci: str
    fen_before: str
    fen_after: str
    human_prob: float              # Model probability of this move
    human_pct: str
    human_rank: int                # Rank among legal moves (1 = human top choice)
    engine_eval_before: float      # Centipawns from mover's perspective
    engine_eval_after: float       # Centipawns from mover's perspective
    eval_loss_cp: float            # Centipawn loss (0 = best, >0 = loss)
    classification: str            # 'best', 'natural', 'inaccuracy', 'mistake', 'blunder', 'atypical'
    classification_icon: str
    commentary: str
    best_human_move: str           # The #1 move most humans play in this spot
    best_engine_move: str          # The move Stockfish recommends


@dataclass
class GameReviewSummary:
    white_player: str
    black_player: str
    result: str
    total_moves: int
    white_human_match_pct: str     # How often White played the #1 human move
    black_human_match_pct: str
    white_avg_cp_loss: float
    black_avg_cp_loss: float
    white_blunders: int
    black_blunders: int
    white_mistakes: int
    black_mistakes: int
    white_inaccuracies: int
    black_inaccuracies: int
    psychological_traps_missed: int
    summary_verdict: str


class GameReviewer:
    """Analyzes complete chess games with human psychology and engine metrics."""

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
        logger.info("GameReviewer initialized. Stockfish available: %s", bool(self.stockfish_path))

    def _eval_board(self, engine: Optional[chess.engine.SimpleEngine], board: chess.Board, perspective: chess.Color, depth: int = 4) -> float:
        if board.is_checkmate():
            return 10000.0 if board.turn != perspective else -10000.0
        if board.is_game_over():
            return 0.0

        if engine:
            try:
                info = engine.analyse(board, chess.engine.Limit(depth=depth))
                score = info["score"].pov(perspective)
                if score.is_mate():
                    return 10000.0 if score.mate() > 0 else -10000.0
                return float(score.score())
            except Exception:
                pass

        # Zero-overhead pure Python heuristic evaluation
        white_score = evaluate_board_heuristics(board)
        return white_score if perspective == chess.WHITE else -white_score

    def review_game(
        self,
        pgn_input: Union[str, chess.pgn.Game],
        rating: float = 1500.0,
        depth: int = 4,
    ) -> Dict:
        """Run full psychological and engine review on a PGN game."""
        if isinstance(pgn_input, str):
            game = chess.pgn.read_game(io.StringIO(pgn_input.strip()))
            if not game or not list(game.mainline()):
                raise ValueError("Could not parse valid PGN with moves from input.")
        else:
            game = pgn_input

        headers = game.headers
        white_player = headers.get("White", "White Player")
        black_player = headers.get("Black", "Black Player")
        result = headers.get("Result", "*")

        engine = None
        if self.stockfish_path:
            try:
                engine = chess.engine.SimpleEngine.popen_uci(self.stockfish_path)
                engine.configure({"Threads": 1, "Hash": 16})
            except Exception as e:
                logger.warning("Could not launch Stockfish for review: %s", e)

        reviews: List[MoveReview] = []
        board = game.board()
        ply = 0

        # Stats accumulators
        white_top1_count = 0
        white_total_moves = 0
        black_top1_count = 0
        black_total_moves = 0

        white_cp_loss_sum = 0.0
        black_cp_loss_sum = 0.0
        white_blunders = 0
        black_blunders = 0
        white_mistakes = 0
        black_mistakes = 0
        white_inaccuracies = 0
        black_inaccuracies = 0
        missed_traps = 0

        try:
            for node in game.mainline():
                move = node.move
                mover_color = board.turn
                is_white = mover_color == chess.WHITE
                move_num = (ply // 2) + 1
                turn_str = "white" if is_white else "black"
                fen_before = board.fen()

                # 1. Model predictions before move
                preds = self.predictor.predict(board, rating=rating, top_k=5)
                played_san = board.san(move)
                played_uci = move.uci()

                # Find rank & probability of played move
                human_prob = 0.0
                human_rank = 99
                for p in preds:
                    if p["uci"] == played_uci:
                        human_prob = p["probability"]
                        human_rank = p["rank"]
                        break

                best_human_san = preds[0]["san"] if preds else "N/A"
                best_human_uci = preds[0]["uci"] if preds else "N/A"

                # 2. Engine evaluation
                eval_before = self._eval_board(engine, board, mover_color, depth=depth)
                best_engine_san = "N/A"
                if engine:
                    res = engine.play(board, chess.engine.Limit(depth=depth))
                    if res.move:
                        best_engine_san = board.san(res.move)

                # Make move
                board.push(move)
                fen_after = board.fen()
                eval_after = self._eval_board(engine, board, mover_color, depth=depth)

                # Centipawn loss (mover's perspective: negative delta is bad)
                delta_eval = eval_after - eval_before
                cp_loss = max(0.0, -delta_eval) if abs(delta_eval) < 9000 else 0.0

                if is_white:
                    white_total_moves += 1
                    if human_rank == 1:
                        white_top1_count += 1
                    white_cp_loss_sum += cp_loss
                else:
                    black_total_moves += 1
                    if human_rank == 1:
                        black_top1_count += 1
                    black_cp_loss_sum += cp_loss

                # 3. Psychological Move Classification
                classification = "normal"
                icon = "▫️"
                commentary = ""

                if cp_loss >= 300:
                    classification = "blunder"
                    icon = "🔴"
                    commentary = f"Tactical blunder (-{cp_loss / 100:.1f}). Stockfish preferred {best_engine_san}."
                    if is_white: white_blunders += 1
                    else: black_blunders += 1
                elif cp_loss >= 150:
                    classification = "mistake"
                    icon = "🟠"
                    commentary = f"Mistake (-{cp_loss / 100:.1f}). Lost advantage."
                    if is_white: white_mistakes += 1
                    else: black_mistakes += 1
                elif cp_loss >= 60:
                    classification = "inaccuracy"
                    icon = "🟡"
                    commentary = f"Inaccuracy (-{cp_loss / 100:.1f})."
                    if is_white: white_inaccuracies += 1
                    else: black_inaccuracies += 1
                elif human_rank == 1:
                    classification = "natural"
                    icon = "🟢"
                    commentary = f"Natural human choice ({human_prob * 100:.1f}% of Elo {rating:.0f}s play this)."
                elif human_prob < 0.03 and cp_loss < 50:
                    classification = "atypical"
                    icon = "✨"
                    commentary = "Unusual human move (<3% likelihood) but objectively solid!"
                else:
                    classification = "solid"
                    icon = "⚪"
                    commentary = "Solid developing move."

                reviews.append(MoveReview(
                    ply=ply,
                    turn=turn_str,
                    move_num=move_num,
                    san=played_san,
                    uci=played_uci,
                    fen_before=fen_before,
                    fen_after=fen_after,
                    human_prob=human_prob,
                    human_pct=f"{human_prob * 100:.1f}%",
                    human_rank=human_rank,
                    engine_eval_before=round(eval_before, 1),
                    engine_eval_after=round(eval_after, 1),
                    eval_loss_cp=round(cp_loss, 1),
                    classification=classification,
                    classification_icon=icon,
                    commentary=commentary,
                    best_human_move=best_human_san,
                    best_engine_move=best_engine_san,
                ))
                ply += 1

        finally:
            if engine:
                engine.quit()

        # Compute aggregate summary
        white_match_rate = (white_top1_count / white_total_moves * 100.0) if white_total_moves > 0 else 0.0
        black_match_rate = (black_top1_count / black_total_moves * 100.0) if black_total_moves > 0 else 0.0
        white_avg_loss = (white_cp_loss_sum / white_total_moves) if white_total_moves > 0 else 0.0
        black_avg_loss = (black_cp_loss_sum / black_total_moves) if black_total_moves > 0 else 0.0

        verdict = (
            f"White played with {white_match_rate:.1f}% human agreement (avg cp loss {white_avg_loss:.1f}). "
            f"Black played with {black_match_rate:.1f}% human agreement (avg cp loss {black_avg_loss:.1f})."
        )

        summary = GameReviewSummary(
            white_player=white_player,
            black_player=black_player,
            result=result,
            total_moves=len(reviews),
            white_human_match_pct=f"{white_match_rate:.1f}%",
            black_human_match_pct=f"{black_match_rate:.1f}%",
            white_avg_cp_loss=round(white_avg_loss, 1),
            black_avg_cp_loss=round(black_avg_loss, 1),
            white_blunders=white_blunders,
            black_blunders=black_blunders,
            white_mistakes=white_mistakes,
            black_mistakes=black_mistakes,
            white_inaccuracies=white_inaccuracies,
            black_inaccuracies=black_inaccuracies,
            psychological_traps_missed=missed_traps,
            summary_verdict=verdict,
        )

        return {
            "summary": asdict(summary),
            "moves": [asdict(m) for m in reviews],
        }


def format_review_terminal(review_data: Dict) -> str:
    """Format review report for CLI printing."""
    s = review_data["summary"]
    lines = [
        "=" * 65,
        f"PSYCHOLOGICAL GAME REVIEW: {s['white_player']} vs {s['black_player']} ({s['result']})",
        "=" * 65,
        f"White Human Agreement: {s['white_human_match_pct']} | Avg CP Loss: {s['white_avg_cp_loss']} | Blunders: {s['white_blunders']}",
        f"Black Human Agreement: {s['black_human_match_pct']} | Avg CP Loss: {s['black_avg_cp_loss']} | Blunders: {s['black_blunders']}",
        "-" * 65,
        "Move Breakdown:",
    ]

    for m in review_data["moves"][:20]:
        turn_prefix = f"{m['move_num']}." if m['turn'] == 'white' else f"{m['move_num']}..."
        lines.append(
            f"{turn_prefix:<6} {m['san']:<6} {m['classification_icon']} {m['classification'].upper():<10} "
            f"[Human: {m['human_pct']:>5} | #1: {m['best_human_move']}] {m['commentary']}"
        )
    if len(review_data["moves"]) > 20:
        lines.append(f"... and {len(review_data['moves']) - 20} more moves.")
    lines.append("=" * 65)
    return "\n".join(lines)


if __name__ == "__main__":
    import argparse

    SAMPLE_PGN = """[Event "Rated Blitz game"]
[Site "https://lichess.org/demo"]
[White "Player1"]
[Black "Player2"]
[Result "1-0"]

1. e4 e5 2. Nf3 Nc6 3. Bc4 Bc5 4. c3 Nf6 5. d3 d6 6. O-O O-O 7. h3 h6 8. Re1 a6 9. Nbd2 Ba7 10. Nf1 Be6 11. Bb3 Qd7 12. Ng3 Rad8 13. Nh4 d5 1-0"""

    parser = argparse.ArgumentParser(description="Psychological Chess Game Reviewer.")
    parser.add_argument("--pgn", default=None, help="Path to PGN file to review (default: sample blitz game)")
    parser.add_argument("--rating", type=float, default=1500.0, help="Human rating context")
    parser.add_argument("--depth", type=int, default=4, help="Stockfish evaluation depth")

    args = parser.parse_args()
    pgn_text = Path(args.pgn).read_text(encoding="utf-8") if args.pgn else SAMPLE_PGN

    reviewer = GameReviewer()
    report = reviewer.review_game(pgn_text, rating=args.rating, depth=args.depth)
    print("\n" + format_review_terminal(report) + "\n")
