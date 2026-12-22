"""Stage 4: Evaluation harness and baseline benchmarks.

Baselines (per PROJECT.md):
- Random legal move top-1 accuracy on test set.
- Stockfish best move top-1 accuracy (human match rate at low depth).
- Top-1 and top-3 accuracy calculation with legal move masking.
"""

from dataclasses import dataclass, asdict
import logging
from pathlib import Path
import random
import shutil
import sys
from typing import Iterator, List, Optional, Tuple
import chess
import chess.engine
import numpy as np
from tqdm import tqdm

project_root = str(Path(__file__).resolve().parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.encoding import (
    NUM_MOVE_CLASSES,
    decode_board,
    decode_move,
    encode_board,
    encode_move,
)
from src.model import ChessResNet, ModelConfig
import torch

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_STOCKFISH_PATH = r"C:\Users\sansk\Downloads\stockfish-windows-x86-64-avx2\stockfish\stockfish-windows-x86-64-avx2.exe"


@dataclass
class EvalConfig:
    """Configuration for baseline evaluations."""
    test_dir: str = "data/processed/test"
    sample_size: int = 5_000         # Number of test positions to evaluate
    stockfish_path: Optional[str] = DEFAULT_STOCKFISH_PATH
    stockfish_depth: int = 4         # Low depth per PROJECT.md
    random_seed: int = 42


def find_stockfish(custom_path: Optional[str] = None) -> Optional[str]:
    """Find Stockfish executable from custom path, Linux/macOS paths, or PATH."""
    candidates = [
        custom_path,
        shutil.which("stockfish"),
        "/usr/games/stockfish",        # Debian/Ubuntu apt default location
        "/usr/bin/stockfish",          # Standard Linux location
        "/usr/local/bin/stockfish",    # Custom / compiled Linux location
        "/opt/homebrew/bin/stockfish", # macOS Homebrew location
        "/usr/local/games/stockfish",
        DEFAULT_STOCKFISH_PATH,
        "stockfish.exe",
        "stockfish",
    ]
    for c in candidates:
        if c:
            try:
                p = Path(c)
                if p.is_file():
                    return str(p.resolve())
            except Exception:
                continue
    return None


PIECE_VALUES = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 0,
}

CENTER_SQUARES = {chess.D4, chess.E4, chess.D5, chess.E5}
EXTENDED_CENTER = {
    chess.C3, chess.D3, chess.E3, chess.F3,
    chess.C4, chess.F4, chess.C5, chess.F5,
    chess.C6, chess.D6, chess.E6, chess.F6,
}


def evaluate_board_heuristics(board: chess.Board) -> float:
    """Fast, zero-overhead heuristic evaluation in centipawns from White's perspective.

    Includes material balance, central square control, mobility, and checkmate detection.
    """
    if board.is_checkmate():
        return -10000.0 if board.turn == chess.WHITE else 10000.0
    if board.is_game_over():
        return 0.0

    score = 0.0
    for sq, piece in board.piece_map().items():
        val = PIECE_VALUES.get(piece.piece_type, 0)
        if piece.piece_type in (chess.PAWN, chess.KNIGHT, chess.BISHOP):
            if sq in CENTER_SQUARES:
                val += 25
            elif sq in EXTENDED_CENTER:
                val += 10
        if piece.color == chess.WHITE:
            score += val
        else:
            score -= val

    legal_count = board.legal_moves.count()
    if board.turn == chess.WHITE:
        score += legal_count * 2.0
    else:
        score -= legal_count * 2.0

    return float(score)


def get_legal_move_indices(board: chess.Board) -> List[int]:
    """Return list of encoded move indices for all legal moves in board."""
    return [encode_move(move, board) for move in board.legal_moves]


def stream_test_positions(
    test_dir: str | Path,
    max_positions: Optional[int] = None,
) -> Iterator[Tuple[chess.Board, int, float, float]]:
    """Stream (board, target_move_idx, rating, clock) from test shards without loading all into RAM.

    Design choice: Streams shard by shard and yields individual decoded boards
    to guarantee strict O(1) shard RAM usage during evaluation.
    """
    test_path = Path(test_dir)
    shard_files = sorted(test_path.glob("shard_*.npz"))
    if not shard_files:
        raise FileNotFoundError(f"No test shards found in {test_path}")

    yielded = 0
    for shard_file in shard_files:
        data = np.load(shard_file)
        boards_u8 = data["boards"]
        moves = data["moves"]
        ratings = data["ratings"]
        clocks = data["clocks"]

        num_in_shard = len(moves)
        for i in range(num_in_shard):
            tensor = boards_u8[i].astype(np.float32)
            move_idx = int(moves[i])
            rating = float(ratings[i])
            clock = float(clocks[i])

            board = decode_board(tensor, side_to_move=chess.WHITE)
            yield board, move_idx, rating, clock
            yielded += 1

            if max_positions is not None and yielded >= max_positions:
                return


def evaluate_random_baseline(
    test_dir: str,
    num_positions: int = 5_000,
    seed: int = 42,
) -> dict:
    """Evaluate Random Legal Move top-1 accuracy on the test set.

    Design choice: Serves as the minimal sanity-check lower bound (expected ~2-3%).
    """
    random.seed(seed)
    correct = 0
    total = 0

    logger.info("Evaluating Random Legal Move baseline on %d positions...", num_positions)
    for board, target_idx, _, _ in tqdm(stream_test_positions(test_dir, num_positions), total=num_positions, desc="Random baseline"):
        legal_indices = get_legal_move_indices(board)
        if not legal_indices:
            continue

        selected_idx = random.choice(legal_indices)
        if selected_idx == target_idx:
            correct += 1
        total += 1

    top1_acc = (correct / total) if total > 0 else 0.0
    results = {
        "baseline": "Random legal move",
        "num_evaluated": total,
        "correct": correct,
        "top1_accuracy": top1_acc,
        "top1_pct": f"{top1_acc * 100:.2f}%",
    }
    logger.info("Random baseline result: %s", results)
    return results


def evaluate_stockfish_baseline(
    test_dir: str,
    stockfish_path: str,
    depth: int = 4,
    num_positions: int = 2_000,
) -> dict:
    """Evaluate Stockfish top-1 human match rate at low depth on test positions.

    Design choice: Measures how frequently human Elo 1500 players agree with
    the engine-best move, establishing the human vs engine baseline.
    """
    resolved_path = find_stockfish(stockfish_path)
    if not resolved_path:
        raise FileNotFoundError(f"Stockfish binary not found at: {stockfish_path}")

    logger.info("Evaluating Stockfish baseline (%s, depth=%d) on %d positions...", resolved_path, depth, num_positions)

    correct = 0
    total = 0

    engine = chess.engine.SimpleEngine.popen_uci(resolved_path)
    try:
        limit = chess.engine.Limit(depth=depth)
        for board, target_idx, _, _ in tqdm(stream_test_positions(test_dir, num_positions), total=num_positions, desc="Stockfish baseline"):
            result = engine.play(board, limit)
            if result.move is not None:
                sf_idx = encode_move(result.move, board)
                if sf_idx == target_idx:
                    correct += 1
                total += 1
    finally:
        engine.quit()

    top1_acc = (correct / total) if total > 0 else 0.0
    results = {
        "baseline": f"Stockfish (depth {depth})",
        "num_evaluated": total,
        "correct": correct,
        "top1_accuracy": top1_acc,
        "top1_pct": f"{top1_acc * 100:.2f}%",
    }
    logger.info("Stockfish baseline result: %s", results)
    return results


def evaluate_trained_model(
    model_path: str = "checkpoints/best_model.pt",
    test_dir: str = "data/processed/test",
    num_positions: int = 5_000,
    device_str: str = "auto",
) -> dict:
    """Evaluate trained ResNet policy model on test set with legal move masking."""
    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    ckpt_path = Path(model_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found at: {model_path}")

    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg_dict = checkpoint.get("config", {})
    channels = cfg_dict.get("channels", 64)
    blocks = cfg_dict.get("num_res_blocks", 6)

    model = ChessResNet(ModelConfig(channels=channels, num_res_blocks=blocks)).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    logger.info("Evaluating trained model (%s) on %d test positions...", ckpt_path.name, num_positions)

    top1_correct = 0
    top3_correct = 0
    total = 0

    with torch.no_grad():
        for board, target_idx, rating, _ in tqdm(stream_test_positions(test_dir, num_positions), total=num_positions, desc="Model evaluation"):
            # Prepare tensor
            tensor = encode_board(board)
            boards_t = torch.from_numpy(tensor).unsqueeze(0).to(device)
            ratings_t = torch.tensor([rating], dtype=torch.float32, device=device)

            logits = model(boards_t, ratings_t).squeeze(0).cpu().numpy()

            # Legal move masking per PROJECT.md convention
            legal_indices = get_legal_move_indices(board)
            masked_logits = np.full(NUM_MOVE_CLASSES, -np.inf)
            for idx in legal_indices:
                masked_logits[idx] = logits[idx]

            top1_pred = int(np.argmax(masked_logits))
            top3_preds = set(np.argsort(masked_logits)[-3:])

            if top1_pred == target_idx:
                top1_correct += 1
            if target_idx in top3_preds:
                top3_correct += 1
            total += 1

    top1_acc = (top1_correct / total) if total > 0 else 0.0
    top3_acc = (top3_correct / total) if total > 0 else 0.0

    results = {
        "model": str(ckpt_path),
        "num_evaluated": total,
        "top1_correct": top1_correct,
        "top3_correct": top3_correct,
        "top1_accuracy": top1_acc,
        "top3_accuracy": top3_acc,
        "top1_pct": f"{top1_acc * 100:.2f}%",
        "top3_pct": f"{top3_acc * 100:.2f}%",
    }
    logger.info("Model evaluation result: %s", results)
    return results


def run_baselines(config: EvalConfig) -> dict:
    """Run both Random and Stockfish baselines and print markdown results."""
    logger.info("Running Stage 4 Baselines with config: %s", asdict(config))

    random_res = evaluate_random_baseline(
        test_dir=config.test_dir,
        num_positions=config.sample_size,
        seed=config.random_seed,
    )

    sf_path = find_stockfish(config.stockfish_path)
    sf_res = None
    if sf_path:
        # Evaluate Stockfish on a 2,000-position sample for quick turnaround
        sf_sample_size = min(config.sample_size, 2_000)
        sf_res = evaluate_stockfish_baseline(
            test_dir=config.test_dir,
            stockfish_path=sf_path,
            depth=config.stockfish_depth,
            num_positions=sf_sample_size,
        )
    else:
        logger.warning("Stockfish binary not found. Skipping Stockfish baseline.")

    summary = {
        "random": random_res,
        "stockfish": sf_res,
    }

    print("\n" + "=" * 50)
    print("=== STAGE 4 BASELINE RESULTS ===")
    print(f"Random legal move top-1:      {random_res['top1_pct']} ({random_res['correct']}/{random_res['num_evaluated']})")
    if sf_res:
        print(f"Stockfish top-1 (human match): {sf_res['top1_pct']} ({sf_res['correct']}/{sf_res['num_evaluated']})")
    print("=" * 50 + "\n")

    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate Stage 4 Baselines and Stage 5 Model.")
    parser.add_argument("--test-dir", default="data/processed/test", help="Path to test shards directory")
    parser.add_argument("--sample-size", type=int, default=5_000, help="Number of positions for Random baseline")
    parser.add_argument("--sf-sample-size", type=int, default=2_000, help="Number of positions for Stockfish")
    parser.add_argument("--stockfish-path", default=DEFAULT_STOCKFISH_PATH, help="Path to Stockfish binary")
    parser.add_argument("--depth", type=int, default=4, help="Stockfish search depth")
    parser.add_argument("--model-path", default=None, help="Optional path to trained model checkpoint to evaluate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")

    args = parser.parse_args()
    if args.model_path:
        res = evaluate_trained_model(
            model_path=args.model_path,
            test_dir=args.test_dir,
            num_positions=args.sample_size,
        )
        print("\n" + "=" * 50)
        print("=== TRAINED MODEL TEST EVALUATION ===")
        print(f"Model Top-1 Accuracy: {res['top1_pct']} ({res['top1_correct']}/{res['num_evaluated']})")
        print(f"Model Top-3 Accuracy: {res['top3_pct']} ({res['top3_correct']}/{res['num_evaluated']})")
        print("=" * 50 + "\n")
    else:
        cfg = EvalConfig(
            test_dir=args.test_dir,
            sample_size=args.sample_size,
            stockfish_path=args.stockfish_path,
            stockfish_depth=args.depth,
            random_seed=args.seed,
        )
        run_baselines(cfg)
