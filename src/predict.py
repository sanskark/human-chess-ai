"""Stage 6: Inference module and CLI for Human-Move Chess Predictor.

Features (per PROJECT.md):
- Inputs: FEN string + player rating.
- Outputs: Top-k legal moves with normalized probabilities.
- Mask illegal moves using python-chess legal moves, then renormalize with softmax.
- Full perspective mirroring support for Black to move.
"""

from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Dict, List, Optional, Union
import chess
import numpy as np
import torch
import torch.nn.functional as F

project_root = str(Path(__file__).resolve().parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.encoding import (
    NUM_MOVE_CLASSES,
    encode_board,
    encode_move,
    mirror_move,
    normalize_rating,
)
from src.model import ChessResNet, ModelConfig

DEFAULT_MODEL_PATH = "checkpoints/best_model.pt"


class ChessPredictor:
    """Predicts human move distributions from a board position and rating."""

    def __init__(
        self,
        model_path: str = DEFAULT_MODEL_PATH,
        device_str: str = "auto",
    ):
        if device_str == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device_str)

        ckpt_path = Path(model_path)
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Model checkpoint not found at: {ckpt_path}")

        checkpoint = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        cfg_dict = checkpoint.get("config", {})
        channels = cfg_dict.get("channels", 64)
        blocks = cfg_dict.get("num_res_blocks", 6)

        self.model = ChessResNet(ModelConfig(channels=channels, num_res_blocks=blocks))
        if checkpoint.get("quantized") and self.device.type == "cpu":
            self.model = torch.ao.quantization.quantize_dynamic(
                self.model, {torch.nn.Linear}, dtype=torch.qint8
            )
        self.model.to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

    def predict(
        self,
        board_or_fen: Union[str, chess.Board],
        rating: float | int = 1500,
        top_k: int = 5,
    ) -> List[Dict]:
        """Predict top-k human moves for a position with probabilities.

        Args:
            board_or_fen: FEN string or chess.Board instance.
            rating: Target player Elo (e.g. 1500).
            top_k: Number of candidate moves to return.

        Returns:
            List of move prediction dicts sorted by probability descending:
            [{"rank": 1, "uci": "e2e4", "san": "e4", "probability": 0.421, "pct": "42.1%"}, ...]
        """
        if isinstance(board_or_fen, str):
            board = chess.Board(board_or_fen)
        else:
            board = board_or_fen.copy()

        legal_moves = list(board.legal_moves)
        if not legal_moves:
            return []

        # Perspective mirroring: if Black to move, mirror board so White is moving
        if board.turn == chess.BLACK:
            working_board = board.mirror()
            # Map each legal move to mirrored working space
            working_moves = [mirror_move(m) for m in legal_moves]
        else:
            working_board = board
            working_moves = legal_moves

        # Prepare model input
        tensor = encode_board(working_board)
        norm_rating = normalize_rating(rating)

        boards_t = torch.from_numpy(tensor).unsqueeze(0).to(self.device)
        ratings_t = torch.tensor([norm_rating], dtype=torch.float32, device=self.device)

        with torch.no_grad():
            logits = self.model(boards_t, ratings_t).squeeze(0)  # (4168,)

        # Legal move masking: extract logits strictly for legal moves
        legal_indices = [encode_move(wm, working_board) for wm in working_moves]
        legal_logits = logits[legal_indices]

        # Renormalize via Softmax over legal moves only
        probs = F.softmax(legal_logits, dim=-1).cpu().numpy()

        # Sort legal moves by probability descending
        sorted_indices = np.argsort(-probs)
        k = min(top_k, len(legal_moves))

        predictions = []
        for rank, idx in enumerate(sorted_indices[:k], start=1):
            orig_move = legal_moves[idx]
            prob = float(probs[idx])
            predictions.append({
                "rank": rank,
                "uci": orig_move.uci(),
                "san": board.san(orig_move),
                "probability": prob,
                "pct": f"{prob * 100:.2f}%",
            })

        return predictions


def predict_moves(
    fen: str = chess.STARTING_FEN,
    rating: float | int = 1500,
    top_k: int = 5,
    model_path: str = DEFAULT_MODEL_PATH,
    device: str = "auto",
) -> List[Dict]:
    """Convenience function to predict moves for a single FEN."""
    predictor = ChessPredictor(model_path=model_path, device_str=device)
    return predictor.predict(fen, rating=rating, top_k=top_k)


def format_predictions_table(predictions: List[Dict]) -> str:
    """Format predictions as an ASCII/Markdown table."""
    lines = [
        "| Rank | Move (SAN) | UCI | Probability | Bar |",
        "|:---:|:---:|:---:|:---:|:---|",
    ]
    for p in predictions:
        bar_len = int(p["probability"] * 25)
        bar = "█" * bar_len
        lines.append(f"| {p['rank']} | **{p['san']}** | `{p['uci']}` | {p['pct']} | {bar} |")
    return "\n".join(lines)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Predict human moves using the trained ResNet model.")
    parser.add_argument(
        "--fen",
        default=chess.STARTING_FEN,
        help="Board FEN string (default: starting position)",
    )
    parser.add_argument("--rating", type=float, default=1500.0, help="Player Elo rating (default: 1500)")
    parser.add_argument("--top-k", type=int, default=5, help="Number of candidate moves to output")
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH, help="Path to model checkpoint")
    parser.add_argument("--device", default="auto", help="Device (cpu, cuda, auto)")

    args = parser.parse_args()

    board = chess.Board(args.fen)
    turn_str = "White" if board.turn == chess.WHITE else "Black"
    print("\n" + "=" * 55)
    print(f"Position: {turn_str} to move (Target Elo: {args.rating:.0f})")
    print(f"FEN:      {args.fen}\n")
    print(board)
    print("\n" + "=" * 55)
    print("Predicted Human Moves:")

    predictor = ChessPredictor(model_path=args.model_path, device_str=args.device)
    preds = predictor.predict(board, rating=args.rating, top_k=args.top_k)
    print(format_predictions_table(preds))
    print("=" * 55 + "\n")
