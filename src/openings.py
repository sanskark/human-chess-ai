"""Option A: Opening Traps & Human Blunder Heatmap Explorer.

Analyzes well-known chess openings and tactical traps to reveal how frequently
intermediate human players (Elo 1400-1600) fall into psychological traps
versus playing the engine-optimal refutation.
"""

from dataclasses import dataclass, asdict
from pathlib import Path
import sys
from typing import Dict, List, Optional, Any
import chess
import chess.pgn

project_root = str(Path(__file__).resolve().parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.predict import ChessPredictor


@dataclass
class OpeningTrap:
    trap_id: str
    name: str
    eco: str
    opening_name: str
    fen: str
    blunder_uci: str
    blunder_san: str
    refutation_uci: str
    refutation_san: str
    description: str


# Curated catalog of famous psychological opening traps
CURATED_TRAPS: List[OpeningTrap] = [
    OpeningTrap(
        trap_id="legal_trap",
        name="Légal's Trap",
        eco="C41",
        opening_name="Philidor Defence",
        fen="r2qkb1r/ppp2ppp/2np4/4N2b/2B1P3/2N4P/PPPP1PP1/R1BQK2R b KQkq - 0 6",
        blunder_uci="h5d1",  # Black greedily captures the Queen
        blunder_san="Bxd1??",
        refutation_uci="c6e5",  # Black simply captures the aggressive knight
        refutation_san="Nxe5",
        description="White offers the queen with 6. Nxe5! Black blunders 6... Bxd1?? walking into 7. Bxf7+ Ke7 8. Nd5# checkmate.",
    ),
    OpeningTrap(
        trap_id="blackburne_shilling",
        name="Blackburne Shilling Trap",
        eco="C50",
        opening_name="Italian Game",
        fen="r1bqkbnr/pppp1ppp/8/4p3/2BnP3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
        blunder_uci="f3e5",  # White grabs the e5 pawn
        blunder_san="Nxe5?",
        refutation_uci="f3d4",  # Safe trade
        refutation_san="Nxd4",
        description="White greedily grabs the undefended e5 pawn with 4. Nxe5?, walking directly into 4... Qg5! double attack.",
    ),
    OpeningTrap(
        trap_id="stafford_gambit",
        name="Stafford Gambit Trappy Pin",
        eco="C42",
        opening_name="Petrov's Defense",
        fen="r1bqk2r/ppp2ppp/2p5/2b5/4P3/3P4/PPP2PPP/RNBQKB1R w KQkq - 1 6",
        blunder_uci="c1g5",  # Greedily pinning the queen
        blunder_san="Bg5?",
        refutation_uci="f1e2",  # Safe development
        refutation_san="Be2",
        description="White pins the queen with 6. Bg5? unaware of the tactical strike 6... Nxe4! winning back material.",
    ),
    OpeningTrap(
        trap_id="elephant_trap",
        name="The Elephant Trap",
        eco="D51",
        opening_name="Queen's Gambit Declined",
        fen="r1bqkb1r/pppn1ppp/5n2/3p2B1/3P4/2N5/PP2PPPP/R2QKBNR w KQkq - 0 6",
        blunder_uci="c3d5",  # White wins the pawn with Nxd5?
        blunder_san="Nxd5?",
        refutation_uci="e2e3",  # Solid development
        refutation_san="e3",
        description="White thinks they won a central pawn with Nxd5?, but 6... Nxd5! 7. Bxd8 Bb4+ wins the Queen right back with an extra piece.",
    ),
    OpeningTrap(
        trap_id="damiano_blunder",
        name="Damiano Defense Trap",
        eco="C40",
        opening_name="Damiano Defense",
        fen="rnbqkbnr/pppp2pp/5p2/4N3/4P3/8/PPPP1PPP/RNBQKB1R b KQkq - 0 3",
        blunder_uci="f6e5",  # Black recaptures the knight
        blunder_san="fxe5?",
        refutation_uci="d8e7",  # Queen defense
        refutation_san="Qe7",
        description="After 2... f6? 3. Nxe5!, capturing the knight with 3... fxe5? leads to immediate ruin after 4. Qh5+ Ke7 5. Qxe5+ Kf7 6. Bc4+.",
    ),
    OpeningTrap(
        trap_id="fishing_pole",
        name="Fishing Pole Trap",
        eco="C65",
        opening_name="Ruy Lopez (Berlin)",
        fen="r1bqkb1r/pppp1pp1/2n5/1B2p2p/4P1n1/5N1P/PPPP1PP1/RNBQ1RK1 w kq - 0 6",
        blunder_uci="h3g4",  # White captures the bait knight
        blunder_san="hxg4?",
        refutation_uci="c2c3",  # Calm center preparation
        refutation_san="c3",
        description="White captures the knight with 6. hxg4?, opening the h-file for Black's rook followed by devastating attack.",
    ),
]


class OpeningAnalyzer:
    """Evaluates opening lines and calculates human trap susceptibility."""

    def __init__(self, predictor: ChessPredictor):
        self.predictor = predictor

    def analyze_trap(self, trap: OpeningTrap, rating: float = 1500.0) -> Dict[str, Any]:
        """Analyze how likely a human at a given rating falls into this trap."""
        board = chess.Board(trap.fen)
        num_legal = len(list(board.legal_moves))
        predictions = self.predictor.predict(board, rating=rating, top_k=num_legal)

        # Locate blunder probability
        blunder_prob = 0.0
        blunder_rank = None
        for p in predictions:
            if p["uci"] == trap.blunder_uci:
                blunder_prob = p["probability"]
                blunder_rank = p["rank"]
                break

        # Locate refutation probability
        refutation_prob = 0.0
        refutation_rank = None
        for p in predictions:
            if p["uci"] == trap.refutation_uci:
                refutation_prob = p["probability"]
                refutation_rank = p["rank"]
                break

        # Classify danger level
        if blunder_prob >= 0.25:
            danger = "CRITICAL"
            verdict = f"{blunder_prob*100:.1f}% of {int(rating)}-rated players fall directly into this trap!"
        elif blunder_prob >= 0.10:
            danger = "HIGH"
            verdict = f"Moderate trap risk: {blunder_prob*100:.1f}% play the natural blunder."
        else:
            danger = "LOW"
            verdict = f"Low trap susceptibility ({blunder_prob*100:.1f}%); most play safer moves."

        return {
            "trap_id": trap.trap_id,
            "name": trap.name,
            "eco": trap.eco,
            "opening_name": trap.opening_name,
            "fen": trap.fen,
            "description": trap.description,
            "blunder_move": {"uci": trap.blunder_uci, "san": trap.blunder_san, "prob": blunder_prob, "rank": blunder_rank},
            "refutation_move": {"uci": trap.refutation_uci, "san": trap.refutation_san, "prob": refutation_prob, "rank": refutation_rank},
            "danger_level": danger,
            "verdict": verdict,
            "all_predictions": predictions[:5],
        }

    def analyze_all_traps(self, rating: float = 1500.0) -> List[Dict[str, Any]]:
        """Analyze all curated traps."""
        return [self.analyze_trap(t, rating=rating) for t in CURATED_TRAPS]
