"""Unit tests for Option A: Opening Traps & Human Blunder Heatmap."""

from pathlib import Path
import pytest
import chess

from src.openings import CURATED_TRAPS, OpeningTrap, OpeningAnalyzer
from src.predict import ChessPredictor


class TestOpenings:
    @pytest.fixture
    def predictor_instance(self):
        ckpt = Path("checkpoints/best_model.pt")
        if not ckpt.is_file():
            pytest.skip("Model checkpoint not available.")
        return ChessPredictor(model_path=str(ckpt), device_str="cpu")

    def test_curated_traps_valid_fens(self):
        """Verify that all curated trap positions have valid FEN strings and legal moves."""
        assert len(CURATED_TRAPS) >= 5
        for trap in CURATED_TRAPS:
            board = chess.Board(trap.fen)
            assert board.is_valid(), f"Invalid FEN for trap {trap.trap_id}"

            # Check that both the blunder and refutation moves are legal in the FEN
            blunder_move = chess.Move.from_uci(trap.blunder_uci)
            assert blunder_move in board.legal_moves, (
                f"Trap {trap.trap_id}: Blunder {trap.blunder_uci} not legal in FEN {trap.fen}"
            )
            refutation_move = chess.Move.from_uci(trap.refutation_uci)
            assert refutation_move in board.legal_moves, (
                f"Trap {trap.trap_id}: Refutation {trap.refutation_uci} not legal in FEN {trap.fen}"
            )

    def test_analyze_trap_output_structure(self, predictor_instance):
        analyzer = OpeningAnalyzer(predictor_instance)
        trap = CURATED_TRAPS[0]
        report = analyzer.analyze_trap(trap, rating=1500)

        assert report["trap_id"] == trap.trap_id
        assert "blunder_move" in report
        assert "refutation_move" in report
        assert "danger_level" in report
        assert isinstance(report["all_predictions"], list)
