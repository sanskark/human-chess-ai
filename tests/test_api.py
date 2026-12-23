"""Unit tests for Stage 7: FastAPI endpoints and Interface."""

from pathlib import Path
import pytest
from fastapi import HTTPException

from app.main import (
    PredictRequest,
    ReviewRequest,
    CompareRequest,
    app,
    health_check,
    predict_endpoint,
    review_endpoint,
    compare_endpoint,
    opening_traps_endpoint,
)

# Check if TestClient / httpx is available
try:
    from fastapi.testclient import TestClient
    HAS_TESTCLIENT = True
except (ImportError, RuntimeError):
    HAS_TESTCLIENT = False


class TestDirectEndpoints:
    """Direct functional tests that run with or without httpx."""

    @pytest.fixture(autouse=True)
    def setup_predictor(self):
        # Ensure predictor singleton is initialized for test
        import app.main as app_module
        ckpt_path = Path("checkpoints/best_model.pt")
        if ckpt_path.is_file():
            if app_module.predictor is None:
                from src.predict import ChessPredictor
                app_module.predictor = ChessPredictor(model_path=str(ckpt_path), device_str="cpu")
            if app_module.reviewer is None:
                from src.review import GameReviewer
                app_module.reviewer = GameReviewer(model_path=str(ckpt_path), device_str="cpu")

    def test_health_check_direct(self):
        res = health_check()
        assert "status" in res
        assert "device" in res
        assert "model_loaded" in res

    def test_predict_endpoint_starting_position_direct(self):
        req = PredictRequest(
            fen="rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            rating=1500,
            top_k=5,
        )
        res = predict_endpoint(req)
        assert res.turn == "white"
        assert res.is_game_over is False
        assert len(res.moves) == 5
        assert res.moves[0].rank == 1
        assert res.moves[0].uci != ""
        assert res.moves[0].san != ""
        assert 0.0 < res.moves[0].probability <= 1.0

    def test_predict_endpoint_black_to_move_direct(self):
        req = PredictRequest(
            fen="rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
            rating=1550,
            top_k=3,
        )
        res = predict_endpoint(req)
        assert res.turn == "black"
        assert len(res.moves) == 3

    def test_predict_invalid_fen_direct(self):
        req = PredictRequest(fen="invalid_fen_12345", rating=1500, top_k=5)
        with pytest.raises(HTTPException) as exc_info:
            predict_endpoint(req)
        assert exc_info.value.status_code == 400

    def test_review_endpoint_direct(self):
        pgn = """[Event "Test"]
[White "Player1"]
[Black "Player2"]
[Result "1-0"]

1. e4 e5 2. Nf3 Nc6 1-0"""
        req = ReviewRequest(pgn=pgn, rating=1500, depth=2)
        res = review_endpoint(req)
        assert "summary" in res
        assert "moves" in res
        assert res["summary"]["total_moves"] == 4

    def test_compare_endpoint_direct(self):
        req = CompareRequest(
            fen="rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            rating=1500,
            depth=2,
        )
        res = compare_endpoint(req)
        assert "human_top" in res
        assert "engine_eval" in res
        assert "win_pct_white" in res
        assert "status" in res

    def test_openings_traps_direct(self):
        res = opening_traps_endpoint(rating=1500)
        assert isinstance(res, list)
        assert len(res) >= 5
        assert "blunder_move" in res[0]
        assert "danger_level" in res[0]


class TestFrontendAssets:
    """Tests verifying frontend HTML, CSS, and JS structure for mobile and click-to-move support."""

    def test_index_html_structure(self):
        index_path = Path("app/static/index.html")
        assert index_path.is_file(), "index.html must exist"
        html = index_path.read_text(encoding="utf-8")

        # Core chessboard & analysis containers
        assert 'id="board"' in html
        assert 'id="eval-bar-wrapper"' in html
        assert 'id="predictions-stack"' in html

        # Clean mobile-first decluttered components
        assert 'id="rating-badge"' in html or 'id="btn-rating-selector"' in html
        assert 'id="share-fen-modal"' in html or 'id="btn-open-share"' in html

        # Cluttered permanent FEN console row should be replaced by modal
        assert 'class="fen-console-row"' not in html

    def test_style_css_rules(self):
        css_path = Path("app/static/style.css")
        assert css_path.is_file(), "style.css must exist"
        css = css_path.read_text(encoding="utf-8")

        # Click-to-move indicator styles
        assert ".selected-square" in css
        assert ".legal-dest-indicator" in css
        assert ".legal-dest-dot" in css
        assert ".legal-dest-capture" in css

        # Touch action and mobile media queries
        assert "touch-action" in css
        assert "@media" in css

    def test_app_js_dual_movement_engine(self):
        js_path = Path("app/static/app.js")
        assert js_path.is_file(), "app.js must exist"
        js = js_path.read_text(encoding="utf-8")

        # Dual move functions
        assert "handleSquareClick" in js
        assert "clearSelection" in js
        assert "selectSquare" in js or "showLegalMoveIndicators" in js



@pytest.mark.skipif(not HAS_TESTCLIENT, reason="httpx not installed for TestClient")
class TestHTTPClientEndpoints:
    @pytest.fixture(scope="class")
    def client(self):
        with TestClient(app) as test_client:
            yield test_client

    def test_http_health(self, client):
        response = client.get("/api/health")
        assert response.status_code == 200

    def test_http_predict(self, client):
        payload = {
            "fen": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "rating": 1500,
            "top_k": 5,
        }
        response = client.post("/api/predict", json=payload)
        assert response.status_code == 200

    def test_http_serve_index(self, client):
        response = client.get("/")
        assert response.status_code == 200
        assert "HumanChess AI" in response.text

    def test_http_compare_endpoint(self, client):
        payload = {
            "fen": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "rating": 1500,
            "depth": 2,
        }
        response = client.post("/api/compare", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert "human_top" in data
        assert "engine_eval" in data
        assert "win_pct_white" in data

    def test_http_openings_traps(self, client):
        response = client.get("/api/openings/traps?rating=1500")
        assert response.status_code == 200
        traps = response.json()
        assert isinstance(traps, list)
        assert len(traps) >= 5
        assert "blunder_move" in traps[0]

