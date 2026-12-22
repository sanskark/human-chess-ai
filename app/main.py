"""FastAPI backend for Human-Move Chess Predictor.

Inspired by Chessigma UI: serves REST API for human move predictions
and hosts the interactive web chessboard.
"""

from contextlib import asynccontextmanager
from dataclasses import asdict
import gc
import logging
from pathlib import Path
import sys
from typing import Dict, List, Optional
import chess
import chess.engine
import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

# Limit PyTorch CPU threads to conserve memory in low-resource cloud environments (Render Free Tier 512MB)
torch.set_num_threads(1)

# Ensure root is in sys.path
project_root = str(Path(__file__).resolve().parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.evaluate import find_stockfish
from src.predict import ChessPredictor
from src.practical import PracticalMoveRanker, PracticalMoveResult
from src.review import GameReviewer
from src.openings import OpeningAnalyzer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Global singletons
predictor: Optional[ChessPredictor] = None
ranker: Optional[PracticalMoveRanker] = None
reviewer: Optional[GameReviewer] = None
opening_analyzer: Optional[OpeningAnalyzer] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global predictor, ranker, reviewer, opening_analyzer
    ckpt_path = Path("checkpoints/best_model.pt")
    if ckpt_path.is_file():
        logger.info("Loading ChessPredictor from %s...", ckpt_path)
        predictor = ChessPredictor(model_path=str(ckpt_path), device_str="auto")
        logger.info("ChessPredictor loaded successfully on %s", predictor.device)

        opening_analyzer = OpeningAnalyzer(predictor)

        sf_path = find_stockfish()
        if sf_path:
            ranker = PracticalMoveRanker(predictor=predictor, stockfish_path=sf_path)
            logger.info("PracticalMoveRanker loaded with Stockfish: %s (shared predictor model)", sf_path)

        reviewer = GameReviewer(predictor=predictor, stockfish_path=sf_path)
        logger.info("GameReviewer loaded successfully (shared predictor model).")
    else:
        logger.warning("Checkpoint %s not found. API running in degraded mode.", ckpt_path)
    yield


app = FastAPI(
    title="Human-Move Chess Predictor",
    description="Predict human moves by rating using Maia-style ResNet policy model",
    version="1.0.0",
    lifespan=lifespan,
)

# Enable CORS for local dev
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictRequest(BaseModel):
    fen: str = Field(default=chess.STARTING_FEN, description="Board position in FEN format")
    rating: float = Field(default=1500.0, ge=800, le=2800, description="Player Elo rating")
    top_k: int = Field(default=5, ge=1, le=20, description="Number of candidate moves to return")


class MovePrediction(BaseModel):
    rank: int
    uci: str
    san: str
    probability: float
    pct: str


class PredictResponse(BaseModel):
    fen: str
    turn: str
    rating: float
    is_game_over: bool
    is_check: bool
    moves: List[MovePrediction]


class PracticalRequest(BaseModel):
    fen: str = Field(default=chess.STARTING_FEN, description="Board position in FEN format")
    rating: float = Field(default=1500.0, ge=800, le=2800, description="Player Elo rating")
    top_candidates: int = Field(default=3, ge=1, le=10, description="Number of candidate human moves to evaluate")
    replies: int = Field(default=3, ge=1, le=10, description="Number of opponent replies to sample per move")
    depth: int = Field(default=6, ge=1, le=12, description="Stockfish search depth")


@app.get("/api/health")
def health_check():
    """Health status and device telemetry."""
    device = str(predictor.device) if predictor else "unavailable"
    return {
        "status": "healthy" if predictor else "no_model",
        "device": device,
        "model_loaded": predictor is not None,
        "stockfish_loaded": ranker is not None,
    }


@app.post("/api/predict", response_model=PredictResponse)
def predict_endpoint(req: PredictRequest):
    """Predict top-k human moves for a chess position at a given rating."""
    global predictor
    if predictor is None:
        raise HTTPException(status_code=503, detail="Predictor model is not loaded.")

    try:
        board = chess.Board(req.fen)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=f"Invalid FEN string: {e}")

    turn_str = "white" if board.turn == chess.WHITE else "black"
    is_over = board.is_game_over()
    is_check = board.is_check()

    if is_over:
        preds = []
    else:
        raw_preds = predictor.predict(board, rating=req.rating, top_k=req.top_k)
        preds = [MovePrediction(**p) for p in raw_preds]

    return PredictResponse(
        fen=board.fen(),
        turn=turn_str,
        rating=req.rating,
        is_game_over=is_over,
        is_check=is_check,
        moves=preds,
    )


@app.post("/api/practical")
def practical_endpoint(req: PracticalRequest):
    """Rank moves by expected outcome using human model + Stockfish."""
    global ranker
    if ranker is None:
        raise HTTPException(status_code=503, detail="Practical ranker (Stockfish) is not loaded.")

    try:
        board = chess.Board(req.fen)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=f"Invalid FEN string: {e}")

    results = ranker.rank_moves(
        board,
        rating=req.rating,
        top_candidates=req.top_candidates,
        opponent_replies_count=req.replies,
        depth=req.depth,
    )

    return {
        "fen": board.fen(),
        "turn": "white" if board.turn == chess.WHITE else "black",
        "rating": req.rating,
        "results": [asdict(r) for r in results],
    }


class ReviewRequest(BaseModel):
    pgn: str = Field(description="Full PGN string of the game to review")
    rating: float = Field(default=1500.0, ge=800, le=2800, description="Player rating context")
    depth: int = Field(default=4, ge=1, le=10, description="Stockfish search depth")


@app.post("/api/review")
def review_endpoint(req: ReviewRequest):
    """Psychological and engine game review for an entire PGN."""
    global reviewer
    if reviewer is None:
        raise HTTPException(status_code=503, detail="Game reviewer is not loaded.")

    try:
        report = reviewer.review_game(req.pgn, rating=req.rating, depth=req.depth)
        return report
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to review game: {e}")


class CompareRequest(BaseModel):
    fen: str = Field(default=chess.STARTING_FEN, description="Board position in FEN format")
    rating: float = Field(default=1500.0, ge=800, le=2800, description="Player rating")
    depth: int = Field(default=6, ge=1, le=12, description="Stockfish search depth")


@app.post("/api/compare")
def compare_endpoint(req: CompareRequest):
    """Compare Human-predicted move head-to-head with Stockfish engine best move."""
    global predictor, ranker
    if predictor is None:
        raise HTTPException(status_code=503, detail="Predictor model is not loaded.")

    try:
        board = chess.Board(req.fen)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=f"Invalid FEN string: {e}")

    # Human prediction
    human_preds = predictor.predict(board, rating=req.rating, top_k=3) if not board.is_game_over() else []
    top_human = human_preds[0] if human_preds else None

    # Stockfish evaluation & best move
    sf_path = ranker.stockfish_path if ranker else find_stockfish()
    engine_move = None
    engine_eval_str = "+0.0"
    win_pct_white = 50.0

    if sf_path and not board.is_game_over():
        try:
            engine = chess.engine.SimpleEngine.popen_uci(sf_path)
            try:
                engine.configure({"Threads": 1, "Hash": 16})
            except Exception:
                pass
            try:
                info = engine.analyse(board, chess.engine.Limit(depth=req.depth))
                score = info["score"].white()
                if score.is_mate():
                    m = score.mate()
                    engine_eval_str = f"M{abs(m)}" if m > 0 else f"-M{abs(m)}"
                    win_pct_white = 100.0 if m > 0 else 0.0
                else:
                    cp_val = float(score.score())
                    engine_eval_str = f"{cp_val/100.0:+.2f}"
                    win_pct_white = round((1.0 / (1.0 + 10.0 ** (-cp_val / 400.0))) * 100.0, 1)

                best_result = engine.play(board, chess.engine.Limit(depth=req.depth))
                if best_result.move:
                    engine_move = {
                        "uci": best_result.move.uci(),
                        "san": board.san(best_result.move),
                    }
            finally:
                engine.quit()
        except Exception as e:
            logger.warning("Stockfish compare analysis failed: %s", e)

    agreement = False
    if top_human and engine_move:
        agreement = (top_human["uci"] == engine_move["uci"])

    return {
        "fen": board.fen(),
        "turn": "white" if board.turn == chess.WHITE else "black",
        "human_top": top_human,
        "engine_top": engine_move,
        "engine_eval": engine_eval_str,
        "win_pct_white": win_pct_white,
        "agreement": agreement,
        "status": "agreement" if agreement else "divergence",
    }


@app.get("/api/openings/traps")
def opening_traps_endpoint(rating: float = 1500.0):
    """Retrieve curated opening traps with calculated human blunder probabilities."""
    global opening_analyzer, predictor
    if predictor is None:
        raise HTTPException(status_code=503, detail="Predictor is not loaded.")
    if opening_analyzer is None:
        opening_analyzer = OpeningAnalyzer(predictor)

    return opening_analyzer.analyze_all_traps(rating=rating)



# Mount static assets and index.html
static_dir = Path(__file__).resolve().parent / "static"
static_dir.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


@app.get("/")
def serve_index():
    index_file = static_dir / "index.html"
    if index_file.is_file():
        return FileResponse(index_file)
    return {"message": "Human Chess AI API active. Place index.html in app/static/."}
