"""Option 4: Official Live Lichess Bot Connector.

Connects our trained Human-Move Chess Predictor to Lichess.org via the official Bot API.
Allows human players around the world to challenge your AI bot to live games!

Usage:
  python src/lichess_bot.py --token <YOUR_LICHESS_BOT_TOKEN>
"""

import argparse
import json
import logging
from pathlib import Path
import random
import sys
import time
from typing import Dict, Optional
import urllib.error
import urllib.request
import chess

project_root = str(Path(__file__).resolve().parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.predict import ChessPredictor, DEFAULT_MODEL_PATH
from src.practical import PracticalMoveRanker

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

LICHESS_API_BASE = "https://lichess.org/api"


class LichessBot:
    """Automated Lichess Bot driven by Human-Move Predictor and Practical Ranker."""

    def __init__(
        self,
        token: str,
        model_path: str = DEFAULT_MODEL_PATH,
        use_practical: bool = False,
        bot_rating: float = 1500.0,
        dry_run: bool = False,
    ):
        self.token = token.strip()
        self.dry_run = dry_run
        self.bot_rating = bot_rating
        self.use_practical = use_practical
        self.headers = {
            "Authorization": f"Bearer {self.token}",
            "User-Agent": "HumanChessAI/1.0 (Maia-style predictor)",
        }

        logger.info("Initializing neural model for Lichess Bot...")
        self.predictor = ChessPredictor(model_path=model_path, device_str="auto")

        self.ranker = None
        if use_practical:
            try:
                self.ranker = PracticalMoveRanker(model_path=model_path, device_str="auto")
                logger.info("Practical Ranker enabled for Lichess bot.")
            except Exception as e:
                logger.warning("Could not initialize Practical Ranker: %s. Using standard human predictor.", e)

    def _api_request(self, endpoint: str, method: str = "GET", data: Optional[dict] = None) -> Optional[dict]:
        """Make an authenticated HTTP request to Lichess API."""
        if self.dry_run:
            logger.info("[DRY RUN] %s %s with %s", method, endpoint, data)
            return {"status": "dry_run_ok"}

        url = f"{LICHESS_API_BASE}/{endpoint.lstrip('/')}"
        req_data = json.dumps(data).encode("utf-8") if data else None
        headers = dict(self.headers)
        if data:
            headers["Content-Type"] = "application/json"

        req = urllib.request.Request(url, data=req_data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                body = resp.read().decode("utf-8")
                return json.loads(body) if body else {}
        except urllib.error.HTTPError as e:
            logger.error("Lichess API error %d on %s: %s", e.code, url, e.read().decode("utf-8", "ignore"))
            return None
        except Exception as e:
            logger.error("Connection error on %s: %s", url, e)
            return None

    def accept_challenge(self, challenge_id: str):
        """Accept an incoming challenge."""
        logger.info("Accepting challenge: %s", challenge_id)
        self._api_request(f"bot/challenge/{challenge_id}/accept", method="POST")

    def make_move(self, game_id: str, uci_move: str):
        """Send a move to Lichess."""
        logger.info("Game %s: Sending move %s", game_id, uci_move)
        self._api_request(f"bot/game/{game_id}/move/{uci_move}", method="POST")

    def send_chat(self, game_id: str, message: str, room: str = "player"):
        """Send in-game chat message."""
        self._api_request(f"bot/game/{game_id}/chat", method="POST", data={"room": room, "text": message})

    def pick_best_move(self, board: chess.Board) -> str:
        """Select next move using our trained human model or practical ranker."""
        if self.ranker:
            results = self.ranker.rank_moves(board, rating=self.bot_rating, top_candidates=3, opponent_replies_count=2, depth=4)
            if results:
                return results[0].move_uci

        # Default to human model predictions
        preds = self.predictor.predict(board, rating=self.bot_rating, top_k=5)
        if not preds:
            # Fallback to random legal move
            return random.choice(list(board.legal_moves)).uci()

        # Weighted sampling among top moves for realistic organic play
        rand = random.random()
        if len(preds) >= 2 and rand > 0.75 and rand <= 0.95:
            return preds[1]["uci"]
        elif len(preds) >= 3 and rand > 0.95:
            return preds[2]["uci"]
        return preds[0]["uci"]

    def play_game(self, game_id: str):
        """Stream and play a single game to completion."""
        logger.info("Starting live game session: %s", game_id)
        self.send_chat(game_id, "Hello! I am HumanChessAI-1500 (Maia-style human move predictor). Have fun!")

        url = f"{LICHESS_API_BASE}/bot/game/stream/{game_id}"
        req = urllib.request.Request(url, headers=self.headers)

        try:
            with urllib.request.urlopen(req) as stream:
                my_color = None
                board = chess.Board()

                for raw_line in stream:
                    line = raw_line.decode("utf-8").strip()
                    if not line:
                        continue
                    event = json.loads(line)
                    event_type = event.get("type")

                    if event_type == "gameFull":
                        white_user = event["white"].get("name", "White")
                        black_user = event["black"].get("name", "Black")
                        my_color = chess.WHITE if "id" in event["white"] and event["white"]["id"].lower() in self.token.lower() else chess.BLACK

                        # Sync moves already played
                        moves_str = event["state"].get("moves", "")
                        board = chess.Board()
                        if moves_str:
                            for m in moves_str.split():
                                board.push_uci(m)

                        # If it's our turn at game start
                        if board.turn == my_color and not board.is_game_over():
                            time.sleep(random.uniform(0.5, 1.2)) # Realistic thinking delay
                            chosen_uci = self.pick_best_move(board)
                            self.make_move(game_id, chosen_uci)

                    elif event_type == "gameState":
                        moves_str = event.get("moves", "")
                        board = chess.Board()
                        if moves_str:
                            for m in moves_str.split():
                                board.push_uci(m)

                        # Check game over
                        if event.get("status") in ("mate", "resign", "draw", "outoftime"):
                            logger.info("Game %s finished with status: %s", game_id, event.get("status"))
                            break

                        # If it is our turn
                        if board.turn == my_color and not board.is_game_over():
                            time.sleep(random.uniform(0.6, 1.5))
                            chosen_uci = self.pick_best_move(board)
                            self.make_move(game_id, chosen_uci)

        except Exception as e:
            logger.error("Error in game stream %s: %s", game_id, e)

    def start_bot_event_loop(self):
        """Main loop: listens for incoming challenges and games."""
        logger.info("=== HumanChess AI Lichess Bot Online ===")
        logger.info("Listening for incoming challenges on Lichess...")

        if self.dry_run:
            logger.info("Running in DRY-RUN mode. Simulating challenge handling...")
            board = chess.Board()
            move = self.pick_best_move(board)
            logger.info("Simulated move on starting board: %s", move)
            return

        url = f"{LICHESS_API_BASE}/stream/event"
        req = urllib.request.Request(url, headers=self.headers)

        while True:
            try:
                with urllib.request.urlopen(req, timeout=90) as stream:
                    for raw_line in stream:
                        line = raw_line.decode("utf-8").strip()
                        if not line:
                            continue
                        event = json.loads(line)
                        event_type = event.get("type")

                        if event_type == "challenge":
                            challenger = event["challenge"]["challenger"]["name"]
                            c_id = event["challenge"]["id"]
                            tc = event["challenge"]["timeControl"]
                            logger.info("Incoming challenge from %s (%s)", challenger, tc)
                            self.accept_challenge(c_id)

                        elif event_type == "gameStart":
                            g_id = event["game"]["id"]
                            logger.info("Game started: %s", g_id)
                            self.play_game(g_id)

            except Exception as e:
                logger.warning("Event stream interrupted: %s. Reconnecting in 5s...", e)
                time.sleep(5)


if __name__ == "__main__":
    import os

    parser = argparse.ArgumentParser(description="Run HumanChess AI Lichess Bot.")
    parser.add_argument("--token", default=os.getenv("LICHESS_BOT_TOKEN", ""), help="Lichess API Bot Token")
    parser.add_argument("--rating", type=float, default=1500.0, help="Bot rating target (default: 1500)")
    parser.add_argument("--practical", action="store_true", help="Enable Stage 8 Practical Move Ranker")
    parser.add_argument("--dry-run", action="store_true", help="Simulate bot without connecting to network")

    args = parser.parse_args()

    if not args.token and not args.dry_run:
        print("\n[!] Please provide a Lichess bot token:")
        print("    python src/lichess_bot.py --token <YOUR_TOKEN>")
        print("    Or run with --dry-run to test locally:\n    python src/lichess_bot.py --dry-run\n")
        sys.exit(1)

    bot = LichessBot(
        token=args.token,
        use_practical=args.practical,
        bot_rating=args.rating,
        dry_run=args.dry_run,
    )
    bot.start_bot_event_loop()
