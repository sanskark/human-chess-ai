"""Stage 1: Filter Lichess PGN games by Elo, Time Control, and Clock presence.

Streams directly from .pgn.zst or .pgn without loading full datasets into memory.
"""

from dataclasses import dataclass, asdict
import io
import logging
from pathlib import Path
import random
from typing import Iterator, Optional, TextIO, Tuple
import chess.pgn

try:
    import zstandard as zstd
except ImportError:
    zstd = None

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


@dataclass
class FilterConfig:
    """Configuration for filtering Lichess games."""
    input_path: str
    output_path: str
    min_elo: int = 1400
    max_elo: int = 1600
    min_base_time: int = 180       # Base time in seconds (e.g. 600 for >=10 min)
    max_base_time: Optional[int] = None
    allowed_events: Optional[Tuple[str, ...]] = None  # e.g. ("rapid", "classical")
    target_games: int = 200_000   # Number of matching games to collect
    require_clock: bool = True    # Require %clk comments (needed for Stage 2 time filters)
    log_interval: int = 10_000    # Progress log frequency
    random_seed: int = 42


def parse_time_control(time_control_str: Optional[str]) -> Optional[Tuple[int, int]]:
    """Parse Lichess TimeControl header (e.g., '180+2', '300+0', '600').

    Returns:
        (base_seconds, increment_seconds) or None if unparseable or untimed ('-').
    """
    if not time_control_str or time_control_str == "-" or "?" in time_control_str:
        return None

    try:
        if "+" in time_control_str:
            base_part, inc_part = time_control_str.split("+", 1)
            return int(base_part), int(inc_part)
        return int(time_control_str), 0
    except (ValueError, AttributeError):
        return None


def game_headers_match(headers: chess.pgn.Headers, config: FilterConfig) -> bool:
    """Fast check on PGN headers to reject non-matching games without parsing moves.

    Design choice: Checking headers first avoids parsing the move tree for ~90%+
    of non-matching games, drastically reducing CPU time and memory usage.
    """
    white_elo_str = headers.get("WhiteElo")
    black_elo_str = headers.get("BlackElo")

    if not white_elo_str or not black_elo_str:
        return False

    try:
        white_elo = int(white_elo_str)
        black_elo = int(black_elo_str)
    except ValueError:
        return False

    if not (config.min_elo <= white_elo <= config.max_elo):
        return False
    if not (config.min_elo <= black_elo <= config.max_elo):
        return False

    tc = parse_time_control(headers.get("TimeControl"))
    if tc is None:
        return False
    base_time, _ = tc
    if base_time < config.min_base_time:
        return False
    if config.max_base_time is not None and base_time > config.max_base_time:
        return False

    if config.allowed_events:
        event = headers.get("Event", "").lower()
        if not any(ae.lower() in event for ae in config.allowed_events):
            return False

    return True


def game_has_clock_comments(game: chess.pgn.Game) -> bool:
    """Verify that clock annotations (e.g. [%clk 0:03:00]) exist in the move list.

    Design choice: Clock checks inspect move comments so Stage 2 can filter
    positions where players were in time trouble (< 30s remaining).
    """
    for node in game.mainline():
        if hasattr(node, "clock") and node.clock() is not None:
            return True
        comments = getattr(node, "comments", None)
        if comments and any("%clk" in c for c in comments):
            return True
        comment = getattr(node, "comment", None)
        if comment and "%clk" in comment:
            return True
    return False


def open_pgn_stream(file_path: str | Path) -> Iterator[TextIO]:
    """Yield a text stream for .pgn or compressed .pgn.zst files.

    Design choice: Streaming decompression via zstandard stream_reader processes
    multi-gigabyte archives chunk-by-chunk without loading the archive into RAM.
    """
    path = Path(file_path)
    if path.suffix == ".zst":
        if zstd is None:
            raise ImportError("zstandard library is required to read .zst files.")
        with open(path, "rb") as fh:
            dctx = zstd.ZstdDecompressor()
            with dctx.stream_reader(fh) as reader:
                yield io.TextIOWrapper(reader, encoding="utf-8", errors="replace")
    else:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            yield fh


def filter_games(config: FilterConfig) -> dict:
    """Stream games from input PGN / .pgn.zst and write matching games to output PGN.

    Returns:
        Summary statistics dictionary.
    """
    random.seed(config.random_seed)
    logger.info("Starting game filter with config: %s", asdict(config))

    output_path = Path(config.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    total_scanned = 0
    header_matched = 0
    saved_games = 0

    with open(output_path, "w", encoding="utf-8") as out_file:
        for text_stream in open_pgn_stream(config.input_path):
            while saved_games < config.target_games:
                game = chess.pgn.read_game(text_stream)
                if game is None:
                    break

                total_scanned += 1
                if not game_headers_match(game.headers, config):
                    continue

                header_matched += 1

                if config.require_clock and not game_has_clock_comments(game):
                    if header_matched == 500 and saved_games == 0:
                        logger.warning(
                            "Scanned 500 header-matching games but none had %%clk comments. "
                            "Older Lichess archives (pre-2017) lack clock annotations. "
                            "If using an older dump for testing, consider --no-require-clock "
                            "or using a 2017+ dump."
                        )
                    continue

                # Write game to output PGN with headers and move comments
                exporter = chess.pgn.FileExporter(out_file, headers=True, comments=True, variations=False)
                game.accept(exporter)
                out_file.write("\n\n")

                saved_games += 1

                if saved_games % config.log_interval == 0:
                    logger.info(
                        "Progress: %d / %d saved (scanned %d, headers matched %d)",
                        saved_games,
                        config.target_games,
                        total_scanned,
                        header_matched,
                    )

    stats = {
        "total_scanned": total_scanned,
        "header_matched": header_matched,
        "saved_games": saved_games,
        "output_path": str(output_path),
    }
    logger.info("Filtering finished. Summary: %s", stats)
    return stats


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Filter Lichess games for Human-Move Chess Predictor.")
    parser.add_argument("--input", required=True, help="Path to input .pgn or .pgn.zst file")
    parser.add_argument("--output", default="data/filtered/filtered_1400_1600.pgn", help="Path to output .pgn file")
    parser.add_argument("--min-elo", type=int, default=1400, help="Minimum Elo for both players")
    parser.add_argument("--max-elo", type=int, default=1600, help="Maximum Elo for both players")
    parser.add_argument("--min-base-time", type=int, default=180, help="Minimum base time in seconds (e.g. 600 for >=10 min)")
    parser.add_argument("--max-base-time", type=int, default=None, help="Optional maximum base time in seconds")
    parser.add_argument(
        "--allowed-events",
        nargs="+",
        default=None,
        help="Optional allowed event keywords, e.g. --allowed-events rapid classical",
    )
    parser.add_argument("--target-games", type=int, default=200_000, help="Number of matching games to extract")
    parser.add_argument(
        "--no-require-clock",
        dest="require_clock",
        action="store_false",
        help="Do not require %clk comments (useful for testing on pre-2017 dumps)",
    )
    parser.set_defaults(require_clock=True)
    parser.add_argument("--seed", type=int, default=42, help="Random seed")

    args = parser.parse_args()
    cfg = FilterConfig(
        input_path=args.input,
        output_path=args.output,
        min_elo=args.min_elo,
        max_elo=args.max_elo,
        min_base_time=args.min_base_time,
        max_base_time=args.max_base_time,
        allowed_events=tuple(args.allowed_events) if args.allowed_events else None,
        target_games=args.target_games,
        require_clock=args.require_clock,
        random_seed=args.seed,
    )
    filter_games(cfg)
