# PROJECT: Human-Move Chess Predictor

## Goal
Build a model that, given a chess position, predicts the move a human of a given
rating would most likely play (Maia-style), NOT the engine-best move.
Stage 2 adds a "best practical move" ranker that combines the human model with Stockfish.

## Rules for the AI assistant
- Work on ONE stage at a time. Do not start the next stage until I say the check passed.
- Before writing code for a stage, restate the plan in a few lines and wait for my OK.
- When you make a design choice, explain what it does and why in 1-2 sentences.
- Write small, testable functions. Add tests for every encode/decode pair.
- Never load a full dataset into memory. Stream and shard.
- Fix random seeds. Log all config values. Keep config in a dataclass.
- If a metric looks too good (top-1 accuracy above ~60%), assume a data leak and investigate.
- Do not silently change conventions listed below. Ask me first.

## Tech stack
- Python 3.11+, virtualenv
- python-chess, torch, numpy, zstandard, tqdm
- FastAPI for the API, chessboard.js for the UI (later stage)
- Stockfish binary (baseline + stage 2)

## Repo layout
```
chess-human/
  PROJECT.md
  data/            # raw + processed (gitignored)
  src/
    filter_games.py
    encoding.py        # board <-> tensor, move <-> index
    build_dataset.py
    model.py
    train.py
    evaluate.py
    predict.py
    practical.py       # stage 2
  tests/
  app/               # FastAPI + web UI
```

## Conventions (do not change without asking)
- **Board encoding:** 12 piece planes (6 types x 2 colors) + castling rights planes
  + en passant plane + side-to-move plane. Shape (C, 8, 8).
- **Mirroring:** when Black is to move, flip the board vertically and swap colors, so the
  side to move is always White ("my pieces at the bottom"). Moves are mirrored the same way.
- **Move encoding:** index = from_square * 64 + to_square (4096 classes), plus extra
  classes for promotions (underpromotions). Keep a single encode/decode function in encoding.py.
- **Rating input:** player rating as a normalized scalar (rating - 1500) / 400, fed in as an
  extra constant plane or embedding.
- **Data filters:** both players' Elo in the target band (start: 1400-1600), time control with
  base >= 180s (no bullet), clock annotations present.
- **Position filters:** skip the first 10 moves of each game; skip moves played with < 30s on the clock.
- **Splits:** split BY GAME, never by position: 90% train / 5% val / 5% test.
- **Inference:** always mask illegal moves using python-chess legal moves, then renormalize.

## Stages and checks

### Stage 1: Data filtering
- Stream a Lichess .pgn.zst monthly dump, keep matching games, write first N=200,000 to a PGN.
- CHECK: open 5 games manually; ratings and time controls match the filters.

### Stage 2: Dataset building
- Replay games, emit (board tensor, move index, rating, clock) into .npy shards.
- CHECK: decode one example back to a board + move and compare to the real game by hand.
- CHECK: tests pass for board->tensor->board and move->index->move round trips.

### Stage 3: Splits
- Assign each game to train/val/test before building shards.
- CHECK: no game id appears in more than one split.

### Stage 4: Baselines
- evaluate.py computes top-1 and top-3 accuracy on the test set.
- Baselines: random legal move; Stockfish best move (low depth, small sample).
- CHECK: baseline numbers recorded in this file under "Results".

### Stage 5: Training
- ResNet policy net: input conv, 6-10 residual blocks, 64-128 channels, linear head.
- Cross-entropy vs the human move. AdamW, one-cycle LR, mixed precision, checkpoint each epoch.
- CHECK: model overfits a 1,000-example subset to near 100% before full training.
- CHECK: after full training, beats Stockfish at matching human moves on the test set.

### Stage 6: Inference
- predict.py: FEN + rating in, top-k legal moves with probabilities out.
- CHECK: accuracy via predict.py matches evaluate.py.

### Stage 7: Interface
- CLI first, then FastAPI endpoint + web board showing top human-likely moves.

### Stage 8: Best practical move
- practical.py: take top-k human moves, score each with Stockfish, sample opponent replies
  from the human model, average the eval, rank by expected outcome.

## Results (fill in as we go)
| Item | Value |
|---|---|
| Random legal move top-1 | 7.46% (373/5000) |
| Stockfish top-1 (human match) | 35.55% (711/2000, depth 4) |
| Our model top-1 / top-3 | 36.85% / 62.45% (737/2000, 1249/2000) |

## Decisions log
(Append a line whenever a design decision is made, with the reason.)
- Stage 1: Used streaming decompression via `zstandard.ZstdDecompressor.stream_reader` so multi-gigabyte Lichess dumps are processed without decompressing to disk or holding games in memory.
- Stage 1: Filtered games to require `%clk` comments in the move list to ensure Stage 2 has clock annotations to filter positions with <30s remaining.
- Stage 1: Retained full PGN headers and move comments via `chess.pgn.FileExporter` when saving filtered games so downstream stages have complete player Elo, TimeControl, and clocks.
- Stage 1: Added `--min-base-time` (e.g. 600s for 10 min) and `--allowed-events` to filter specifically for Rapid and Classical games, rejecting fast time controls like Blitz and Bullet.
- Stage 2: Encoded board into 18 planes (18, 8, 8) stored as uint8, cutting shard disk footprint by 75% while converting to float32 on the fly.
- Stage 2: Encoded moves into a compact 4168-class action space (4096 standard moves and queen promos + 72 underpromotions: 8 files x 3 directions x 3 pieces).
- Stage 2: Applied perspective mirroring (`board.mirror()` and `move ^ 56`) when Black is to move, enabling color-invariant training from White's viewpoint.
- Stage 2: Sharded position datasets into compressed `.npz` files (50,000 positions per shard) to stream training batches without loading the full dataset into RAM.
- Stage 3: Partitioned games into 90/5/5 train/val/test splits via salted SHA-256 hash of unique Lichess game IDs, ensuring deterministic game-level separation with zero position leakage.
- Stage 4: Evaluated random baseline across legal moves and Stockfish at low search depth (depth 4) to benchmark human agreement rates against random chance and an engine.
- Stage 5: Implemented ResNet policy net with 6 residual blocks, 64 channels, constant rating plane injection, and streaming batch iterator over individual 50k shards.
- Stage 6: Implemented inference pipeline with legal move masking and softmax renormalization, mirroring Black positions so prediction is color-invariant.
- Stage 7: Built a FastAPI backend with model singleton and a Chessigma-inspired dark web interface with live probability bars, rating slider, and interactive chessboard.
- Stage 8: Implemented Best Practical Move ranker combining human model probabilities with Stockfish evaluations to rank candidate moves by psychological expected value E[V].
