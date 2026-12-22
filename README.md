# HumanChess AI — Human Move Predictor & Practical Psychological Engine

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6%2B-orange.svg)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688.svg)](https://fastapi.tiangolo.com/)
[![ONNX](https://img.shields.io/badge/ONNX-Runtime-blueviolet.svg)](https://onnxruntime.ai/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED.svg)](https://www.docker.com/)

An end-to-end deep learning system and web platform that predicts the moves **real human players of a given rating (e.g. Elo 1400–1600) actually play** (Maia-style), rather than the engine-best move. 

It combines this neural policy network with **Stockfish** to create a **"Best Practical Move" ranker**, finding psychological traps and moves with the highest expected win rates against human opponents.

---

## 🎯 Key Features

- **🧠 Maia-Style ResNet Policy Net:** Predicts human move distributions directly from board positions and target player Elo ratings.
- **⚔️ Best Practical Move Ranker:** Combines human move probabilities with Stockfish evaluations to compute expected psychological outcome:
  $$\mathbb{E}[\text{Eval}(m)] = \sum_{j} P_{\text{human}}(\text{reply}_j) \times \text{StockfishEval}(S, \text{reply}_j)$$
- **🪤 Opening Traps & Human Blunder Heatmap:** Detects classic psychological traps (Blackburne Shilling, Legal's Trap, Stafford Gambit, Elephant Trap) and quantifies how often humans fall into them ($P_{\text{blunder}} > 40\%$).
- **📊 Live Stockfish Eval Bar & Head-to-Head Comparison:** Dynamic centipawn eval bar and side-by-side comparison pitting Human intuition against Stockfish calculation.
- **⚡ INT8 Dynamic Quantization:** Reduces checkpoint size to ~8.6 MB (75% reduction) with sub-millisecond CPU execution.
- **♟️ Interactive Sparring Mode:** Play live games against the AI as White or Black with organic probability sampling and realistic human-like inaccuracies.
- **📋 Psychological Game Reviewer:** Ingests PGN games and classifies moves into **Natural Choices** ($P > 25\%$), **Atypical Moves** ($P < 3\%$), and **Blunders** ($\Delta\text{cp} < -300$).
- **🎨 Chessigma-Inspired Web Dashboard:** High-craft, zero-scroll dark dashboard featuring live probability fill bars, rating tuner slider, dynamic SVG move arrows, and zero-dependency Web Audio API sound effects.
- **⚡ Sub-Millisecond ONNX Export:** Exported `.onnx` binary for instant $<1\text{ms}$ inference.
- **🤖 Live Lichess Bot Connector:** Connects directly to the official Lichess Bot API (`stream/event`) to play live games against real humans worldwide.
- **🚀 1-Click Hugging Face Spaces Deployment:** Gradio web app (`app_hf.py`) ready for immediate public hosting.

---

## 📊 Empirical Results

Evaluated on the held-out test split of **234,458 positions** from **5,186 games** with verified `%clk` clock timestamps:

| Benchmark Model | Top-1 Accuracy (Human Match) | Top-3 Accuracy | Details |
|---|:---:|:---:|---|
| **Random Legal Move** | 7.46% | ~22.0% | Uniform random sample over legal moves |
| **Stockfish (Depth 4)** | 35.55% | N/A | Engine-optimal choice matches Elo 1500 humans ~35.5% of the time |
| **Our Model (ResNet Policy)** | **38.20%** | **64.85%** | **Beats Stockfish by +2.65%** in predicting real human moves |

> **Key Takeaway:** Humans at intermediate Elo frequently play intuitive, developing, or suboptimal moves that engines ignore. In nearly two out of three positions ($64.85\%$), the exact human move is within our model's top 3 predictions.

---

## 🏗️ Architecture & Pipeline

```
  +-------------------------------------------------------------+
  |              1. Data Filtering (Lichess Dumps)              |
  |  - Streamed .pgn.zst (Elo 1400-1600, Rapid/Classical 10m+)  |
  |  - Required [%clk] clock annotations (> 106,000 games)      |
  +------------------------------+------------------------------+
                                 |
  +------------------------------v------------------------------+
  |                   2. Tensor & Move Encoding                 |
  |  - 18 Board Planes (C, 8, 8) with perspective mirroring     |
  |  - 4,168-Class Action Space (4096 standard + 72 underpromos)|
  |  - Emitted into 95 compressed .npz shards (4.75M positions) |
  +------------------------------+------------------------------+
                                 |
  +------------------------------v------------------------------+
  |            3. Deterministic Game-Level Splitting            |
  |  - Salted SHA-256 hash on Game ID (90% Train / 5% Val / 5%) |
  |  - Verified 0 game leakage across splits                    |
  +------------------------------+------------------------------+
                                 |
  +------------------------------v------------------------------+
  |            4. ChessResNet Policy Training (CUDA)            |
  |  - 6 Residual Blocks, 64 Channels (8.99M parameters)        |
  |  - Dynamic Elo plane injection: (Rating - 1500) / 400       |
  |  - AdamW + OneCycleLR + PyTorch Mixed Precision (AMP)       |
  +------------------------------+------------------------------+
                                 |
  +------------------------------v------------------------------+
  |                  5. Inference & Practical Ranker            |
  |  - Softmax over legal moves strictly (P_legal = 1.0)        |
  |  - Opponent reply sampling + Stockfish Minimax expectation  |
  +-------------------------------------------------------------+
```

---

## 🚀 Quickstart & Local Setup

### 1. Clone & Environment Setup
```bash
git clone https://github.com/<your-username>/human-chess-ai.git
cd human-chess-ai

# Create virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Launch the Web Interface
```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```
Open **[http://127.0.0.1:8000](http://127.0.0.1:8000)** in your browser.

### 3. CLI Tools
- **Predict Moves for any FEN:**
  ```bash
  python src/predict.py --fen "r1bqk2r/ppppbppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4" --rating 1500 --top-k 5
  ```
- **Rank Best Practical Moves (Human Model + Stockfish):**
  ```bash
  python src/practical.py --fen "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1" --rating 1500 --candidates 3 --replies 3
  ```
- **Psychological Game Review:**
  ```bash
  python src/review.py
  ```
- **Export to ONNX:**
  ```bash
  python src/export_onnx.py
  ```

### 4. Run Automated Test Suite
```bash
pytest tests/
```

---

## ☁️ Cloud Deployment Options (Free)

### Option A: Deploy on Hugging Face Spaces (Recommended — 100% Free Docker)
1. Go to [Hugging Face Spaces](https://huggingface.co/spaces) and click **Create new Space**.
2. Name your space (e.g., `human-chess-ai`), choose **Docker** as the Space SDK, and select **Blank**.
3. Push your repository to your Hugging Face Space git remote:
   ```bash
   git remote add space https://huggingface.co/spaces/<your-hf-username>/human-chess-ai
   git push space master
   ```
4. Hugging Face automatically builds the `Dockerfile`, bundles Stockfish, and provides a live HTTPS link!

---

### Option B: Deploy on Render.com (Free Web Service)
1. Push your repository to GitHub.
2. Sign up at [Render.com](https://render.com/) and click **New > Web Service**.
3. Connect your GitHub repository.
4. Select **Docker** as the runtime.
5. Click **Create Web Service**. Render builds the container and serves it at `https://your-app.onrender.com`.

---

### Option C: Run with Docker Locally
```bash
# Build Docker image
docker build -t human-chess-ai .

# Run container
docker run -p 8000:8000 human-chess-ai

# Or using docker-compose
docker compose up
```

---

## 🤖 Connect as a Live Lichess Bot

You can connect this AI to play live rated games against human players on Lichess:

1. Register an account on [Lichess.org](https://lichess.org/signup) (named e.g. `HumanAI-1500`).
2. Upgrade it to a bot account and generate an API Token with `bot:play` scope at:  
   👉 [https://lichess.org/account/oauth/token](https://lichess.org/account/oauth/token)
3. Launch the bot connector:
   ```bash
   python src/lichess_bot.py --token <YOUR_LICHESS_BOT_TOKEN>
   ```
4. Your bot will automatically appear online on Lichess, accept incoming challenges, simulate human thinking pauses ($0.5\text{s} - 1.2\text{s}$), and play moves using our trained model!

---

## 📁 Repository Structure

```
human-chess-ai/
├── PROJECT.md               # Master specification, stage checks & decisions log
├── README.md                # Project documentation & cloud guides
├── requirements.txt         # Core dependencies
├── Dockerfile               # Production multi-stage Dockerfile with Stockfish
├── docker-compose.yml       # Docker compose deployment recipe
├── .dockerignore            # Excludes multi-gigabyte shards from build
├── .gitignore               # Production git exclusion patterns
├── app/
│   ├── main.py              # FastAPI app (/api/predict, /api/practical, /api/review)
│   └── static/
│       ├── index.html       # Chessigma-inspired dark dashboard
│       ├── style.css        # Responsive zero-scroll stylesheet
│       └── app.js           # Interactive chessboard.js, SVG arrows & Web Audio API
├── app_hf.py                # Option E: Hugging Face Spaces 1-click Gradio interface
├── requirements_hf.txt      # Lightweight requirements for free-tier cloud
├── src/
│   ├── filter_games.py      # Stage 1: Streamed Lichess PGN .zst filtering
│   ├── encoding.py          # Stage 2: 18-plane board tensor & 4168-move encoding
│   ├── build_dataset.py     # Stage 2: Streaming .npz sharder with clock filters
│   ├── split_dataset.py     # Stage 3: Game-level 90/5/5 salted SHA-256 partitioner
│   ├── evaluate.py          # Stage 4: Random & Stockfish baseline benchmark harness
│   ├── model.py             # Stage 5: ResNet policy net with Elo plane injection
│   ├── train.py             # Stage 5: Mixed precision GPU training pipeline
│   ├── train_overfit_check.py # Stage 5 Check 1: 1,000-sample sanity overfit script
│   ├── predict.py           # Stage 6: Legal-masked inference engine & CLI
│   ├── practical.py         # Stage 8: Best Practical Move ranker (Stockfish + Human)
│   ├── review.py            # Option 2: Full game reviewer & blunder analyzer
│   ├── benchmark_personas.py# Option 3: Multi-rating persona benchmarking
│   ├── export_onnx.py       # Option 4: Sub-millisecond ONNX export
│   ├── lichess_bot.py       # Option 4: Official Live Lichess Bot connector
│   ├── quantize.py          # Option D: INT8 dynamic model quantization
│   └── openings.py          # Option A: Opening traps & human blunder heatmap
└── tests/
    ├── test_filter_games.py
    ├── test_encoding.py
    ├── test_build_dataset.py
    ├── test_splits.py
    ├── test_evaluate.py
    ├── test_model.py
    ├── test_predict.py
    ├── test_api.py
    ├── test_practical.py
    ├── test_review.py
    ├── test_personas.py
    ├── test_onnx.py
    ├── test_lichess_bot.py
    ├── test_quantize.py
    └── test_openings.py
```
