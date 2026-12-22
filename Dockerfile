# Multi-stage production container for Human-Move Chess Predictor
FROM python:3.13-slim

# Prevent Python from writing .pyc and enable unbuffered output
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# Install system dependencies & Stockfish binary for Stage 8 practical ranking
RUN apt-get update && apt-get install -y --no-install-recommends \
    stockfish \
    curl \
    && rm -rf /var/lib/apt/lists/* \
    && if [ -f /usr/games/stockfish ]; then ln -s /usr/games/stockfish /usr/local/bin/stockfish; fi

ENV PATH="/usr/games:${PATH}"

# Install Python requirements
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application and source files
COPY app/ app/
COPY src/ src/
COPY PROJECT.md .

# Ensure checkpoints directory exists and copy model weights
RUN mkdir -p checkpoints
COPY checkpoints/ checkpoints/

# Expose FastAPI port
EXPOSE 8000

# Healthcheck
HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8000/api/health || exit 1

# Start Uvicorn ASGI server
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
