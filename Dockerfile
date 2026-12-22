# Production container for Human-Move Chess Predictor
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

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

# Start Uvicorn ASGI server
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
