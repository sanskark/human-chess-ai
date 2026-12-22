"""Unit tests for Option D: Model Quantization (INT8)."""

from pathlib import Path
import pytest
import torch

from src.quantize import (
    quantize_pytorch_model,
    benchmark_pytorch_models,
)


class TestModelQuantization:
    @pytest.fixture
    def checkpoint_available(self):
        ckpt_path = Path("checkpoints/best_model.pt")
        if not ckpt_path.is_file():
            pytest.skip("Model checkpoint not found.")
        return str(ckpt_path)

    def test_quantize_pytorch_creates_file_and_loads(self, checkpoint_available, tmp_path: Path):
        output_path = tmp_path / "test_model_int8.pt"
        result_path = quantize_pytorch_model(
            input_path=checkpoint_available,
            output_path=str(output_path),
        )

        assert result_path.exists()
        assert result_path.stat().st_size > 500_000

        # Load checkpoint and check metadata
        ckpt = torch.load(result_path, map_location="cpu", weights_only=False)
        assert ckpt.get("quantized") is True
        assert "model_state_dict" in ckpt

    def test_quantized_benchmark_parity(self, checkpoint_available, tmp_path: Path):
        output_path = tmp_path / "test_model_int8.pt"
        quantize_pytorch_model(
            input_path=checkpoint_available,
            output_path=str(output_path),
        )

        bench = benchmark_pytorch_models(
            fp32_path=checkpoint_available,
            int8_path=str(output_path),
            num_iterations=10,
        )

        assert "fp32_latency_ms" in bench
        assert "int8_latency_ms" in bench
        assert bench["top3_overlap"] >= 0.66  # High overlap between FP32 and INT8 top predictions
