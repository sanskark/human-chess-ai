"""Unit tests for Option 4: ONNX Export."""

from pathlib import Path
import pytest

from src.export_onnx import export_to_onnx


class TestONNXExport:
    @pytest.fixture
    def checkpoint_available(self):
        ckpt_path = Path("checkpoints/best_model.pt")
        if not ckpt_path.is_file():
            pytest.skip("Model checkpoint not found.")
        return str(ckpt_path)

    def test_export_onnx_creates_file(self, checkpoint_available, tmp_path: Path):
        output_onnx = tmp_path / "test_model.onnx"
        result_path = export_to_onnx(
            pt_checkpoint_path=checkpoint_available,
            output_onnx_path=str(output_onnx),
            verify=False,  # Skip onnxruntime requirement if not installed
        )
        assert result_path.exists()
        assert result_path.stat().st_size > 1_000_000  # Model binary > 1MB
