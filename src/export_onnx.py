"""Option 4: ONNX Model Export for Sub-Millisecond Inference.

Converts PyTorch ChessResNet checkpoint into an optimized model.onnx binary.
"""

from pathlib import Path
import sys
import numpy as np
import torch

project_root = str(Path(__file__).resolve().parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.model import ChessResNet, ModelConfig

DEFAULT_PT_PATH = "checkpoints/best_model.pt"
DEFAULT_ONNX_PATH = "checkpoints/model.onnx"


def export_to_onnx(
    pt_checkpoint_path: str = DEFAULT_PT_PATH,
    output_onnx_path: str = DEFAULT_ONNX_PATH,
    verify: bool = True,
) -> Path:
    """Export PyTorch ChessResNet model to ONNX."""
    pt_path = Path(pt_checkpoint_path)
    onnx_path = Path(output_onnx_path)
    onnx_path.parent.mkdir(parents=True, exist_ok=True)

    if not pt_path.is_file():
        raise FileNotFoundError(f"PyTorch checkpoint not found at: {pt_path}")

    print(f"Loading weights from {pt_path}...")
    checkpoint = torch.load(pt_path, map_location="cpu", weights_only=False)
    cfg_dict = checkpoint.get("config", {})
    channels = cfg_dict.get("channels", 64)
    blocks = cfg_dict.get("num_res_blocks", 6)

    model = ChessResNet(ModelConfig(channels=channels, num_res_blocks=blocks))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # Dummy inputs for tracing: (Batch, 18, 8, 8) and (Batch,)
    dummy_boards = torch.randn(1, 18, 8, 8, dtype=torch.float32)
    dummy_ratings = torch.tensor([0.0], dtype=torch.float32)

    print(f"Exporting ONNX model to {onnx_path}...")
    torch.onnx.export(
        model,
        (dummy_boards, dummy_ratings),
        str(onnx_path),
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=["boards", "ratings"],
        output_names=["logits"],
        dynamic_axes={
            "boards": {0: "batch_size"},
            "ratings": {0: "batch_size"},
            "logits": {0: "batch_size"},
        },
    )
    print(f"ONNX export successful: {onnx_path} ({onnx_path.stat().st_size / (1024*1024):.2f} MB)")

    if verify:
        verify_onnx_export(model, onnx_path)

    return onnx_path


def verify_onnx_export(pt_model: torch.nn.Module, onnx_path: Path):
    """Verify numeric parity between PyTorch and ONNX Runtime."""
    try:
        import onnxruntime as ort
    except ImportError:
        print("onnxruntime not installed. Skipping runtime verification (pip install onnxruntime to verify).")
        return

    print("Verifying numeric parity with ONNX Runtime...")
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])

    test_boards = np.random.randn(2, 18, 8, 8).astype(np.float32)
    test_ratings = np.array([0.0, 0.5], dtype=np.float32)

    # PyTorch forward
    with torch.no_grad():
        pt_out = pt_model(torch.from_numpy(test_boards), torch.from_numpy(test_ratings)).numpy()

    # ONNX forward
    onnx_inputs = {"boards": test_boards, "ratings": test_ratings}
    onnx_out = session.run(["logits"], onnx_inputs)[0]

    max_diff = np.max(np.abs(pt_out - onnx_out))
    print(f"Max absolute discrepancy: {max_diff:.2e}")
    assert max_diff < 1e-4, f"Discrepancy too large: {max_diff}"
    print("Verification PASSED: Parity confirmed!")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Export ChessResNet to ONNX.")
    parser.add_argument("--checkpoint", default=DEFAULT_PT_PATH, help="Path to PyTorch checkpoint")
    parser.add_argument("--output", default=DEFAULT_ONNX_PATH, help="Output .onnx path")
    args = parser.parse_args()

    export_to_onnx(args.checkpoint, args.output)
