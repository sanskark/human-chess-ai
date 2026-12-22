"""Option D: Model Quantization (INT8) for Low-Latency CPU Inference.

Reduces model footprint by ~75% and improves inference latency on CPU
using dynamic INT8 quantization for both PyTorch and ONNX models.
"""

from dataclasses import dataclass
from pathlib import Path
import sys
import time
from typing import Dict, Any, Tuple
import numpy as np
import torch

project_root = str(Path(__file__).resolve().parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.model import ChessResNet, ModelConfig


DEFAULT_PT_PATH = "checkpoints/best_model.pt"
DEFAULT_PT_INT8_PATH = "checkpoints/best_model_int8.pt"
DEFAULT_ONNX_PATH = "checkpoints/model.onnx"
DEFAULT_ONNX_INT8_PATH = "checkpoints/model_int8.onnx"


def quantize_pytorch_model(
    input_path: str = DEFAULT_PT_PATH,
    output_path: str = DEFAULT_PT_INT8_PATH,
) -> Path:
    """Apply dynamic INT8 quantization to PyTorch ChessResNet linear layers.

    Returns the Path to the saved quantized checkpoint.
    """
    in_p = Path(input_path)
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    if not in_p.is_file():
        raise FileNotFoundError(f"Input PyTorch model not found: {in_p}")

    checkpoint = torch.load(in_p, map_location="cpu", weights_only=False)
    cfg = checkpoint.get("config", {})
    channels = cfg.get("channels", 64)
    blocks = cfg.get("num_res_blocks", 6)

    model = ChessResNet(ModelConfig(channels=channels, num_res_blocks=blocks))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # Dynamic quantization for linear layers (supported across all CPU engines)
    quantized_model = torch.ao.quantization.quantize_dynamic(
        model,
        {torch.nn.Linear},
        dtype=torch.qint8,
    )

    # Save quantized checkpoint
    torch.save(
        {
            "model_state_dict": quantized_model.state_dict(),
            "config": cfg,
            "quantized": True,
            "quant_type": "int8_dynamic",
        },
        out_p,
    )

    orig_size = in_p.stat().st_size / (1024 * 1024)
    quant_size = out_p.stat().st_size / (1024 * 1024)
    print(f"PyTorch INT8 Quantization: {orig_size:.2f} MB -> {quant_size:.2f} MB (saved {100*(1 - quant_size/orig_size):.1f}%)")
    return out_p


def quantize_onnx_model(
    input_onnx_path: str = DEFAULT_ONNX_PATH,
    output_onnx_path: str = DEFAULT_ONNX_INT8_PATH,
) -> Path:
    """Apply dynamic INT8 quantization to ONNX model using onnxruntime.quantization."""
    in_p = Path(input_onnx_path)
    out_p = Path(output_onnx_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    if not in_p.is_file():
        raise FileNotFoundError(f"Input ONNX model not found: {in_p}")

    try:
        from onnxruntime.quantization import quantize_dynamic, QuantType
    except ImportError:
        raise ImportError(
            "onnxruntime is required for ONNX quantization. "
            "Install with: pip install onnxruntime"
        )

    quantize_dynamic(
        model_input=str(in_p),
        model_output=str(out_p),
        weight_type=QuantType.QUInt8,
    )

    orig_size = in_p.stat().st_size / (1024 * 1024)
    quant_size = out_p.stat().st_size / (1024 * 1024)
    print(f"ONNX INT8 Quantization: {orig_size:.2f} MB -> {quant_size:.2f} MB (saved {100*(1 - quant_size/orig_size):.1f}%)")
    return out_p


def benchmark_pytorch_models(
    fp32_path: str = DEFAULT_PT_PATH,
    int8_path: str = DEFAULT_PT_INT8_PATH,
    num_iterations: int = 50,
) -> Dict[str, Any]:
    """Benchmark latency and output agreement between FP32 and INT8 PyTorch models."""
    fp32_ckpt = torch.load(fp32_path, map_location="cpu", weights_only=False)
    cfg = fp32_ckpt.get("config", {})
    channels = cfg.get("channels", 64)
    blocks = cfg.get("num_res_blocks", 6)

    model_fp32 = ChessResNet(ModelConfig(channels=channels, num_res_blocks=blocks))
    model_fp32.load_state_dict(fp32_ckpt["model_state_dict"])
    model_fp32.eval()

    # Load quantized
    model_int8 = torch.ao.quantization.quantize_dynamic(
        ChessResNet(ModelConfig(channels=channels, num_res_blocks=blocks)),
        {torch.nn.Linear},
        dtype=torch.qint8,
    )
    int8_ckpt = torch.load(int8_path, map_location="cpu", weights_only=False)
    model_int8.load_state_dict(int8_ckpt["model_state_dict"])
    model_int8.eval()

    # Warmup
    dummy_b = torch.randn(1, 18, 8, 8, dtype=torch.float32)
    dummy_r = torch.tensor([0.0], dtype=torch.float32)
    with torch.no_grad():
        for _ in range(5):
            _ = model_fp32(dummy_b, dummy_r)
            _ = model_int8(dummy_b, dummy_r)

    # Benchmark FP32
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(num_iterations):
            out_fp32 = model_fp32(dummy_b, dummy_r)
    fp32_latency_ms = ((time.perf_counter() - t0) / num_iterations) * 1000.0

    # Benchmark INT8
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(num_iterations):
            out_int8 = model_int8(dummy_b, dummy_r)
    int8_latency_ms = ((time.perf_counter() - t0) / num_iterations) * 1000.0

    # Agreement check
    with torch.no_grad():
        top1_fp32 = int(torch.argmax(out_fp32, dim=-1).item())
        top1_int8 = int(torch.argmax(out_int8, dim=-1).item())
        top3_fp32 = set(torch.topk(out_fp32, 3, dim=-1).indices[0].tolist())
        top3_int8 = set(torch.topk(out_int8, 3, dim=-1).indices[0].tolist())

    return {
        "fp32_latency_ms": round(fp32_latency_ms, 2),
        "int8_latency_ms": round(int8_latency_ms, 2),
        "speedup": round(fp32_latency_ms / max(int8_latency_ms, 0.001), 2),
        "top1_match": top1_fp32 == top1_int8,
        "top3_overlap": len(top3_fp32.intersection(top3_int8)) / 3.0,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Quantize models to INT8.")
    parser.add_argument("--mode", choices=["pytorch", "onnx", "both"], default="both")
    parser.add_argument("--pt-input", default=DEFAULT_PT_PATH)
    parser.add_argument("--pt-output", default=DEFAULT_PT_INT8_PATH)
    parser.add_argument("--onnx-input", default=DEFAULT_ONNX_PATH)
    parser.add_argument("--onnx-output", default=DEFAULT_ONNX_INT8_PATH)
    args = parser.parse_args()

    if args.mode in ("pytorch", "both"):
        pt_out = quantize_pytorch_model(args.pt_input, args.pt_output)
        bench = benchmark_pytorch_models(args.pt_input, str(pt_out))
        print(f"PyTorch Benchmark: FP32 {bench['fp32_latency_ms']} ms | INT8 {bench['int8_latency_ms']} ms | Top-1 Match: {bench['top1_match']}")

    if args.mode in ("onnx", "both"):
        try:
            quantize_onnx_model(args.onnx_input, args.onnx_output)
        except Exception as e:
            print(f"ONNX Quantization skipped: {e}")
