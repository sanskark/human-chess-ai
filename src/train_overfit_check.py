"""Stage 5 CHECK 1: Overfit sanity check on 1,000 examples.

Verifies model capacity, loss function, and gradient flow reach ~100% top-1 accuracy
on a 1,000-sample training subset before running full training.
"""

from pathlib import Path
import random
import sys
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

project_root = str(Path(__file__).resolve().parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.model import ChessResNet, ModelConfig


def run_overfit_check(
    shard_path: str = "data/processed/train/shard_00000.npz",
    num_samples: int = 1_000,
    epochs: int = 60,
    lr: float = 1e-3,
    device_str: str = "auto",
    seed: int = 42,
) -> float:
    """Train ChessResNet on 1,000 samples to verify near-100% overfitting."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    print(f"Loading {num_samples} samples from {shard_path} onto {device}...")
    data = np.load(shard_path)
    boards = torch.from_numpy(data["boards"][:num_samples].astype(np.float32))
    moves = torch.from_numpy(data["moves"][:num_samples].astype(np.int64))
    ratings = torch.from_numpy(data["ratings"][:num_samples].astype(np.float32))

    dataset = TensorDataset(boards, ratings, moves)
    loader = DataLoader(dataset, batch_size=128, shuffle=True)

    # 6 blocks, 64 channels per PROJECT.md
    model = ChessResNet(ModelConfig(channels=64, num_res_blocks=6)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    print(f"\nTraining on {num_samples} examples for {epochs} epochs...")
    best_acc = 0.0

    for epoch in range(1, epochs + 1):
        model.train()
        total_correct = 0
        total_loss = 0.0

        for b_boards, b_ratings, b_targets in loader:
            b_boards = b_boards.to(device)
            b_ratings = b_ratings.to(device)
            b_targets = b_targets.to(device)

            optimizer.zero_grad()
            logits = model(b_boards, b_ratings)
            loss = F.cross_entropy(logits, b_targets)
            loss.backward()
            optimizer.step()

            preds = logits.argmax(dim=-1)
            total_correct += (preds == b_targets).sum().item()
            total_loss += loss.item() * len(b_targets)

        acc = (total_correct / num_samples) * 100.0
        avg_loss = total_loss / num_samples
        if acc > best_acc:
            best_acc = acc

        if epoch % 10 == 0 or epoch == epochs or acc >= 99.0:
            print(f"Epoch {epoch:3d}/{epochs} | Loss: {avg_loss:.4f} | Top-1 Accuracy: {acc:.2f}%")

        if acc >= 99.0:
            print(f"\nReached near-perfect accuracy ({acc:.2f}%) early at epoch {epoch}!")
            break

    print("\n" + "=" * 55)
    if best_acc >= 95.0:
        print(f"=== CHECK PASSED: Overfit top-1 accuracy = {best_acc:.2f}% (>= 95%) ===")
    else:
        print(f"=== CHECK FAILED: Overfit top-1 accuracy = {best_acc:.2f}% (< 95%) ===")
    print("=" * 55 + "\n")

    return best_acc


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Stage 5 Check: Overfit on 1,000 samples.")
    parser.add_argument("--shard", default="data/processed/train/shard_00000.npz", help="Path to training shard")
    parser.add_argument("--samples", type=int, default=1_000, help="Number of samples to overfit")
    parser.add_argument("--epochs", type=int, default=60, help="Number of epochs")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--device", default="auto", help="Device (cpu, cuda, auto)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")

    args = parser.parse_args()
    run_overfit_check(
        shard_path=args.shard,
        num_samples=args.samples,
        epochs=args.epochs,
        lr=args.lr,
        device_str=args.device,
        seed=args.seed,
    )
