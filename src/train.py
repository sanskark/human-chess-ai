"""Stage 5: Train ResNet Policy Network on human chess moves.

Conventions (per PROJECT.md):
- ResNet policy net: input conv, 6-10 residual blocks, 64-128 channels, linear head.
- Cross-entropy vs human move. AdamW, one-cycle LR, mixed precision, checkpoint each epoch.
- Never load full dataset into memory. Stream and shard.
"""

from dataclasses import dataclass, asdict
import json
import logging
from pathlib import Path
import random
import sys
import time
from typing import Iterator, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

project_root = str(Path(__file__).resolve().parent.parent)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.model import ChessResNet, ModelConfig

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


@dataclass
class TrainConfig:
    """Configuration for ResNet policy training."""
    train_dir: str = "data/processed/train"
    val_dir: str = "data/processed/val"
    checkpoint_dir: str = "checkpoints"
    channels: int = 64
    num_res_blocks: int = 6
    batch_size: int = 256
    max_lr: float = 3e-3
    weight_decay: float = 1e-4
    epochs: int = 5
    mixed_precision: bool = True
    max_train_shards: Optional[int] = None  # Optional shard cap for fast runs
    shard_offset: int = 0                  # Start training from this shard index
    max_val_shards: Optional[int] = 1      # Cap validation to 1 shard (50k pos) for fast epochs
    resume_path: Optional[str] = None      # Path to checkpoint to resume weights from
    random_seed: int = 42
    device: str = "auto"


class ShardBatchIterator:
    """Stream batches from a collection of .npz shards without holding all in memory.

    Design choice: Loads one 50,000-position shard into RAM, iterates over batches,
    and unloads it before opening the next shard, keeping RAM footprint < 250 MB.
    """

    def __init__(
        self,
        shard_paths: List[Path],
        batch_size: int = 256,
        shuffle_shards: bool = True,
        shuffle_within_shard: bool = True,
    ):
        self.shard_paths = list(shard_paths)
        self.batch_size = batch_size
        self.shuffle_shards = shuffle_shards
        self.shuffle_within_shard = shuffle_within_shard

    def __iter__(self) -> Iterator[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        paths = list(self.shard_paths)
        if self.shuffle_shards:
            random.shuffle(paths)

        for path in paths:
            data = np.load(path)
            boards_np = data["boards"]  # (N, 18, 8, 8) uint8
            moves_np = data["moves"]    # (N,) int16
            ratings_np = data["ratings"]# (N,) float32

            n_samples = len(moves_np)
            indices = np.arange(n_samples)
            if self.shuffle_within_shard:
                np.random.shuffle(indices)

            for start_idx in range(0, n_samples, self.batch_size):
                batch_idx = indices[start_idx : start_idx + self.batch_size]
                b_boards = torch.from_numpy(boards_np[batch_idx].astype(np.float32))
                b_ratings = torch.from_numpy(ratings_np[batch_idx].astype(np.float32))
                b_targets = torch.from_numpy(moves_np[batch_idx].astype(np.int64))
                yield b_boards, b_ratings, b_targets


def evaluate_model(
    model: nn.Module,
    val_shards: List[Path],
    device: torch.device,
    batch_size: int = 512,
    max_shards: Optional[int] = None,
) -> dict:
    """Evaluate loss, top-1, and top-3 accuracy on validation shards."""
    model.eval()
    total_loss = 0.0
    top1_correct = 0
    top3_correct = 0
    total_samples = 0

    eval_shards = val_shards[:max_shards] if max_shards else val_shards
    iterator = ShardBatchIterator(eval_shards, batch_size=batch_size, shuffle_shards=False, shuffle_within_shard=False)

    with torch.no_grad():
        for boards, ratings, targets in iterator:
            boards = boards.to(device)
            ratings = ratings.to(device)
            targets = targets.to(device)

            logits = model(boards, ratings)
            loss = F.cross_entropy(logits, targets)

            b_size = targets.size(0)
            total_loss += loss.item() * b_size
            total_samples += b_size

            # Top-1 accuracy
            preds = logits.argmax(dim=-1)
            top1_correct += (preds == targets).sum().item()

            # Top-3 accuracy
            _, top3_preds = logits.topk(3, dim=-1)
            top3_correct += (top3_preds == targets.unsqueeze(1)).any(dim=-1).sum().item()

    avg_loss = total_loss / total_samples if total_samples > 0 else 0.0
    top1_acc = (top1_correct / total_samples) * 100.0 if total_samples > 0 else 0.0
    top3_acc = (top3_correct / total_samples) * 100.0 if total_samples > 0 else 0.0

    return {
        "val_loss": avg_loss,
        "val_top1": top1_acc,
        "val_top3": top3_acc,
        "total_samples": total_samples,
    }


def train_policy_net(config: TrainConfig) -> dict:
    """Train the ResNet policy network."""
    random.seed(config.random_seed)
    np.random.seed(config.random_seed)
    torch.manual_seed(config.random_seed)

    if config.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(config.device)

    logger.info("Starting training on device: %s with config: %s", device, asdict(config))

    checkpoint_dir = Path(config.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # Shard lists
    train_shards = sorted(Path(config.train_dir).glob("shard_*.npz"))
    if config.shard_offset:
        train_shards = train_shards[config.shard_offset :]
    if config.max_train_shards:
        train_shards = train_shards[: config.max_train_shards]
    val_shards = sorted(Path(config.val_dir).glob("shard_*.npz"))

    logger.info("Found %d train shards, %d val shards", len(train_shards), len(val_shards))

    # Initialize model
    model_cfg = ModelConfig(channels=config.channels, num_res_blocks=config.num_res_blocks)
    model = ChessResNet(model_cfg).to(device)
    best_val_top1 = 0.0

    if config.resume_path and Path(config.resume_path).is_file():
        ckpt = torch.load(config.resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        best_val_top1 = ckpt.get("val_top1", 0.0)
        logger.info("Resumed weights from %s (prior best Val Top-1: %.2f%%)", config.resume_path, best_val_top1)

    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info("Initialized ChessResNet with %d trainable parameters", num_params)

    # Calculate exact total steps for OneCycleLR
    total_train_samples = sum(len(np.load(s)["moves"]) for s in train_shards)
    steps_per_epoch = (total_train_samples + config.batch_size - 1) // config.batch_size
    total_steps = steps_per_epoch * config.epochs

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.max_lr, weight_decay=config.weight_decay)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=config.max_lr,
        total_steps=total_steps,
        pct_start=0.2,
        anneal_strategy="cos",
    )

    use_cuda_amp = config.mixed_precision and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda_amp)

    best_val_top1 = 0.0
    history = []

    for epoch in range(1, config.epochs + 1):
        model.train()
        epoch_start = time.time()
        train_loss = 0.0
        train_samples = 0
        train_correct = 0

        iterator = ShardBatchIterator(
            train_shards,
            batch_size=config.batch_size,
            shuffle_shards=True,
            shuffle_within_shard=True,
        )

        pbar = tqdm(iterator, total=steps_per_epoch, desc=f"Epoch {epoch}/{config.epochs}")
        for boards, ratings, targets in pbar:
            boards = boards.to(device)
            ratings = ratings.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()

            with torch.amp.autocast("cuda", enabled=use_cuda_amp):
                logits = model(boards, ratings)
                loss = F.cross_entropy(logits, targets)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            if scheduler.last_epoch < total_steps - 1:
                scheduler.step()

            b_size = targets.size(0)
            train_loss += loss.item() * b_size
            train_samples += b_size
            train_correct += (logits.argmax(dim=-1) == targets).sum().item()

            pbar.set_postfix({
                "loss": f"{loss.item():.3f}",
                "acc": f"{(train_correct / train_samples) * 100:.1f}%",
                "lr": f"{scheduler.get_last_lr()[0]:.2e}",
            })

        train_acc = (train_correct / train_samples) * 100.0 if train_samples > 0 else 0.0
        avg_train_loss = train_loss / train_samples if train_samples > 0 else 0.0

        # Validation (capped for fast progress checks)
        val_metrics = evaluate_model(model, val_shards, device, max_shards=config.max_val_shards)
        elapsed = time.time() - epoch_start

        logger.info(
            "Epoch %d/%d (%.1fs) | Train Loss: %.4f, Acc: %.2f%% | Val Loss: %.4f, Top-1: %.2f%%, Top-3: %.2f%%",
            epoch,
            config.epochs,
            elapsed,
            avg_train_loss,
            train_acc,
            val_metrics["val_loss"],
            val_metrics["val_top1"],
            val_metrics["val_top3"],
        )

        # Checkpointing
        epoch_ckpt = checkpoint_dir / f"model_epoch_{epoch}.pt"
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": asdict(config),
            "val_top1": val_metrics["val_top1"],
        }, epoch_ckpt)

        if val_metrics["val_top1"] > best_val_top1:
            best_val_top1 = val_metrics["val_top1"]
            best_ckpt = checkpoint_dir / "best_model.pt"
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "config": asdict(config),
                "val_top1": best_val_top1,
            }, best_ckpt)
            logger.info("New best model saved to %s (Val Top-1: %.2f%%)", best_ckpt, best_val_top1)

        history.append({
            "epoch": epoch,
            "train_loss": avg_train_loss,
            "train_acc": train_acc,
            "val_loss": val_metrics["val_loss"],
            "val_top1": val_metrics["val_top1"],
            "val_top3": val_metrics["val_top3"],
            "time_seconds": elapsed,
        })

    # Save training log
    with open(checkpoint_dir / "training_history.json", "w", encoding="utf-8") as fh:
        json.dump(history, fh, indent=2)

    return {"best_val_top1": best_val_top1, "history": history}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train ResNet policy network.")
    parser.add_argument("--train-dir", default="data/processed/train", help="Train shards directory")
    parser.add_argument("--val-dir", default="data/processed/val", help="Val shards directory")
    parser.add_argument("--checkpoints", default="checkpoints", help="Directory to save checkpoints")
    parser.add_argument("--channels", type=int, default=64, help="ResNet channels (64 or 128)")
    parser.add_argument("--blocks", type=int, default=6, help="Number of residual blocks (6-10)")
    parser.add_argument("--batch-size", type=int, default=256, help="Batch size")
    parser.add_argument("--epochs", type=int, default=5, help="Epochs")
    parser.add_argument("--lr", type=float, default=3e-3, help="Max learning rate for OneCycleLR")
    parser.add_argument("--max-shards", type=int, default=None, help="Optional shard limit for fast testing")
    parser.add_argument("--shard-offset", type=int, default=0, help="Start training from this shard index")
    parser.add_argument("--max-val-shards", type=int, default=1, help="Max val shards to evaluate each epoch")
    parser.add_argument("--resume", default=None, help="Path to checkpoint to resume training from")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")

    args = parser.parse_args()
    cfg = TrainConfig(
        train_dir=args.train_dir,
        val_dir=args.val_dir,
        checkpoint_dir=args.checkpoints,
        channels=args.channels,
        num_res_blocks=args.blocks,
        batch_size=args.batch_size,
        epochs=args.epochs,
        max_lr=args.lr,
        max_train_shards=args.max_shards,
        shard_offset=args.shard_offset,
        max_val_shards=args.max_val_shards,
        resume_path=args.resume,
        random_seed=args.seed,
    )
    train_policy_net(cfg)
