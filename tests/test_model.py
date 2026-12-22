"""Unit tests for Stage 5: ResNet Policy Network."""

import torch
import pytest

from src.model import ChessResNet, ModelConfig, ResBlock


class TestResBlock:
    def test_residual_block_shape(self):
        block = ResBlock(channels=32)
        x = torch.randn(2, 32, 8, 8)
        out = block(x)
        assert out.shape == (2, 32, 8, 8)


class TestChessResNet:
    def test_forward_pass_shape(self):
        cfg = ModelConfig(channels=32, num_res_blocks=2)
        model = ChessResNet(cfg)

        batch_size = 4
        boards = torch.randn(batch_size, 18, 8, 8)
        ratings = torch.randn(batch_size)

        logits = model(boards, ratings)
        assert logits.shape == (batch_size, 4168)

    def test_backward_gradient_flow(self):
        cfg = ModelConfig(channels=32, num_res_blocks=2)
        model = ChessResNet(cfg)

        batch_size = 2
        boards = torch.randn(batch_size, 18, 8, 8)
        ratings = torch.randn(batch_size)
        targets = torch.randint(0, 4168, (batch_size,))

        logits = model(boards, ratings)
        loss = torch.nn.functional.cross_entropy(logits, targets)
        loss.backward()

        # Check all parameters have gradients
        for name, param in model.named_parameters():
            assert param.grad is not None, f"Parameter {name} has no gradient"
            assert not torch.isnan(param.grad).any(), f"Parameter {name} gradient contains NaN"
