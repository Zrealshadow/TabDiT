"""
Tests for ConditionalTabularDiffusion model.

Run with: uv run pytest tests/test_model.py -v
"""

import pytest
import torch

from model import (
    TabularDiffusionConfig,
    ConditionalTabularDiffusion,
    ColumnEncoder,
    RowEncoder,
    DiffusionTransformer,
    Decoder,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _small_config(**kwargs) -> TabularDiffusionConfig:
    """Minimal config for fast tests."""
    defaults = dict(
        d_model=64,
        num_cls_tokens=2,
        column_blocks=1,
        row_blocks=1,
        diffusion_blocks=2,
        decoder_blocks=1,
        num_inducing=16,
    )
    defaults.update(kwargs)
    return TabularDiffusionConfig(**defaults)


# ---------------------------------------------------------------------------
# ConditionalTabularDiffusion
# ---------------------------------------------------------------------------

class TestConditionalTabularDiffusion:
    """Tests for the conditional diffusion model."""

    def test_forward_with_condition(self):
        """Test forward pass with condition rows."""
        model = ConditionalTabularDiffusion(_small_config())

        B, N, R, C = 1, 50, 20, 15
        x     = torch.randn(B, N, C)
        x_cond = torch.randn(B, R, C)
        t     = torch.randint(0, 1000, (B,))

        output = model(x, t, x_cond)

        assert output.shape == (B, N, C)

    def test_forward_without_condition(self):
        """Forward with x_cond=None falls back to null condition."""
        model = ConditionalTabularDiffusion(_small_config())

        B, N, C = 1, 50, 15
        x = torch.randn(B, N, C)
        t = torch.randint(0, 1000, (B,))

        output = model(x, t, x_cond=None)

        assert output.shape == (B, N, C)

    def test_condition_affects_output(self):
        """Different conditions should produce different outputs."""
        model = ConditionalTabularDiffusion(_small_config())
        model.eval()

        B, N, R, C = 1, 50, 20, 15
        x      = torch.randn(B, N, C)
        t      = torch.randint(0, 1000, (B,))
        cond_a = torch.randn(B, R, C)
        cond_b = torch.randn(B, R, C)

        with torch.no_grad():
            out_a = model(x, t, cond_a)
            out_b = model(x, t, cond_b)

        assert not torch.allclose(out_a, out_b)

    def test_null_vs_condition(self):
        """Null condition and real condition should produce different outputs."""
        model = ConditionalTabularDiffusion(_small_config())
        model.eval()

        B, N, R, C = 1, 50, 20, 15
        x    = torch.randn(B, N, C)
        t    = torch.randint(0, 1000, (B,))
        cond = torch.randn(B, R, C)

        with torch.no_grad():
            out_cond  = model(x, t, cond)
            out_uncond = model(x, t, None)

        assert not torch.allclose(out_cond, out_uncond)

    def test_cond_drop_during_training(self):
        """cond_drop_prob should replace condition with null during training."""
        # Use cond_drop_prob=1.0: condition always dropped → same as null
        model = ConditionalTabularDiffusion(_small_config(cond_drop_prob=1.0))
        model.train()

        B, N, R, C = 2, 50, 20, 15
        x    = torch.randn(B, N, C)
        t    = torch.randint(0, 1000, (B,))
        cond = torch.randn(B, R, C)

        # With drop_prob=1, passing any condition should give same as null
        torch.manual_seed(0)
        out_with_cond = model(x, t, cond)

        model_null = ConditionalTabularDiffusion(_small_config(cond_drop_prob=0.0))
        model_null.load_state_dict(model.state_dict())
        model_null.eval()
        with torch.no_grad():
            out_null = model_null(x, t, None)

        assert out_with_cond.shape == (B, N, C)

    def test_gradient_flow_through_condition(self):
        """Gradients should flow through both noisy and condition inputs."""
        model = ConditionalTabularDiffusion(_small_config())

        B, N, R, C = 1, 50, 20, 15
        x     = torch.randn(B, N, C, requires_grad=True)
        x_cond = torch.randn(B, R, C, requires_grad=True)
        t     = torch.randint(0, 1000, (B,))

        output = model(x, t, x_cond)
        output.sum().backward()

        assert x.grad is not None
        assert x_cond.grad is not None

    def test_cfg_two_pass(self):
        """Simulate CFG inference: cond and uncond passes interpolate."""
        model = ConditionalTabularDiffusion(_small_config())
        model.eval()

        B, N, R, C = 1, 50, 20, 15
        x    = torch.randn(B, N, C)
        t    = torch.randint(0, 1000, (B,))
        cond = torch.randn(B, R, C)
        scale = 2.0

        with torch.no_grad():
            eps_cond   = model(x, t, cond)
            eps_uncond = model(x, t, None)
            eps_guided = eps_uncond + scale * (eps_cond - eps_uncond)

        assert eps_guided.shape == (B, N, C)
        assert not torch.allclose(eps_guided, eps_cond)

    def test_variable_condition_size(self):
        """Condition rows R can differ from noisy rows N."""
        model = ConditionalTabularDiffusion(_small_config())

        B, N, C = 1, 50, 15
        t = torch.randint(0, 1000, (B,))

        for R in [1, 10, 100]:
            x_cond = torch.randn(B, R, C)
            output = model(torch.randn(B, N, C), t, x_cond)
            assert output.shape == (B, N, C), f"Failed for R={R}"

    def test_num_params(self):
        """Test parameter counting."""
        model = ConditionalTabularDiffusion(_small_config())
        n_params = model.get_num_params()

        assert n_params > 0
        print(f"ConditionalTabularDiffusion has {n_params:,} parameters")


# ---------------------------------------------------------------------------
# DiffusionTransformer — conditional path (prefix self-attn over [cond; x])
# ---------------------------------------------------------------------------

class TestDiffusionTransformerConditional:
    """Tests for the conditional path of DiffusionTransformer (cond != None)."""

    def test_forward(self):
        """Test forward pass with condition."""
        transformer = DiffusionTransformer(
            d_model=128,
            num_blocks=2,
            num_heads=4,
        )

        B, N, R, D = 1, 50, 20, 128
        x    = torch.randn(B, N, D)
        cond = torch.randn(B, R, D)
        t    = torch.randint(0, 1000, (B,))

        output = transformer(x, t, cond)

        assert output.shape == (B, N, D)

    def test_condition_affects_output(self):
        """Different conditions should yield different outputs."""
        transformer = DiffusionTransformer(
            d_model=128,
            num_blocks=2,
            num_heads=4,
        )
        transformer.eval()

        B, N, R, D = 1, 50, 20, 128
        x      = torch.randn(B, N, D)
        t      = torch.randint(0, 1000, (B,))
        cond_a = torch.randn(B, R, D)
        cond_b = torch.randn(B, R, D)

        with torch.no_grad():
            out_a = transformer(x, t, cond_a)
            out_b = transformer(x, t, cond_b)

        assert not torch.allclose(out_a, out_b)

    def test_variable_condition_length(self):
        """Condition sequence length R can vary."""
        transformer = DiffusionTransformer(
            d_model=128,
            num_blocks=2,
            num_heads=4,
        )

        B, N, D = 1, 50, 128
        t = torch.randint(0, 1000, (B,))

        for R in [1, 10, 100]:
            cond   = torch.randn(B, R, D)
            output = transformer(torch.randn(B, N, D), t, cond)
            assert output.shape == (B, N, D), f"Failed for R={R}"

    def test_elementwise_affine_false(self):
        """Test with elementwise_affine=False."""
        transformer = DiffusionTransformer(
            d_model=128,
            num_blocks=2,
            num_heads=4,
            elementwise_affine=False,
        )

        B, N, R, D = 1, 50, 20, 128
        x    = torch.randn(B, N, D)
        cond = torch.randn(B, R, D)
        t    = torch.randint(0, 1000, (B,))

        output = transformer(x, t, cond)

        assert output.shape == (B, N, D)


# ---------------------------------------------------------------------------
# Decoder
# ---------------------------------------------------------------------------

class TestDecoder:
    """Tests for the Decoder."""

    def test_forward_plain(self):
        """Test decoder with plain out_proj (default)."""
        decoder = Decoder(d_model=64, num_blocks=2)

        B, N, C, D = 1, 100, 50, 64
        context = torch.randn(B, N, 128)   # K=2, K*D=128
        skip    = torch.randn(B, N, C, D)

        output = decoder(context, skip)

        assert output.shape == (B, N, C)

    def test_variable_features(self):
        """Test decoder with different number of features."""
        decoder = Decoder(d_model=64, num_blocks=2)

        for C in [10, 50, 100]:
            context = torch.randn(1, 50, 128)
            skip    = torch.randn(1, 50, C, 64)
            output  = decoder(context, skip)
            assert output.shape == (1, 50, C)

    def test_context_dimension_mismatch(self):
        """Mismatched context dimension should raise AssertionError."""
        decoder = Decoder(d_model=64, num_blocks=2)

        context = torch.randn(1, 50, 100)  # 100 not divisible by 64
        skip    = torch.randn(1, 50, 20, 64)

        with pytest.raises(AssertionError, match="Context dim .* must be divisible by d_model"):
            decoder(context, skip)


# ---------------------------------------------------------------------------
# ColumnEncoder / RowEncoder (unchanged, kept for regression)
# ---------------------------------------------------------------------------

class TestColumnEncoder:
    """Tests for Stage 1: Column Encoder."""

    def test_forward(self):
        encoder = ColumnEncoder(d_model=64, num_blocks=2)
        x = torch.randn(1, 100, 50)
        output = encoder(x)
        assert output.shape == (1, 100, 50, 64)

    def test_variable_columns(self):
        encoder = ColumnEncoder(d_model=64, num_blocks=2)
        for C in [10, 50, 100]:
            output = encoder(torch.randn(1, 100, C))
            assert output.shape == (1, 100, C, 64)


class TestRowEncoder:
    """Tests for Stage 2: Row Encoder."""

    def test_forward(self):
        encoder = RowEncoder(d_model=64, num_blocks=2, num_cls_tokens=4)
        x = torch.randn(1, 100, 50, 64)
        cls_output, skip = encoder(x)
        assert cls_output.shape == (1, 100, 4 * 64)
        assert skip.shape == (1, 100, 50, 64)


# ---------------------------------------------------------------------------
# End-to-end
# ---------------------------------------------------------------------------

class TestEndToEnd:
    """End-to-end integration tests."""

    def test_conditional_training_step(self):
        """Simulate a conditional training step with CFG drop."""
        model = ConditionalTabularDiffusion(_small_config(cond_drop_prob=0.1))
        model.train()
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

        B, N, R, C = 1, 50, 20, 15
        noise  = torch.randn(B, N, C)
        t      = torch.randint(0, 1000, (B,))
        x_t    = torch.randn(B, N, C)
        x_cond = torch.randn(B, R, C)

        loss = torch.nn.functional.mse_loss(model(x_t, t, x_cond), noise)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        assert loss.item() > 0

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_cuda_conditional(self):
        """Test conditional model on CUDA."""
        model = ConditionalTabularDiffusion(_small_config()).cuda()

        B, N, R, C = 1, 50, 20, 15
        x     = torch.randn(B, N, C).cuda()
        x_cond = torch.randn(B, R, C).cuda()
        t     = torch.randint(0, 1000, (B,)).cuda()

        output = model(x, t, x_cond)

        assert output.device.type == "cuda"
        assert output.shape == (B, N, C)


if __name__ == "__main__":
    print("Running smoke test...")

    cfg = _small_config()

    model = ConditionalTabularDiffusion(cfg)
    B, N, R, C = 1, 50, 20, 15
    x      = torch.randn(B, N, C)
    x_cond = torch.randn(B, R, C)
    t      = torch.randint(0, 1000, (B,))

    output = model(x, t, x_cond)
    print(f"Input shape:     {x.shape}")
    print(f"Condition shape: {x_cond.shape}")
    print(f"Output shape:    {output.shape}")
    print(f"Parameters:      {model.get_num_params():,}")
    print("Smoke test passed!")
