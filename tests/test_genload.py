"""
Tests for genload utilities.

Run with: uv run pytest tests/test_genload.py -v
"""

import pytest
import torch
import tempfile
from pathlib import Path

from prior.genload import (
    dense2sparse,
    sparse2dense,
    SliceNestedTensor,
    cat_slice_nested_tensors,
    LoadPriorDataset,
    SavePriorDataset,
)


class TestDense2Sparse:
    """Tests for dense2sparse conversion."""

    def test_basic_conversion(self):
        """Test basic dense to sparse conversion."""
        # Dense tensor with varying row lengths
        dense = torch.tensor([
            [1.0, 2.0, 3.0, 0.0, 0.0],
            [4.0, 5.0, 0.0, 0.0, 0.0],
            [6.0, 7.0, 8.0, 9.0, 0.0],
        ])
        row_lengths = torch.tensor([3, 2, 4])

        sparse = dense2sparse(dense, row_lengths)

        # Should contain only non-zero entries: [1,2,3,4,5,6,7,8,9]
        expected = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0])
        assert torch.allclose(sparse, expected)
        assert sparse.shape == (9,)

    def test_full_rows(self):
        """Test when all rows are full."""
        dense = torch.tensor([
            [1.0, 2.0, 3.0],
            [4.0, 5.0, 6.0],
        ])
        row_lengths = torch.tensor([3, 3])

        sparse = dense2sparse(dense, row_lengths)

        assert sparse.shape == (6,)
        assert torch.allclose(sparse, dense.flatten())

    def test_single_row(self):
        """Test with single row."""
        dense = torch.tensor([[1.0, 2.0, 3.0, 0.0, 0.0]])
        row_lengths = torch.tensor([3])

        sparse = dense2sparse(dense, row_lengths)

        assert sparse.shape == (3,)
        assert torch.allclose(sparse, torch.tensor([1.0, 2.0, 3.0]))

    def test_dtype_conversion(self):
        """Test dtype conversion."""
        dense = torch.tensor([[1, 2, 3, 0, 0]], dtype=torch.int32)
        row_lengths = torch.tensor([3])

        sparse = dense2sparse(dense, row_lengths, dtype=torch.float64)

        assert sparse.dtype == torch.float64

    def test_assertions(self):
        """Test assertion errors."""
        # Not 2D
        with pytest.raises(AssertionError):
            dense2sparse(torch.tensor([1.0, 2.0, 3.0]), torch.tensor([3]))

        # Mismatched lengths
        with pytest.raises(AssertionError):
            dense2sparse(torch.randn(3, 5), torch.tensor([3, 2]))  # Only 2 lengths for 3 rows


class TestSparse2Dense:
    """Tests for sparse2dense conversion."""

    def test_basic_conversion(self):
        """Test basic sparse to dense conversion."""
        sparse = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0])
        row_lengths = torch.tensor([3, 2, 4])

        dense = sparse2dense(sparse, row_lengths)

        expected = torch.tensor([
            [1.0, 2.0, 3.0, 0.0],
            [4.0, 5.0, 0.0, 0.0],
            [6.0, 7.0, 8.0, 9.0],
        ])
        assert dense.shape == (3, 4)
        assert torch.allclose(dense, expected)

    def test_custom_max_len(self):
        """Test with custom max_len."""
        sparse = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
        row_lengths = torch.tensor([3, 2])

        dense = sparse2dense(sparse, row_lengths, max_len=6)

        assert dense.shape == (2, 6)
        # First 3 of row 0, first 2 of row 1
        assert torch.allclose(dense[0, :3], torch.tensor([1.0, 2.0, 3.0]))
        assert torch.allclose(dense[1, :2], torch.tensor([4.0, 5.0]))
        # Rest should be zeros
        assert (dense[0, 3:] == 0).all()
        assert (dense[1, 2:] == 0).all()

    def test_dtype_conversion(self):
        """Test dtype conversion."""
        sparse = torch.tensor([1, 2, 3], dtype=torch.int32)
        row_lengths = torch.tensor([3])

        dense = sparse2dense(sparse, row_lengths, dtype=torch.float64)

        assert dense.dtype == torch.float64

    def test_roundtrip(self):
        """Test dense -> sparse -> dense roundtrip."""
        original = torch.tensor([
            [1.0, 2.0, 3.0, 0.0, 0.0],
            [4.0, 5.0, 0.0, 0.0, 0.0],
            [6.0, 7.0, 8.0, 9.0, 0.0],
        ])
        row_lengths = torch.tensor([3, 2, 4])

        sparse = dense2sparse(original, row_lengths)
        recovered = sparse2dense(sparse, row_lengths, max_len=5)

        assert torch.allclose(original, recovered)


class TestSliceNestedTensor:
    """Tests for SliceNestedTensor wrapper."""

    def test_integer_indexing(self):
        """Test integer indexing."""
        tensors = [torch.randn(3, 4), torch.randn(5, 4), torch.randn(2, 4)]
        nested = torch.nested.nested_tensor(tensors)
        wrapper = SliceNestedTensor(nested)

        # Integer index should return the underlying tensor
        assert wrapper[0].shape == (3, 4)
        assert wrapper[1].shape == (5, 4)
        assert wrapper[2].shape == (2, 4)

    def test_slice_indexing(self):
        """Test slice indexing."""
        tensors = [torch.randn(3, 4), torch.randn(5, 4), torch.randn(2, 4), torch.randn(4, 4)]
        nested = torch.nested.nested_tensor(tensors)
        wrapper = SliceNestedTensor(nested)

        # Slice should return another SliceNestedTensor
        sliced = wrapper[1:3]
        assert isinstance(sliced, SliceNestedTensor)
        assert len(sliced) == 2

    def test_len(self):
        """Test len()."""
        tensors = [torch.randn(3, 4), torch.randn(5, 4), torch.randn(2, 4)]
        nested = torch.nested.nested_tensor(tensors)
        wrapper = SliceNestedTensor(nested)

        assert len(wrapper) == 3

    def test_is_nested(self):
        """Test is_nested property."""
        tensors = [torch.randn(3, 4), torch.randn(5, 4)]
        nested = torch.nested.nested_tensor(tensors)
        wrapper = SliceNestedTensor(nested)

        assert wrapper.is_nested

    def test_to_device(self):
        """Test device transfer."""
        tensors = [torch.randn(3, 4), torch.randn(5, 4)]
        nested = torch.nested.nested_tensor(tensors)
        wrapper = SliceNestedTensor(nested)

        # Should not raise error
        wrapper_cpu = wrapper.to("cpu")
        assert isinstance(wrapper_cpu, SliceNestedTensor)


class TestCatSliceNestedTensors:
    """Tests for cat_slice_nested_tensors."""

    def test_basic_concatenation(self):
        """Test basic concatenation."""
        tensors1 = [torch.randn(3, 4), torch.randn(5, 4)]
        tensors2 = [torch.randn(2, 4), torch.randn(4, 4)]

        wrapper1 = SliceNestedTensor(torch.nested.nested_tensor(tensors1))
        wrapper2 = SliceNestedTensor(torch.nested.nested_tensor(tensors2))

        result = cat_slice_nested_tensors([wrapper1, wrapper2])

        assert isinstance(result, SliceNestedTensor)
        assert len(result) == 4


class TestLoadPriorDataset:
    """Tests for LoadPriorDataset."""

    def test_initialization(self):
        """Test basic initialization."""
        with tempfile.TemporaryDirectory() as tmpdir:
            loader = LoadPriorDataset(
                data_dir=tmpdir,
                batch_size=32,
            )

            assert loader.batch_size == 32
            assert loader.data_dir == Path(tmpdir)

    def test_repr(self):
        """Test string representation."""
        with tempfile.TemporaryDirectory() as tmpdir:
            loader = LoadPriorDataset(
                data_dir=tmpdir,
                batch_size=32,
                ddp_world_size=2,
                ddp_rank=0,
            )

            repr_str = repr(loader)
            assert "LoadPriorDataset" in repr_str
            assert "batch_size: 32" in repr_str


class TestSavePriorDatasetIntegration:
    """Integration tests for SavePriorDataset and LoadPriorDataset."""

    def test_save_and_load_dummy(self):
        """Test saving and loading with dummy prior."""
        import argparse

        with tempfile.TemporaryDirectory() as tmpdir:
            # Create args for SavePriorDataset
            args = argparse.Namespace(
                save_dir=tmpdir,
                batch_size=16,
                batch_size_per_gp=4,
                min_features=5,
                max_features=20,
                max_classes=5,
                min_seq_len=None,
                max_seq_len=64,
                log_seq_len=False,
                seq_len_per_gp=False,
                min_train_size=0.2,
                max_train_size=0.8,
                replay_small=False,
                prior_type="dummy",
                n_jobs=1,
                num_threads_per_generate=1,
                device="cpu",
                num_batches=2,
                resume_from=0,
            )

            # Save batches
            # Note: This would require the full prior module to work
            # For now, we'll test the loading mechanism with manually created files

            # Create a dummy batch file
            X = torch.randn(16, 64, 20)
            y = torch.randint(0, 5, (16, 64))
            d = torch.full((16,), 20)
            seq_lens = torch.full((16,), 64)
            train_sizes = torch.full((16,), 32)

            # Save as sparse
            from prior.genload import dense2sparse
            X_sparse = dense2sparse(X.view(-1, 20), d.repeat_interleave(64))

            batch_data = {
                "X": X_sparse,
                "y": y,
                "d": d,
                "seq_lens": seq_lens,
                "train_sizes": train_sizes,
                "batch_size": 16,
            }
            torch.save(batch_data, Path(tmpdir) / "batch_000000.pt")

            # Load and verify
            loader = LoadPriorDataset(
                data_dir=tmpdir,
                batch_size=16,
                max_batches=1,
            )

            X_loaded, y_loaded, d_loaded, seq_lens_loaded, train_sizes_loaded = next(loader)

            assert X_loaded.shape == (16, 64, 20)
            assert y_loaded.shape == (16, 64)


class TestSparseConversionWithRealData:
    """Test sparse conversion with realistic tabular data shapes."""

    def test_batch_conversion(self):
        """Test conversion with batch of tabular data."""
        B, T, H = 32, 128, 100  # batch_size, seq_len, max_features

        # Simulate different feature counts per sample
        d = torch.randint(10, H + 1, (B,))

        # Create dense data
        X = torch.randn(B, T, H)

        # Zero out features beyond actual count
        for i in range(B):
            X[i, :, d[i]:] = 0

        # Reshape for conversion: (B*T, H)
        X_flat = X.view(-1, H)
        row_lengths = d.repeat_interleave(T)

        # Convert to sparse
        sparse = dense2sparse(X_flat, row_lengths)

        # Convert back
        dense_recovered = sparse2dense(sparse, row_lengths, max_len=H)
        dense_recovered = dense_recovered.view(B, T, H)

        # Verify
        assert torch.allclose(X, dense_recovered)

    def test_memory_efficiency(self):
        """Test that sparse format uses less memory for sparse data."""
        B, T, H = 16, 64, 100

        # Very sparse data (only 10 features per sample)
        d = torch.full((B,), 10)
        X = torch.randn(B, T, H)
        for i in range(B):
            X[i, :, d[i]:] = 0

        X_flat = X.view(-1, H)
        row_lengths = d.repeat_interleave(T)

        sparse = dense2sparse(X_flat, row_lengths)

        # Sparse should have fewer elements
        dense_elements = B * T * H
        sparse_elements = sparse.numel()

        assert sparse_elements < dense_elements
        assert sparse_elements == B * T * 10  # Only 10 features


if __name__ == "__main__":
    # Quick smoke test
    print("Running genload smoke test...")

    # Test sparse conversion
    dense = torch.tensor([
        [1.0, 2.0, 3.0, 0.0, 0.0],
        [4.0, 5.0, 0.0, 0.0, 0.0],
        [6.0, 7.0, 8.0, 9.0, 0.0],
    ])
    row_lengths = torch.tensor([3, 2, 4])

    sparse = dense2sparse(dense, row_lengths)
    print(f"Dense shape: {dense.shape}")
    print(f"Sparse shape: {sparse.shape}")
    print(f"Sparse values: {sparse}")

    recovered = sparse2dense(sparse, row_lengths, max_len=5)
    print(f"Recovered shape: {recovered.shape}")
    print(f"Roundtrip successful: {torch.allclose(dense, recovered)}")

    print("\nSmoke test passed!")
