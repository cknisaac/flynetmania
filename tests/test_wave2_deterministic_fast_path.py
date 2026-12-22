import numpy as np
import pytest
import torch

from synapses.pure_bio_complete_fly import PureBio139kBrain
from synapses.wave2_learning import dense_edge_matrix


@pytest.fixture(autouse=True)
def cpu_tensors():
    # NumPy-backed tensors remain on CPU even when FlyVis defaults to CUDA.
    with torch.device("cpu"):
        yield


def test_graded_partition_matches_scatter_on_cpu():
    dst = torch.tensor([0, 2, 1, 2])
    src = torch.tensor([0, 0, 1, 1])
    weights = torch.tensor([1., 2., 3., 4.])
    rates = torch.tensor([2., 3.])
    expected = torch.zeros(3, 1)
    expected.index_add_(0, dst, (rates[src] * weights)[:, None])
    result = torch.zeros_like(expected)
    for d, s, w in PureBio139kBrain._split_graded_sources(dst, src, weights, 2):
        assert d.unique().numel() == d.numel()
        result.index_add_(0, d, (rates[s] * w)[:, None])
    assert torch.equal(result, expected)


def test_graded_partition_rejects_duplicate_targets():
    with pytest.raises(ValueError, match="duplicate"):
        PureBio139kBrain._split_graded_sources(
            torch.tensor([1, 1]), torch.tensor([0, 0]), torch.ones(2), 2)


def test_dense_kc_matrix_matches_scatter_with_repeated_edges():
    dst, src = [0, 1, 1, 1], [1, 0, 0, 1]
    weights = np.array([2, 3, 4, 5], dtype=np.float32)
    x = torch.tensor([2., 3.])
    expected = torch.zeros(2)
    expected.index_add_(0, torch.tensor(dst), torch.from_numpy(weights) * x[src])
    actual = torch.mv(torch.from_numpy(dense_edge_matrix(2, dst, src, weights)), x)
    assert torch.equal(actual, expected)
