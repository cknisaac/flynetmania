import numpy as np
import pytest

from synapses.pure_bio_complete_fly import PureBio139kBrain


@pytest.mark.parametrize("indices", [
    np.arange(7),
    np.zeros(8, dtype=np.int64),
    np.arange(8) - 1,
    np.arange(8) + 20,
    np.arange(8),
])
def test_native_posture_rejects_invalid_indices(indices):
    anatomy = {
        "csr_data": {"root_ids": np.arange(20)},
        "landmarks": {"dn_idxs": np.array([0, 17, 18, 19])},
    }
    with pytest.raises(ValueError):
        PureBio139kBrain(anatomy, native_posture_idxs=indices)
