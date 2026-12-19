import json

import numpy as np
import pytest

from synapses.world_senses import GROUPS, build


def roots():
    return np.array([r for group in GROUPS.values() for r, _ in group], dtype=np.int64)[::-1]


def test_world_spikes_reproducible_and_mapped():
    r = roots()
    idx, drive, audit = build(r, 4000, 42)
    idx2, drive2, audit2 = build(r, 4000, 42)
    assert np.array_equal(idx, idx2)
    assert np.array_equal(drive, drive2)
    assert audit == audit2
    assert drive.shape == (4000, len(idx))
    assert drive.dtype == np.uint8
    assert set(np.unique(drive)) == {0, 1}
    assert len(set(idx)) == len(idx) < 500
    assert not np.array_equal(drive, build(r, 4000, 43)[1])
    for group in audit["groups"].values():
        assert [str(int(r[idx[c]])) for c in group["columns"]] == group["root_ids"]
    json.dumps(audit)
    assert audit["native_path_examples"]["orn_pn_kc_apl"]
    assert set(audit["motor_path_examples"]) == {"GF", "aDN", "MDN"}


def test_world_invalid_inputs_and_empty_duration():
    r = roots()
    with pytest.raises(ValueError, match="Missing"):
        build(r[:-1], 10, 1)
    with pytest.raises(ValueError, match="Duplicate"):
        build(np.append(r, r[0]), 10, 1)
    with pytest.raises(ValueError):
        build(r, -1, 1)
    assert build(r, 0, 1)[1].shape == (0, len(r))
