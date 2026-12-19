"""Frozen v783 sensory comparison. No training or chart-derived input."""
from pathlib import Path
import argparse
import numpy as np
import torch
from . import whole_brain_139k as brain, jon_audio, world_senses

SEEDS = (7201, 7202, 7203)
ARMS = ("vision", "audio", "shifted", "world")
CACHE = Path("runs/sensory-ladder-001")
OUT = Path("results/sensory-ladder-001")
SHIFT = 187  # ms, deliberately off the 125 ms subdivision grid


def requests(audio, world):
    """Paired sensory conditions. Only the distractor arm receives non-auditory spikes."""
    n, a = audio.shape
    packed = np.zeros((n, a + world.shape[1], len(ARMS)), dtype=bool)
    packed[:, :a, 1] = audio
    packed[SHIFT:, :a, 2] = audio[:-SHIFT]
    packed[:, :a, 3] = audio
    packed[:, a:, 3] = world
    return packed


def checkpoint(seed):
    # Never fall through to the legacy training path.
    with np.load(brain.COBA_STATES_NPZ) as z:
        return tuple(z[f"s{seed}_pr_{i}"] for i in range(8))


def generate(cache=CACHE):
    cache.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    csr = brain.load_flywire_v783_csr()
    cmap = brain.build_circuit_index_map(csr)
    exc, inh = brain.split_exc_inh_csr(csr)
    inhibition = brain._to_gpu_csr(inh, device)
    roots = csr["root_ids"]
    for seed in SEEDS:
        path = cache / f"{seed}.npz"
        if path.exists():
            raise FileExistsError(path)
        weights, stats = brain.transplant_kc_mbon_weights(exc, cmap, checkpoint(seed))
        vis = brain.prepare_causal_visual_inputs(seed, "song", cmap)
        duration = 5 * vis["n_frames"]
        ai, a, _ = jon_audio.build(roots, duration, seed)
        wi, w, _ = world_senses.build(roots, duration, seed + 10000)
        indices = np.concatenate((ai, wi))
        if np.intersect1d(indices, vis["vis_idx"]).size:
            raise ValueError("Peripheral drive overlaps visual channels")
        packed = requests(a, w)
        print(seed, "starting paired arms", packed.shape, flush=True)
        result = brain.run_whole_brain_batched(
            brain._to_gpu_csr(weights, device), inhibition, cmap,
            n_frames=vis["n_frames"], bg_hz_list=[2.] * len(ARMS),
            vis_inputs_per_arm=[(vis["vis_mat"], vis["vis_idx"])] * len(ARMS),
            rng_seed=seed * 100 + 99, shared_noise=True, sensory_spikes=(indices, packed))
        np.savez_compressed(path, dn=result["dn_spikes"].astype(np.uint8),
                            counts=result["spike_counts"], indices=indices,
                            input_counts=packed.sum(axis=0), roots=roots,
                            has_raw_vpn=vis["has_raw_vpn"], edges=stats["n_edges_transplanted"],
                            wall=result["wall_s"])
        print(seed, result["wall_s"], "s", result["dn_spikes"].sum(axis=(0, 1)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    generate(parser.parse_args().cache)
