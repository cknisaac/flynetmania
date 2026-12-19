"""Create and validate portable song replays from the frozen sensory ladder."""
import argparse
import base64
import gzip
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from behavior.lanes import movie
from behavior.records import replay_score
from . import embodied_fly_leg as leg
from .bio_lanes_study import score_four_keys
from .sensory_ladder import ARMS, CACHE, OUT, SEEDS, SHIFT, brain, checkpoint, jon_audio, world_senses


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, data):
    with path.open("x", encoding="utf8") as stream:
        json.dump(data, stream, allow_nan=False, separators=(",", ":"))


def render_audio(seed, duration, arm):
    if arm not in ("audio", "shifted", "world"):
        return None
    pcm = jon_audio.waveform(duration, seed)
    if arm == "shifted":
        delay = SHIFT * (jon_audio.SAMPLE_RATE // 1000)
        pcm = np.pad(pcm, (delay, 0))[:len(pcm)]
    stream = io.BytesIO()
    wavfile.write(stream, jon_audio.SAMPLE_RATE, np.rint(pcm * 32767).astype(np.int16))
    return base64.b64encode(stream.getvalue()).decode("ascii")


def judgments(downs, targets):
    return [replay_score(d, t, np.empty(0, dtype=np.int64), 2).tolist()
            for d, t in zip(downs, targets, strict=True)]


def record(out, seed, arm, targets, dn, downs, ups):
    duration = len(dn)
    score = score_four_keys(seed, "song", downs, targets)
    data = dict(seed=seed, arm=arm, duration_ms=duration, phase="song", training=False,
                checkpoint=f"practice_{seed}.npz", step="after singles_train and practice",
                targets=[t.tolist() for t in targets], downs=[d.tolist() for d in downs],
                ups=[u.tolist() for u in ups], judgments=judgments(downs, targets),
                dn_ms=[np.flatnonzero(k).tolist() for k in dn.T],
                score=score, wav=render_audio(seed, duration, arm))
    save(out / f"{seed}_{arm}.json", data)
    return score


def verify(path):
    data = json.loads(path.read_text(encoding="utf8"))
    seed = data["seed"]
    _, ids, targets = movie(seed, "song")
    assert data["duration_ms"] == len(ids) * 5
    assert data["targets"] == [t.tolist() for t in targets]
    assert (path.parent / data["checkpoint"]).exists()
    downs = [np.array(d, dtype=np.int64) for d in data["downs"]]
    for d, u in zip(downs, data["ups"], strict=True):
        assert len(d) == len(u) and np.all(d <= u) and np.all(u[:-1] <= d[1:])
    assert judgments(downs, targets) == data["judgments"]
    assert score_four_keys(seed, "song", downs, targets) == data["score"]
    if data["wav"]:
        rate, samples = wavfile.read(io.BytesIO(base64.b64decode(data["wav"])))
        assert rate == 8000 and len(samples) == 8 * data["duration_ms"]
    assert data["wav"] == render_audio(seed, data["duration_ms"], data["arm"])
    return data["score"]


def populations(csr, cmap, audio, world):
    ix = cmap["rid_to_idx"]
    groups = {group: [x["idx"] for x in cmap["classic_dns"] if x["label"].startswith(group)]
              for group in ("GF", "MDN", "aDN")}
    groups["MN9_candidate"] = np.flatnonzero(csr["cell_type"] == "CB0701").tolist()
    groups["DNa03_L"] = [ix[720575940620918789]]
    groups["APL"] = [cmap["landmarks"][f"APL_{s}"] for s in "LR"]
    groups["JO_AB"] = [ix[int(r)] for r in audio["roots"]]
    relay = {b for _, b, _ in audio["jo_ammc"]} & {a for a, _, _ in audio["ammc_wed"]}
    groups["AMMC_WED_relays"] = [ix[int(r)] for r in sorted(relay) if int(r) in ix]
    groups["WED_targets"] = [ix[int(r)] for r in sorted({b for _, b, _ in audio["ammc_wed"]}) if int(r) in ix]
    for label, info in world["groups"].items():
        groups[label] = [ix[int(r)] for r in info["root_ids"]]
    for name, group in groups.items():
        if not group:
            raise ValueError(name)
    return groups


def evaluate(seed, cache, out):
    with np.load(cache / f"{seed}.npz") as f:
        raw = dict(f)
    csr = brain.load_flywire_v783_csr()
    cmap = brain.build_circuit_index_map(csr)
    roots = csr["root_ids"]
    assert np.array_equal(raw["roots"], roots)
    duration = len(raw["dn"])
    _, _, audio = jon_audio.build(roots, 0, seed)
    _, _, world = world_senses.build(roots, duration, seed + 10000)
    if seed == SEEDS[0]:
        with gzip.open(out / "auditory_paths.json.gz", "xt", encoding="utf8") as stream:
            json.dump(audio, stream, allow_nan=False)
    save(out / f"world_{seed}.json", world)
    groups = populations(csr, cmap, audio, world)
    report = dict(seed=seed, duration_ms=duration, elapsed_gpu_s=float(raw["wall"]),
                  raw_vpn=bool(raw["has_raw_vpn"]), transplanted=int(raw["edges"]),
                  checkpoint_sha256=digest(brain.COBA_STATES_NPZ), background_hz=2,
                  noise_seed=seed * 100 + 99, visual="cached bilateral song",
                  inputs=raw["input_counts"].sum(axis=0).tolist(), scores={}, rates_hz={},
                  monitor_roots={k: [str(roots[i]) for i in group] for k, group in groups.items()})
    state = checkpoint(seed)
    cp = out / f"practice_{seed}.npz"
    with cp.open("xb") as stream:
        np.savez_compressed(stream, *state)
    kl, kr, d4, targets, _, _ = brain.load_any_bilateral_stream(seed, "song")
    dn, d, u = leg.extract_coba_dn_spikes(kl, kr, d4, rng_seed=seed*100+40, init_state=state)
    scores = report["scores"]
    scores["circuit"] = record(out, seed, "circuit", targets, dn, d, u)
    def physical(arm, spikes):
        result = leg.simulate_embodied_legs(spikes.astype(np.float64), mode="compliant")
        scores[arm] = record(out, seed, arm, targets, spikes, result["downs"], result["ups"])
        print(seed, arm, scores[arm]["lazer_acc"], flush=True)
    physical("legs", dn)
    for b, arm in enumerate(ARMS):
        dn = raw["dn"][:, :, b]
        counts = raw["counts"][:, b]
        assert np.array_equal(dn.sum(axis=0), counts[cmap["dn_idxs"]])
        if b == 0:
            switches = [brain.simulate_vnc_premotor_switch(x.astype(float), brain.VNC_PREMOTOR_PARAMS)
                        for x in dn.T]
            scores["brain"] = record(out, seed, "brain", targets, dn,
                                     [s["downs"] for s in switches], [s["ups"] for s in switches])
        physical(arm, dn)
        report["rates_hz"][arm] = {k: float(counts[g].mean() * 1000 / duration)
                                   for k, g in groups.items()}
        report["rates_hz"][arm]["brain_max"] = float(counts.max() * 1000 / duration)
    for arm in scores:
        verify(out / f"{seed}_{arm}.json")
    save(out / f"metrics_{seed}.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=CACHE)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--seed", type=int, choices=SEEDS)
    p.add_argument("--verify", action="store_true")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for s in ([args.seed] if args.seed else SEEDS):
        if args.verify:
            for name in ("circuit", "legs", "brain", *ARMS):
                verify(args.out / f"{s}_{name}.json")
            print(s, "7 replays verified")
        else:
            evaluate(s, args.cache, args.out)
