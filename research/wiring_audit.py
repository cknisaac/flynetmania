"""Read the closed local-001 cohort with Python 3.11+ and print a JSON audit."""
import ast
import hashlib
import json
import math
import random
import sys
from bisect import bisect_left
from collections import Counter
from pathlib import Path
from statistics import fmean, median
from zipfile import ZipFile

ARMS = ("plastic", "shuffled", "random")
STAGES = ("familiar", "transfer")
BIAS = math.log(math.expm1(.005))
LIMIT = 1024
WIDTH = 147 + 2 * LIMIT


def read(archive, key):
    """Flat view of the little-endian, contiguous numeric NPY v1 recordings."""
    data = archive.read(key + ".npy")
    if sys.byteorder != "little" or data[:8] != b"\x93NUMPY\x01\x00":
        raise ValueError("Expected a little-endian host and NPY v1")
    start = 10 + int.from_bytes(data[8:10], "little")
    header = ast.literal_eval(data[10:start].decode("ascii"))
    fmt = {"<i4": "i", "<i8": "q", "<f4": "f", "<f8": "d"}[header["descr"]]
    values = memoryview(data)[start:].cast(fmt)
    if header["fortran_order"] or len(values) != math.prod(header["shape"]):
        raise ValueError(key)
    return values


def check_projection(path, expected):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
    with ZipFile(path) as archive:
        base = read(archive, "contacts")
        edges = {i for i, x in enumerate(base) if x}
        degrees = Counter(i // 147 for i in edges)
        counts = {}
        for mix in range(818, 821):
            for kind in ("shuffled", "random"):
                name = f"{kind}_{mix}"
                matrix = read(archive, name)
                assert len(matrix) == len(base) == 79 * 147
                for j in range(147):
                    assert sorted(matrix[j::147]) == sorted(base[j::147])
                current = {i for i, x in enumerate(matrix) if x}
                if kind == "shuffled":
                    assert Counter(i // 147 for i in current) == degrees
                counts[name] = len(current & edges)
    return dict(edges=len(edges), shared_edges=counts)


def windows(codes, targets):
    # DOWN = command + 20 ms, command = (frame + 1) * 5 ms.
    for target in targets:
        center = (target - 20) // 5 - 1
        yield codes[center - 7:center + 8]


def strong(state):
    return {i for i in range(LIMIT)
            if BIAS + 14 * state[147 + i] - 5 * state[147 + LIMIT + i] >= 0}


def repeat_times(targets, judgments, downs):
    """Unscored DOWNs still in the window of a previously judged tap."""
    repeats = set()
    for i, target in enumerate(targets):
        prior = judgments[3*i + 2]
        if prior < 0:
            continue
        j = bisect_left(downs, prior + 1)
        while j < len(downs) and downs[j] <= target + 124.5:
            repeats.add(downs[j])
            j += 1
    return repeats


def training(log, codes):
    pulses = dict(zip(read(log, "pulse_ms"), read(log, "pulse"), strict=True))
    values = [0.] * LIMIT
    known = [0.] * LIMIT
    lost = {}
    losses = Counter()
    targets = read(log, "presentation")
    judged = read(log, "judgments")
    repeats = repeat_times(targets, judged, read(log, "down"))
    assert repeats.isdisjoint(pulses)
    shadow = [0.] * WIDTH
    tail = []
    last_judgment = max(pulses)
    for command in read(log, "commands"):
        code = codes[command // 5 - 1]
        reward = pulses.get(command + 20, 0.)
        before = BIAS + 14 * values[code] - 5 * known[code]
        values[code] += .7 * (reward - .01 - values[code])
        known[code] += .7 * (1 - known[code])
        after = BIAS + 14 * values[code] - 5 * known[code]
        if command + 20 not in repeats:
            q = 147 + code
            shadow[q] += .7 * (reward - .01 - shadow[q])
            shadow[q + LIMIT] += .7 * (1 - shadow[q + LIMIT])
        if after >= 0:
            lost.pop(code, None)
        elif before >= 0:
            down = command + 20
            if reward:
                reason = f"pulse {reward}"
            elif down in repeats:
                reason = "repeat"
            else:
                reason = "other empty"
            losses[reason] += 1
            lost[code] = reason
        if command + 20 > last_judgment and before >= 0 > after:
            tail.append(dict(code=code, down_ms=command + 20, last_ms=last_judgment,
                             pulse=reward, before=before, after=after))
    final = read(log, "final")
    assert list(final[147:]) == values + known
    totals = Counter(codes)
    inside = Counter(c for window in windows(codes, targets) for c in window)
    # Probability that another uniformly sampled occurrence of the same code
    # is also in a Great+ window, excluding the sampled frame itself.
    repeat = sum(n * (n - 1) / (totals[c] - 1) for c, n in inside.items() if totals[c] > 1)
    eligible = sum(n for c, n in inside.items() if totals[c] > 1)
    states = read(log, "checkpoints")
    assert list(read(log, "checkpoint_at")) == list(range(0, 2001, 250))
    snapshots = [strong(states[i:i + WIDTH]) for i in range(0, len(states), WIDTH)]
    # The last judgment can precede further commands in the recording tail.
    snapshots.append(strong(final))
    stats = dict(codes=len(totals), strong_codes=len(strong(final)),
                 repeat_purity=repeat / eligible, tail=tail, losses=dict(losses),
                 repeats=len(repeats))
    return final, snapshots, stats, lost, shadow


def local_expectation(state, codes, times):
    """Expected first DOWN per midpoint cell with the broad term removed.

    Commands are at least 14 ticks apart, so the past 13 events are disjoint.
    Only cooldowns inherited at the cell boundary can delay a first attempt.
    """
    probability = []
    for i in range(LIMIT):
        logit = BIAS + 14 * state[147 + i] - 5 * state[147 + LIMIT + i]
        probability.append(1 / (1 + math.exp(-logit)))
    taps = [0.] * len(codes)
    great = early = silent = 0.
    cell = -1
    end = -1
    for frame, code in enumerate(codes):
        down = 5 * (frame + 1) + 20
        if down + 10 > len(codes) * 5:
            break
        available = 1 - sum(taps[max(0, frame - 13):frame])
        if 2 * down > end:
            cell += 1
            end = times[cell] + times[cell + 1] if cell + 1 < len(times) else math.inf
            start = frame
            waiting = available
            no_press = 1.
        elif 0 <= frame - 14 < start:
            waiting += taps[frame - 14]
        taps[frame] = available * probability[code]
        first = waiting * probability[code]
        waiting -= first
        no_press -= first
        error = down - times[cell]
        if abs(error) <= 37.5:
            great += first
        elif error < -37.5:
            early += first
        if 2 * (down + 5) > end or down + 15 > len(codes) * 5:
            silent += no_press
    assert cell + 1 == len(times)
    return dict(great=great, early=early, silent=silent)


def evaluate(log, codes, final, snapshots, reference, lost, shadow):
    assert read(log, "final") == final
    times = read(log, "presentation")
    down = read(log, "down")
    judgments = read(log, "judgments")
    boundaries = [a + b for a, b in zip(times, times[1:])]
    first = {}
    for tap in down:
        first.setdefault(bisect_left(boundaries, 2 * tap), tap)
    hits, great, misses, silent = set(), set(), set(), set()
    for i, target in enumerate(times):
        result, tap = judgments[3*i + 1:3*i + 3]
        if i not in first:
            silent.add(i)
        if result == 5:
            misses.add(i)
        elif first.get(i) == tap:
            hits.add(i)
            if abs(tap - target) <= 37.5:
                great.add(i)
    assert silent <= misses
    assert len(times) == 400 and len(misses) == reference["misses"]
    assert len(great) / 400 == reference["first_great"]
    assert len(hits) / 400 == reference["first_hit"]
    patterns = [set(w) for w in windows(codes, times)]
    coverage = [sum(bool(w & active) for w in patterns) for active in snapshots]
    available = {i for i, w in enumerate(patterns) if w & snapshots[-1]}
    # For silent windows without a strong code, trace the last loss of
    # threshold for each formerly strong code. Count each window once.
    history = Counter()
    for i in silent - available:
        causes = sorted({lost[c] for c in patterns[i] if c in lost})
        history[",".join(causes) or "never"] += 1
    ever = snapshots[-1].union(lost)
    # Equal-width earlier DOWN band at -110 through -40 ms.
    early = [set(w) for w in windows(codes, [t - 75 for t in times])]
    shadow_codes = strong(shadow)
    stats = dict(first_great=len(great), first_hits=len(hits), misses=len(misses),
                 silent=len(silent), covered=coverage[-1], coverage_curve=coverage,
                 silent_uncovered=len(silent - available), great_covered=len(great & available),
                 ever_covered=sum(bool(w & ever) for w in patterns),
                 shadow_covered=sum(bool(w & shadow_codes) for w in patterns),
                 early=sum(bool(w & snapshots[-1]) for w in early),
                 shadow_early=sum(bool(w & shadow_codes) for w in early),
                 local_only=local_expectation(final, codes, times),
                 shadow_only=local_expectation(shadow, codes, times),
                 mean_ever_strong=fmean(len(w & ever) for w in patterns),
                 loss_causes=dict(sorted(history.items())))
    return stats, (times, hits, great, silent, available, first)


def compare(a, b):
    times, hits, great, silent, available, first = a
    other, hits_b, great_b, silent_b, available_b, first_b = b
    assert times == other
    shared = hits & hits_b
    def error_delta(i):
        return abs(first_b[i] - times[i]) - abs(first[i] - times[i])
    return dict(shared=len(shared), shared_gain=len(shared & great_b) - len(shared & great),
                median_error_delta_ms=median(map(error_delta, shared)) if shared else None,
                silent_to_great=len(silent & great_b), great_to_silent=len(great & silent_b),
                new_coverage_rescues=len(silent & great_b & (available_b - available)))


def contrast(rows, baseline):
    delta = [(row["shuffled"]["first_great"] - row[baseline]["first_great"]) / 4
             for row in rows]
    rng = random.Random(2201)
    boot = sorted(fmean(rng.choices(delta, k=len(delta))) for _ in range(10000))
    return dict(mean_pp=fmean(delta), interval_pp=[boot[249], boot[9749]],
                wins=sum(x > 0 for x in delta), ties=delta.count(0))


def audit(root):
    folder = root / "results/local-001"
    study = json.loads((folder / "study.json").read_text())
    projection = check_projection(root / "results/projection-001/states.npz",
                                  study["calibrated_inputs"])
    reference = {stage: json.loads((folder / f"{stage}.json").read_text()) for stage in STAGES}
    report = dict(projection=projection, training={}, familiar={}, transfer={}, contrasts={})
    for seed in range(2201, 2213):
        report["training"][seed] = dict(mix=818 + (seed - 2201) % 3)
        paired = {stage: {} for stage in STAGES}
        with ZipFile(folder / f"{seed}_codes.npz") as archive:
            for arm in ARMS:
                kind = "combined" if arm == "plastic" else arm
                with ZipFile(folder / f"{seed}_train_{arm}.npz") as log:
                    final, snapshots, stats, lost, shadow = training(log, read(archive, kind + "_train"))
                    report["training"][seed][arm] = stats
                for stage in STAGES:
                    codes = read(archive, kind + "_" + stage)
                    with ZipFile(folder / f"{seed}_{stage}_{arm}.npz") as log:
                        stats, events = evaluate(log, codes, final, snapshots,
                                                 reference[stage][str(seed)][arm], lost, shadow)
                    report[stage].setdefault(seed, {})[arm] = stats
                    paired[stage][arm] = events
        for stage, arms in paired.items():
            report[stage][seed]["paired"] = compare(arms["plastic"], arms["shuffled"])
    for stage in STAGES:
        report["contrasts"][stage] = {arm: contrast(report[stage].values(), arm)
                                      for arm in ("plastic", "random")}
    return report


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions to verify the archive")
    print(json.dumps(audit(Path(sys.argv[1] if len(sys.argv) > 1 else ".")), indent=2))
