"""Audit local documentary records and export only small, non-media results."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from .wave2_replay import load_replay
from .wave2_study import WEIGHT_KEYS
from .osu_mania_fly_arena import JUDGMENT_NAMES


def _fmt_pct(val):
    return f"{float(val) * 100.0:.2f}%" if val is not None else "-"


def _fmt_num(val, fmt=".2f", suffix=""):
    return f"{float(val):{fmt}}{suffix}" if val is not None else "-"


def audit(root):
    records = []
    previous = None
    naive_ref = None
    seen_train = False
    evaluating = not any(json.loads(line)["stage"] == "train"
                         for line in (root/"scores.jsonl").read_text().splitlines())
    if evaluating and (root/"trained.npz").exists():
        with np.load(root/"trained.npz", allow_pickle=False) as z:
            previous = {k: z[k].copy() for k in WEIGHT_KEYS if k in z.files}
    for line in (root/"scores.jsonl").read_text().splitlines():
        rec = json.loads(line)
        step, stage, slug = rec["step"], rec["stage"], rec["slug"]
        folder = root/f"{step:03d}-{stage}-{slug}"
        manifest = json.loads((folder/"replay.json").read_text())
        timeline = json.loads((folder/"timeline.json").read_text())
        scores = manifest["score"]
        if (not manifest["playback_verified"] or scores["combined_lazer_acc"] != rec["acc"]
                or scores["misses"] != rec["misses"]):
            raise ValueError(f"Manifest mismatch in {folder}")
        movie, ids, downs, ups = load_replay(folder)
        if len(ids) != rec["n_frames"] or list(map(len, downs)) != rec["downs"]:
            raise ValueError(f"Stream mismatch in {folder}")
        sample = movie[ids[[0, len(ids)//2, -1]]]
        if sample.shape != (3,416,416) or not np.isfinite(sample).all():
            raise ValueError("Invalid raster")
        errors, tail_errors = [], []
        counts = [0]*6
        per_key_misses = [0]*4
        last = [None]*4
        bins = {k:{"heads":0, "misses":0} for k in ("first","lt75","75to100","100to150","ge150")}
        for row in timeline:
            key = row["key"]
            t = row["start_ms"]
            gap = t-last[key] if last[key] is not None else None
            bucket = ("first" if gap is None else "lt75" if gap < 75 else
                      "75to100" if gap < 100 else "100to150" if gap < 150 else "ge150")
            last[key] = t
            bins[bucket]["heads"] += 1
            head_j = JUDGMENT_NAMES.index(row["judgment"])
            bins[bucket]["misses"] += int(head_j == 5)
            counts[head_j] += 1
            if head_j == 5:
                per_key_misses[key] += 1
            if row["offset_ms"] is not None and head_j != 5:
                errors.append(row["offset_ms"])
            if row["is_ln"]:
                tail_j = JUDGMENT_NAMES.index(row["tail_judgment"])
                counts[tail_j] += 1
                if tail_j == 5:
                    per_key_misses[key] += 1
                if row["tail_offset_ms"] is not None and tail_j != 5:
                    tail_errors.append(row["tail_offset_ms"])
        if counts != rec["judgments"] or counts[-1] != rec["misses"]:
            raise ValueError(f"Judgment mismatch in {folder}")
        rec["key_targets"] = [sum(r["key"] == k for r in timeline) for k in range(4)]
        rec["by_same_key_head_gap_ms"] = bins
        rec["median_head_ms"] = float(np.median(errors)) if errors else None
        rec["median_tail_ms"] = float(np.median(tail_errors)) if tail_errors else None
        rec["exact_keys"] = float(scores["exact_keys"])
        rec["excess_per_note"] = float(scores["excess_per_note"])
        rec["excess_presses"] = int(round(float(scores["excess_per_note"]) * int(scores["notes"])))
        rec["notes"] = int(scores["notes"])
        rec["total_downs"] = int(scores.get("total_downs", sum(map(len, downs))))
        rec["mean_dt_ms"] = (
            float(scores["mean_dt_ms"]) if scores.get("mean_dt_ms") is not None
            else (round(float(np.mean(errors)), 2) if errors else None)
        )
        rec["std_dt_ms"] = round(float(np.std(errors)), 2) if errors else None
        rec["per_key_misses"] = per_key_misses
        rec["feedback_ticks"] = len(json.loads((folder/"feedback.json").read_text()))
        stats = {}
        changed_map = rec.get("changed", {})
        with np.load(folder/"initial.npz", allow_pickle=False) as a, np.load(folder/"checkpoint.npz", allow_pickle=False) as b:
            check_names = ("kc_w", "aud_w") + tuple(
                k for k in ("kc_w_slow", "aud_w_slow") if k in a.files and k in b.files
            )
            for name in check_names:
                v = b[name]
                diff = v - a[name]
                if not np.isfinite(v).all() or v.min() < 0:
                    raise ValueError(f"Invalid {name} in {folder}")
                if (name in ("kc_w", "aud_w") or name in changed_map) and np.count_nonzero(diff) != changed_map[name]:
                    raise ValueError(f"Invalid {name} in {folder}")
                if stage == "naive":
                    if naive_ref is not None and name in naive_ref and not np.array_equal(a[name], naive_ref[name]):
                        raise ValueError(f"Inconsistent naive {name} in {folder}")
                elif previous is not None and name in previous and not np.array_equal(a[name], previous[name]):
                    raise ValueError(f"Discontinuous {name} in {folder}")
                stats[name] = dict(min=float(v.min()), max=float(v.max()), mean=float(v.mean()),
                                   zero=int((v==0).sum()), mean_abs_change=float(np.abs(diff).mean()))
            if stage == "naive":
                if naive_ref is None:
                    naive_ref = {k: a[k].copy() for k in stats}
                if not evaluating and not seen_train and previous is None:
                    previous = {k: b[k].copy() for k in stats}
            elif not evaluating and stage == "train":
                seen_train = True
                previous = {k: b[k].copy() for k in stats}
        rec["weights"] = stats
        records.append(rec)
    return records


def format_summary_table(records: list[dict]) -> str:
    """Render an episode summary table surfacing exact_keys, excess presses, timing spread, and per-key misses."""
    header = (
        "| step | stage | slug | seed | acc | exact_keys | misses | excess_presses | "
        "excess_per_note | mean_dt | std_dt | per_key_misses |"
    )
    sep = "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"
    rows = [header, sep]
    for rec in records:
        acc = rec.get("acc", rec.get("accuracy"))
        excess_presses = rec.get("excess_presses", rec.get("excess"))
        excess_per_note = rec.get("excess_per_note")
        if excess_presses is None and excess_per_note is not None and rec.get("notes"):
            excess_presses = int(round(float(excess_per_note) * int(rec["notes"])))
        rows.append(
            f"| {rec.get('step', '-')} | {rec.get('stage', '-')} | {rec.get('slug', '-')} | "
            f"{rec.get('seed', '-')} | {_fmt_pct(acc)} | {_fmt_pct(rec.get('exact_keys'))} | "
            f"{rec.get('misses', '-')} | {excess_presses if excess_presses is not None else '-'} | "
            f"{_fmt_num(excess_per_note, '.4f')} | {_fmt_num(rec.get('mean_dt_ms'), '+.2f', ' ms')} | "
            f"{_fmt_num(rec.get('std_dt_ms'), '.2f', ' ms')} | {rec.get('per_key_misses', '-')} |"
        )
    return "\n".join(rows)


def format_multiseed_table(records: list[dict]) -> str:
    """Aggregate records across seeds by (stage, slug), preserving all excess and timing columns."""
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for rec in records:
        groups[(str(rec.get("stage", "-")), str(rec.get("slug", "-")))].append(rec)
    header = (
        "| stage | slug | n_seeds | acc (mean±std) | exact_keys (mean±std) | misses (mean) | "
        "excess_presses (mean) | excess_per_note (mean) | mean_dt | std_dt | per_key_misses (mean) |"
    )
    sep = "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"
    rows = [header, sep]
    for (stage, slug), grp in groups.items():
        accs = [float(r.get("acc", r.get("accuracy"))) for r in grp if r.get("acc", r.get("accuracy")) is not None]
        exks = [float(r["exact_keys"]) for r in grp if r.get("exact_keys") is not None]
        miss = [float(r["misses"]) for r in grp if r.get("misses") is not None]
        excs = [float(r.get("excess_presses", r.get("excess"))) for r in grp if r.get("excess_presses", r.get("excess")) is not None]
        epns = [float(r["excess_per_note"]) for r in grp if r.get("excess_per_note") is not None]
        mdts = [float(r["mean_dt_ms"]) for r in grp if r.get("mean_dt_ms") is not None]
        sdts = [float(r["std_dt_ms"]) for r in grp if r.get("std_dt_ms") is not None]
        pkms = [r["per_key_misses"] for r in grp if r.get("per_key_misses") is not None]
        acc_str = f"{np.mean(accs)*100:.2f}%±{np.std(accs)*100:.2f}%" if accs else "-"
        exk_str = f"{np.mean(exks)*100:.2f}%±{np.std(exks)*100:.2f}%" if exks else "-"
        pkm_str = str([round(float(x), 1) for x in np.mean(pkms, axis=0)]) if pkms else "-"
        rows.append(
            f"| {stage} | {slug} | {len(grp)} | {acc_str} | {exk_str} | "
            f"{_fmt_num(np.mean(miss) if miss else None, '.1f')} | "
            f"{_fmt_num(np.mean(excs) if excs else None, '.1f')} | "
            f"{_fmt_num(np.mean(epns) if epns else None, '.4f')} | "
            f"{_fmt_num(np.mean(mdts) if mdts else None, '+.2f', ' ms')} | "
            f"{_fmt_num(np.mean(sdts) if sdts else None, '.2f', ' ms')} | {pkm_str} |"
        )
    return "\n".join(rows)


def format_summary_report(records: list[dict]) -> str:
    """Return full Markdown summary report (plus multi-seed aggregate when multiple seeds exist)."""
    sections = [format_summary_table(records)]
    groups: dict[tuple[str, str], int] = defaultdict(int)
    for rec in records:
        groups[(str(rec.get("stage", "-")), str(rec.get("slug", "-")))] += 1
    if any(count > 1 for count in groups.values()):
        sections.append("")
        sections.append("### Multi-Seed Aggregate")
        sections.append("")
        sections.append(format_multiseed_table(records))
    return "\n".join(sections)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--markdown", type=Path, default=None,
                   help="Optional path to write the Markdown summary table")
    args = p.parse_args()
    records = audit(args.root)
    report_md = format_summary_report(records)
    if args.output.suffix.lower() == ".md":
        with args.output.open("x", encoding="utf-8") as f:
            f.write(report_md + "\n")
    else:
        with args.output.open("x", encoding="utf-8") as f:
            json.dump(records, f, indent=2)
            f.write("\n")
    if args.markdown is not None:
        with args.markdown.open("x", encoding="utf-8") as f:
            f.write(report_md + "\n")
    print(report_md)
