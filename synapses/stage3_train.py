"""Serial recorded Stage 3 study. Only generated pixels and the open training/pool maps."""
import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
import torch

from .complete_cns_boss_gauntlet import EXECUTION_ORDER
from .complete_cns_osu_benchmark import MAP_INFO
from .stage3_baseline import (fixture, encode_chart_with_tonic_gpu, extract_multistrip_from_chart,
                              _prepare_visual, Stage3Bridge, Cord, checkpoint, create_fly,
                              save_replay, score_osu_4k)
from .stage3_verify import verify_record
from .wave2_feedback import Feedback
from .wave2_gates import world
from .wave2_streams import prepare_wave2_inputs
from .wave2_study import TRAIN_SLUGS, WEIGHT_KEYS, load_weight_state, parse_seeds, summarize_replay_metrics

__author__ = "@cknisaac"
__provenance__ = "RS-CKNISAAC-FAFB783-MANC123"


OPEN_CHARTS_DIR = Path("runs/osu-user-maps/charts")


def parse_schedule(spec: str) -> list[tuple[str, float]]:
    """Parse comma-separated `slug` (default 28.0) or `slug@speed` schedule items."""
    parts = [s.strip() for s in str(spec).split(",") if s.strip()]
    if not parts:
        raise ValueError("Expected at least one schedule item")
    schedule: list[tuple[str, float]] = []
    for part in parts:
        if "@" in part:
            tokens = part.split("@")
            if len(tokens) != 2 or not tokens[0].strip() or not tokens[1].strip():
                raise ValueError(f"Invalid schedule item: {part!r}")
            slug = tokens[0].strip()
            try:
                speed = float(tokens[1].strip())
            except ValueError as exc:
                raise ValueError(f"Invalid scroll speed in schedule item: {part!r}") from exc
        else:
            slug = part
            speed = 28.0
        if Path(slug).name != slug or "/" in slug or "\\" in slug:
            raise ValueError(f"Invalid slug in schedule item: {part!r}")
        if not math.isfinite(speed) or speed <= 0.0:
            raise ValueError(f"Scroll speed must be positive in {part!r}")
        schedule.append((slug, speed))
    return schedule


def _validate_open_slug(slug: str, *, pilot: bool = False, learn: bool = False) -> None:
    """Ensure slug is an allowed open-pool map (never blind or boss)."""
    del learn
    if slug == "unseen_human_pick" or slug in EXECUTION_ORDER:
        raise ValueError("Blind or boss chart forbidden in stage3_train")
    if pilot and slug == "fixture":
        return
    if slug in TRAIN_SLUGS or slug in MAP_INFO:
        return
    if Path(slug).name == slug and (OPEN_CHARTS_DIR / f"{slug}.osu").is_file():
        return
    raise ValueError(f"Outside training pool: {slug!r}")


def _folder_suffix(seed: int | None, scroll_speed: float, *, multi_seed: bool) -> str:
    """Build non-colliding folder suffix preserving legacy S28 / single-seed naming."""
    spd = float(scroll_speed)
    spd_suffix = f"-S{int(round(spd))}" if abs(spd - 28.0) > 1e-6 else ""
    seed_suffix = f"-s{seed}" if (seed is not None and (multi_seed or seed != 8100)) else ""
    return f"{spd_suffix}{seed_suffix}"


def finalize_key_events(fly, n_frames: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Return paired (downs, ups), closing any open holds at song end."""
    if hasattr(fly, "finalize_events"):
        downs, ups = fly.finalize_events()
    else:
        downs, ups = fly.key_events()
    end_ms = int(n_frames) * 5
    closed_downs, closed_ups = [], []
    for d, u in zip(downs, ups):
        d_arr = np.asarray(d, dtype=np.int64)
        u_arr = np.asarray(u, dtype=np.int64)
        if len(u_arr) < len(d_arr):
            close_t = max(end_ms, int(d_arr[-1])) if len(d_arr) else end_ms
            u_arr = np.append(u_arr, np.full(len(d_arr) - len(u_arr), close_t, dtype=np.int64))
        closed_downs.append(d_arr)
        closed_ups.append(u_arr)
    return closed_downs, closed_ups


def episode(root, cns, w, fly, stage, slug, step, weights=None, *, seed=None,
            folder_suffix="", scroll_speed: float = 28.0,
            max_excess_per_note: float | None = None, return_info: bool = False):
    pilot = stage == "pilot"
    learn = stage in ("train", "pilot")
    _validate_open_slug(slug, pilot=pilot, learn=learn)
    spd = float(scroll_speed)
    folder = root / f"{step:02d}-{stage}-{slug}{folder_suffix}"
    folder.mkdir()
    seed = (8100 + step if stage == "train" else 8100) if seed is None else int(seed)
    brain = fly.brain
    fly.reset(rng_seed=seed)
    if weights is not None:
        fly.set_plastic_state(weights)
    if stage == "mb_ablated":
        for meta in (brain.kc_meta, brain.aud_meta):
            brain.w_both_gpu.values()[meta["csr_pos"]] = 0
    hold_ref_ms = float(brain.t_ref_vec[brain.native_posture_i[:4], 0].mean().item())
    info = dict(stage=stage, slug=slug, step=step, seed=seed, learn=learn,
                folder=folder.name,
                config=dict(cns.config, hold_ref_ms=hold_ref_ms, body="stage3", feedback=True,
                            modeled_neck=True, song=not pilot, world=not pilot, scroll_speed=spd),
                checkpoint="checkpoint.npz",
                revision=subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip())
    print("starting", folder, flush=True)
    (folder/"config.json").write_text(json.dumps(info, indent=2))
    before = checkpoint(folder, brain, "initial")
    if weights is not None and any(k not in before or not np.array_equal(before[k], weights[k]) for k in weights):
        raise RuntimeError("Weight restoration mismatch")
    if pilot:
        chart = fixture()
        enc = encode_chart_with_tonic_gpu(chart, spd)
        inp = _prepare_visual(cns.brain_anatomy, w, brain, slug, chart, enc,
                              strips=extract_multistrip_from_chart(chart, spd),
                              scroll_speed=spd)
    else:
        inp = prepare_wave2_inputs(cns, w, slug, seed, scroll_speed=spd)
        chart = inp["chart"]
        audio = torch.from_numpy(inp["audio_spikes"]).cuda()
        senses = world(cns, inp["n_frames"]*5, seed+5000)
    n, lead = inp["n_frames"], inp["lead_in_ms"]
    judge = Feedback(chart, lead, brain.da_mode) if learn else None
    reward = None
    pulses = []
    trace = np.empty((n, 5, 12), bool)
    previous = np.zeros(4, bool)
    visual_off = stage == "visual_off"
    start = time.perf_counter()
    for f in range(n):
        t = 5*(f+1)
        j = 5*(f % 2000)
        if not pilot and j == 0:
            chunk = torch.from_numpy(senses[5*f:5*(f+2000)]).cuda()
        out = fly.step_5ms(None if visual_off else inp["vis_gpu"][f],
                           optic_tonic4=None if visual_off else inp["tonic4_signed"][f],
                           audio_5ms=None if pilot else audio[t-5:t],
                           world_senses_5ms=None if pilot else chunk[j:j+5],
                           reward_us_5ms=reward, learn=learn)
        trace[f,:,:4] = out["dn_spikes_5x4"]
        trace[f,:,4:] = out["posture_spikes_5x8"]
        if learn:
            keys = out["key_down_5x4"][-1]
            reward = judge.step(t, keys & ~previous, previous & ~keys)
            previous = keys.copy()
            if np.any(reward):
                pulses.append([t, np.asarray(reward).tolist()])
        if (f+1) % 2000 == 0:
            print(folder.name, f+1, n, round(time.perf_counter()-start, 1), flush=True)
    np.save(folder/"descending.npy", trace.reshape(-1, 12))
    (folder/"feedback.json").write_text(json.dumps(pulses))
    after = checkpoint(folder, brain, "checkpoint")
    downs, ups = finalize_key_events(fly, n)
    rates = brain.get_summary_rates()["rates_hz"][cns.brain_anatomy["cmap"]["all_dn_idxs"]]
    pre_score = score_osu_4k(chart, downs, ups, lead_in_ms=lead)
    extra = summarize_replay_metrics(chart, downs, ups, lead, pre_score)
    info.update(wall_s=time.perf_counter()-start, digest=chart.digest(),
                changed={k:int(np.count_nonzero(after[k] != before[k])) for k in before},
                runaway=int((rates > 50).sum()), peak_hz=float(rates.max()),
                rotated=score_osu_4k(chart, downs, ups, lead_in_ms=lead, rotate=True)["combined_lazer_acc"],
                accuracy=pre_score["combined_lazer_acc"], misses=pre_score["misses"],
                judgments=pre_score["judgment_counts"],
                presses=sum(map(len, downs)), pulses=len(pulses), **extra)
    if max_excess_per_note is not None:
        info["max_excess_per_note"] = float(max_excess_per_note)
    score = save_replay(folder, chart, lead, n, downs, ups, info, scroll_speed=spd)
    if score["misses"] != info["misses"]:
        raise RuntimeError("Saved replay score differs")
    with (root/"scores.jsonl").open("a") as log:
        print(json.dumps(info), file=log)
    print("verified", json.dumps(info), flush=True)
    if learn and not any(info["changed"].values()):
        raise RuntimeError("No learning detected")
    if learn and (getattr(brain, "aud_learn", None) is False or getattr(getattr(brain, "wave2", None), "aud_learn", None) is False) and (info["changed"].get("aud_w", 0) or info["changed"].get("aud_w_slow", 0)):
        raise RuntimeError("Audio weights changed while aud_learn=False")
    if not learn and any(info["changed"].values()):
        raise RuntimeError("Frozen weights changed")
    if return_info:
        return after, info
    return after


def consolidate_rest(fly, brain, rest_s: float, seed: int) -> dict:
    """Run strict dark-rest consolidation (zero external input) preserving learned weights."""
    if float(rest_s) <= 0.0:
        return {}
    n_frames = int(round(float(rest_s) * 200))
    if n_frames <= 0:
        return {}
    fly.reset(rng_seed=int(seed), reset_weights=False, reset_membrane=True)
    for _ in range(n_frames):
        fly.step_5ms(
            None,
            optic_tonic4=None,
            audio_5ms=None,
            world_senses_5ms=None,
            reward_us_5ms=None,
            learn=True,
        )
    state = brain.get_plastic_state()
    return {k: state[k] for k in WEIGHT_KEYS if k in state}


def check_live_rest(cns, w, fly, weights, *, seed: int = 8100, dur_s: float = 5.0) -> dict:
    """Run a visual-off live-audio + live-world rest check with trained weights."""
    n_frames = int(round(float(dur_s) * 200))
    n_ms = n_frames * 5
    fly.reset(rng_seed=int(seed))
    if weights is not None:
        fly.set_plastic_state(weights)
    inp = prepare_wave2_inputs(cns, w, "04_cc_omega", int(seed), max_frames=1000 + n_frames)
    audio_arr = inp["audio_spikes"][5000 : 5000 + n_ms]
    audio = torch.from_numpy(audio_arr).cuda()
    senses = world(cns, n_ms, int(seed) + 5000)
    for f in range(n_frames):
        t = 5 * (f + 1)
        j = 5 * (f % 2000)
        if j == 0:
            chunk = torch.from_numpy(senses[5 * f : 5 * (f + 2000)]).cuda()
        fly.step_5ms(
            None,
            optic_tonic4=None,
            audio_5ms=audio[t - 5 : t],
            world_senses_5ms=chunk[j : j + 5],
            reward_us_5ms=None,
            learn=False,
        )
    downs, _ = finalize_key_events(fly, n_frames)
    down_counts = [int(len(d)) for d in downs]
    rates = fly.brain.get_summary_rates()["rates_hz"][cns.brain_anatomy["cmap"]["all_dn_idxs"]]
    return dict(
        downs=down_counts,
        total_downs=int(sum(down_counts)),
        runaway=int((rates > 50).sum()),
        peak_hz=float(rates.max()),
    )


DEFAULT_BASELINE_DIR = Path("runs/stage3-baseline-004")


def _dedupe_schedule(items: list[tuple[str, float]]) -> list[tuple[str, float]]:
    seen: set[tuple[str, float]] = set()
    out: list[tuple[str, float]] = []
    for slug, spd in items:
        key = (slug, round(float(spd), 6))
        if key not in seen:
            seen.add(key)
            out.append((slug, float(spd)))
    return out


def _weights_healthy(weights: dict[str, np.ndarray], w_max: float) -> bool:
    for key in WEIGHT_KEYS:
        if key not in weights:
            return False
        arr = np.asarray(weights[key])
        if not np.all(np.isfinite(arr)):
            return False
        if arr.size and (float(arr.min()) < 0.0 or float(arr.max()) > float(w_max)):
            return False
    return True


def _load_resume_state(root: Path, multi_seed: bool) -> tuple[list[dict], set[str]]:
    progress: list[dict] = []
    completed: set[str] = set()
    prog_path = root / "progress.json"
    if prog_path.is_file():
        loaded = json.loads(prog_path.read_text(encoding="utf8"))
        if isinstance(loaded, list):
            progress = loaded
            for entry in loaded:
                fld = entry.get("folder")
                if fld:
                    completed.add(str(fld))
    scores_path = root / "scores.jsonl"
    if scores_path.is_file():
        for line in scores_path.read_text(encoding="utf8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            fld = rec.get("folder")
            if not fld:
                spd = rec.get("config", {}).get("scroll_speed", 28.0)
                sfx = _folder_suffix(rec.get("seed"), spd, multi_seed=multi_seed)
                fld = f"{int(rec['step']):02d}-{rec['stage']}-{rec['slug']}{sfx}"
            completed.add(str(fld))
    return progress, completed


def run(
    root,
    *,
    da_mode="compartment_da",
    profile="motor",
    aud_learn=True,
    seeds=(8100,),
    baseline_dir: Path | None = DEFAULT_BASELINE_DIR,
    train_schedule: list[tuple[str, float]] | None = None,
    eval_slugs: list[tuple[str, float]] | None = None,
    naive_slugs: list[tuple[str, float]] | None = None,
    rest_s: float = 0.0,
    eval_controls: bool = False,
    resume: bool = False,
    max_excess_per_note: float = 0.35,
    max_wall_hours: float = 0.0,
):
    seeds = list(seeds)
    if not seeds:
        raise ValueError("Expected at least one RNG seed")
    cc = "04_cc_omega"
    eff_train = list(train_schedule) if train_schedule is not None else [(s, 28.0) for s in TRAIN_SLUGS]
    eff_eval = (
        _dedupe_schedule(list(eval_slugs))
        if eval_slugs is not None
        else [(cc, 28.0), *((s, 28.0) for s in TRAIN_SLUGS if s != cc)]
    )
    if naive_slugs is not None:
        eff_naive = _dedupe_schedule(list(naive_slugs))
    elif eval_slugs is not None:
        eff_naive = _dedupe_schedule(eff_eval)
    else:
        eff_naive = [(cc, 28.0), *((s, 28.0) for s in TRAIN_SLUGS if s != cc)]

    for slug, _ in eff_train:
        _validate_open_slug(slug, pilot=False, learn=True)
    for slug, _ in (*eff_eval, *eff_naive):
        _validate_open_slug(slug, pilot=False, learn=False)

    if baseline_dir is not None:
        if baseline_dir.exists():
            print("verified baseline", verify_record(baseline_dir), flush=True)
        elif baseline_dir != DEFAULT_BASELINE_DIR:
            raise FileNotFoundError(f"Stage 3 baseline directory not found: {baseline_dir}")
        else:
            print(f"skipping baseline check ({baseline_dir} not found)", flush=True)

    root = Path(root)
    if resume:
        root.mkdir(parents=True, exist_ok=True)
    else:
        root.mkdir(exist_ok=False)

    cns, w = create_fly(da_mode, profile, True, aud_learn=aud_learn)
    fly = Stage3Bridge.from_wave2(cns, Cord())
    multi = len(seeds) > 1
    run_start = time.perf_counter()

    progress, completed = _load_resume_state(root, multi) if resume else ([], set())

    def _record_progress(info: dict) -> None:
        progress.append({
            "step": info["step"],
            "stage": info["stage"],
            "slug": info["slug"],
            "scroll_speed": info["config"]["scroll_speed"],
            "seed": info["seed"],
            "folder": info["folder"],
            "accuracy": info["accuracy"],
            "misses": info["misses"],
            "excess_per_note": info["excess_per_note"],
            "runaway": info["runaway"],
            "elapsed_hours": round((time.perf_counter() - run_start) / 3600.0, 4),
        })
        (root / "progress.json").write_text(json.dumps(progress, indent=2), encoding="utf8")

    def play(stage, slug, step, weights=None, *, seed=None, scroll_speed: float = 28.0,
             guard_excess: float | None = None):
        suffix = _folder_suffix(seed, scroll_speed, multi_seed=multi)
        folder_name = f"{step:02d}-{stage}-{slug}{suffix}"
        if resume and folder_name in completed:
            print("skipping completed", root / folder_name, flush=True)
            return None, None
        folder_path = root / folder_name
        if resume and folder_path.exists():
            shutil.rmtree(folder_path)
        after, info = episode(
            root, cns, w, fly, stage, slug, step, weights,
            seed=seed, folder_suffix=suffix, scroll_speed=scroll_speed,
            max_excess_per_note=guard_excess, return_info=True,
        )
        completed.add(folder_name)
        _record_progress(info)
        return after, info

    train_seed = seeds[0]
    play("pilot", "fixture", 0, seed=train_seed)

    pre_naive_targets = [(cc, 28.0)] if (eval_slugs is None and naive_slugs is None) else []
    if not pre_naive_targets and any(s == cc and abs(spd - 28.0) < 1e-6 for s, spd in eff_naive):
        pre_naive_targets = [(cc, 28.0)]
    naive_ran: set[tuple[str, float]] = set()
    for slug, spd in pre_naive_targets:
        for eval_seed in seeds:
            play("naive", slug, 0, seed=eval_seed, scroll_speed=spd)
        naive_ran.add((slug, round(spd, 6)))

    weights = None
    last_train_step = len(eff_train)
    halted_diverged = False
    if resume:
        latest_path = root / "latest_weights.npz"
        healthy_path = root / "last_healthy_weights.npz"
        trained_path = root / "trained.npz"
        if (root / "divergence_halt.json").is_file():
            halted_diverged = True
            halt_data = json.loads((root / "divergence_halt.json").read_text(encoding="utf8"))
            if healthy_path.is_file():
                weights = load_weight_state(healthy_path)
            elif latest_path.is_file():
                weights = load_weight_state(latest_path)
            if "last_healthy_step" in halt_data:
                last_train_step = int(halt_data["last_healthy_step"])
            else:
                train_steps = [int(p["step"]) for p in progress if p.get("stage") == "train"]
                if train_steps:
                    last_train_step = max(train_steps)
        elif trained_path.is_file():
            weights = load_weight_state(trained_path)
        elif latest_path.is_file():
            weights = load_weight_state(latest_path)
        elif healthy_path.is_file():
            weights = load_weight_state(healthy_path)

    eval_reserve_h = min(0.5, 0.25 * float(max_wall_hours)) if float(max_wall_hours) > 0.0 else 0.0
    if not halted_diverged:
        completed_train_steps = 0
        for step, (slug, spd) in enumerate(eff_train, 1):
            if float(max_wall_hours) > 0.0:
                elapsed_h = (time.perf_counter() - run_start) / 3600.0
                if elapsed_h >= float(max_wall_hours) - eval_reserve_h:
                    print(
                        f"WALL BUDGET REACHED ({elapsed_h:.3f}h >= {float(max_wall_hours) - eval_reserve_h:.3f}h); "
                        "stopping training loop before frozen evals",
                        flush=True,
                    )
                    last_train_step = completed_train_steps
                    break
            after, info = play(
                "train", slug, step, weights, seed=train_seed + step,
                scroll_speed=spd, guard_excess=max_excess_per_note,
            )
            if info is None:
                completed_train_steps = step
                last_train_step = step
                continue
            w_max = float(fly.brain.wave2.w_max)
            excess_ok = (max_excess_per_note is None) or (float(info["excess_per_note"]) <= float(max_excess_per_note))
            healthy = (info["runaway"] == 0) and excess_ok and _weights_healthy(after, w_max)
            if not healthy:
                print(
                    f"DIVERGENCE GUARD TRIGGERED at step={step} ({slug}@S{spd}): "
                    f"runaway={info['runaway']} excess_per_note={info['excess_per_note']:.4f} "
                    f"max={max_excess_per_note}",
                    flush=True,
                )
                healthy_path = root / "last_healthy_weights.npz"
                restored = False
                if healthy_path.is_file():
                    weights = load_weight_state(healthy_path)
                    restored = True
                halt_rec = dict(
                    step=step,
                    slug=slug,
                    scroll_speed=spd,
                    runaway=info["runaway"],
                    excess_per_note=info["excess_per_note"],
                    max_excess_per_note=max_excess_per_note,
                    weights_healthy=_weights_healthy(after, w_max),
                    restored_from_last_healthy=restored,
                    last_healthy_step=completed_train_steps,
                )
                (root / "divergence_halt.json").write_text(json.dumps(halt_rec, indent=2), encoding="utf8")
                last_train_step = completed_train_steps
                break
            if float(rest_s) > 0.0:
                rest_weights = consolidate_rest(fly, fly.brain, float(rest_s), seed=train_seed + 10000 + step)
                weights = rest_weights if rest_weights else after
            else:
                weights = after
            np.savez_compressed(root / "latest_weights.npz", **weights)
            np.savez_compressed(root / "last_healthy_weights.npz", **weights)
            completed_train_steps = step
            last_train_step = step
            if float(max_wall_hours) > 0.0:
                elapsed_h = (time.perf_counter() - run_start) / 3600.0
                print(f"elapsed={elapsed_h:.3f}h / max_wall_hours={float(max_wall_hours):.3f}h", flush=True)

    if weights is not None:
        np.savez_compressed(root / "trained.npz", **weights)

    eval_naive_inline = (eval_slugs is None and naive_slugs is None)
    for slug, spd in eff_eval:
        for eval_seed in seeds:
            play("frozen", slug, last_train_step, weights, seed=eval_seed, scroll_speed=spd)
            if eval_naive_inline and (slug, round(spd, 6)) not in naive_ran:
                play("naive", slug, 0, seed=eval_seed, scroll_speed=spd)
        if eval_naive_inline:
            naive_ran.add((slug, round(spd, 6)))

    for slug, spd in eff_naive:
        if (slug, round(spd, 6)) in naive_ran:
            continue
        for eval_seed in seeds:
            play("naive", slug, 0, seed=eval_seed, scroll_speed=spd)
        naive_ran.add((slug, round(spd, 6)))

    if eval_controls:
        for eval_seed in seeds:
            play("mb_ablated", cc, last_train_step, weights, seed=eval_seed, scroll_speed=28.0)
            play("visual_off", cc, last_train_step, weights, seed=eval_seed, scroll_speed=28.0)
        live_rest_path = root / "live_rest_check.json"
        if not (resume and live_rest_path.is_file()):
            live_rest = check_live_rest(cns, w, fly, weights, seed=train_seed, dur_s=5.0)
            live_rest_path.write_text(json.dumps(live_rest, indent=2), encoding="utf8")
            print("live_rest_check", json.dumps(live_rest), flush=True)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--da-mode", choices=["compartment_da", "global_da"], default="compartment_da")
    p.add_argument("--profile", choices=["original", "motor", "mb_necessity"], default="motor")
    p.add_argument("--no-aud-learn", action="store_true", help="Disable auditory edge plasticity (aud_learn=False)")
    p.add_argument(
        "--seeds", type=parse_seeds, default=[8100],
        help="Comma-separated evaluation noise RNG seeds (first seed trains the fly once; all seeds evaluate naive/frozen)",
    )
    p.add_argument(
        "--baseline-dir", type=Path, default=DEFAULT_BASELINE_DIR,
        help="Optional Stage 3 baseline record directory to verify before training",
    )
    p.add_argument("--no-baseline", action="store_true", help="Skip baseline record verification")
    p.add_argument(
        "--train-schedule", type=parse_schedule, default=None,
        help="Comma-separated slug[@speed] training schedule (defaults to 1-pass TRAIN_SLUGS at S=28)",
    )
    p.add_argument(
        "--eval-slugs", type=parse_schedule, default=None,
        help="Comma-separated slug[@speed] frozen evaluation targets",
    )
    p.add_argument(
        "--naive-slugs", type=parse_schedule, default=None,
        help="Comma-separated slug[@speed] naive baseline targets",
    )
    p.add_argument("--rest-s", type=float, default=0.0, help="Dark-rest consolidation seconds between training episodes")
    p.add_argument(
        "--eval-controls", action="store_true",
        help="Run mb_ablated, visual_off, and 5 s trained live-rest check on 04_cc_omega@28",
    )
    p.add_argument("--resume", action="store_true", help="Resume an existing run directory from latest_weights.npz")
    p.add_argument("--max-excess-per-note", type=float, default=0.35, help="Training divergence guard threshold")
    p.add_argument("--max-wall-hours", type=float, default=0.0, help="Optional wall-clock budget in hours (0 = unlimited)")
    return p


if __name__ == "__main__":
    args = build_parser().parse_args()
    name = args.name
    if Path(name).name != name or not name.startswith("stage3-train-"):
        raise ValueError("Use a new stage3-train- run name")
    run(Path("runs")/name, da_mode=args.da_mode, profile=args.profile,
        aud_learn=not args.no_aud_learn, seeds=args.seeds,
        baseline_dir=None if args.no_baseline else args.baseline_dir,
        train_schedule=args.train_schedule, eval_slugs=args.eval_slugs,
        naive_slugs=args.naive_slugs, rest_s=args.rest_s,
        eval_controls=args.eval_controls, resume=args.resume,
        max_excess_per_note=args.max_excess_per_note,
        max_wall_hours=args.max_wall_hours)
