"""Lossless, CPU-readable Wave 2 screen and key replay archives."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from behavior.lanes import Raster
from .osu_mania_fly_arena import (
    JUDGMENT_NAMES, LN_TAIL_WINDOWS, OD9_WINDOWS, _judge_window,
    DT_MS, FRAME_SIZE, HIT_Y, scroll_speed_geometry, score_osu_4k,
)


class CompactRaster:
    """Store the three distinct columns of each symmetric lane tile."""

    def __init__(self, tiles, index):
        self.tiles = tiles
        self.index = index

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        selected = self.tiles[self.index[i]]
        columns = selected[..., [0] * 12 + [1] * 8 + [2] * 64 + [1] * 8 + [0] * 12]
        return columns.swapaxes(-3, -2).reshape(*columns.shape[:-3], 416, 416)


def render_compact_movie(chart, scroll_speed: float = 28.0):
    """Compact screen renderer with the same geometry and tile IDs as render_osu_4k_movie."""
    approach_ms, speed = scroll_speed_geometry(float(scroll_speed))
    _, _, total_ms, lead = chart.aligned_targets_and_lns()
    n_frames = total_ms // DT_MS
    lane_items = {}
    for note in chart.notes:
        t_s = float(note.start_ms) + float(lead)
        t_e = float(note.end_ms) + float(lead)
        f_start = max(0, int(math.floor((t_s - approach_ms - 30.0) / DT_MS)))
        f_end = min(n_frames, int(math.ceil((t_e + 160.0 / max(speed, 0.1)) / DT_MS)) + 2)
        for f in range(f_start, f_end):
            t_f = float((f + 1) * DT_MS)
            yh = int(round(HIT_Y + speed * (t_f - t_s)))
            if note.is_ln:
                yt = int(round(HIT_Y + speed * (t_f - t_e)))
                if yh >= -17 and yt < FRAME_SIZE + 17:
                    lane_items.setdefault((f, note.lane), []).append((1, yh, yt))
            elif -17 <= yh < FRAME_SIZE + 17:
                lane_items.setdefault((f, note.lane), []).append((0, yh, yh))
    table = {(): 0}
    screen = np.zeros((n_frames, 4), dtype=np.int32)
    for (f, lane), items in lane_items.items():
        key = tuple(sorted(items))
        screen[f, lane] = table.setdefault(key, len(table))
    # Sample x=0, 12 and 20. All drawing boundaries fall on these
    # three column groups in the reference renderer.
    tiles = np.full((len(table), FRAME_SIZE, 3), 0.5, dtype=np.float32)
    tiles[:, 270:274, :] = 0.15
    for items, tile_idx in table.items():
        for kind, yh, yt in items:
            if kind == 1:
                y_top = max(0, yt)
                y_bot = min(FRAME_SIZE, yh)
                if y_bot > y_top:
                    tiles[tile_idx, y_top:y_bot, 2] = 0.80
                if -17 <= yh < FRAME_SIZE + 17:
                    tiles[tile_idx, max(0, yh - 17):min(FRAME_SIZE, yh + 17), 1:] = 1.0
                if -10 <= yt < FRAME_SIZE + 10:
                    tiles[tile_idx, max(0, yt - 10):min(FRAME_SIZE, yt + 10), 1:] = 1.0
            else:
                tiles[tile_idx, max(0, yh - 17):min(FRAME_SIZE, yh + 17), 1:] = 1.0
    index, ids = np.unique(screen, axis=0, return_inverse=True)
    return CompactRaster(tiles, index), ids.reshape(-1).astype(np.int32), lead


def _timeline(chart, downs, ups, lead):
    """Mirror the scorer's per-key matching, retaining individual judgments."""
    rows = []
    for k in range(4):
        notes = [n for n in chart.notes if n.key == k]
        d = np.asarray(downs[k], dtype=float) - lead
        u = np.asarray(ups[k], dtype=float) - lead
        pos = 0
        for i, n in enumerate(notes):
            while pos < len(d) and d[pos] < n.start_ms - OD9_WINDOWS[5]:
                pos += 1
            hit = -1
            if pos < len(d) and d[pos] <= n.start_ms + OD9_WINDOWS[4]:
                next_closer = (
                    i + 1 < len(notes)
                    and notes[i + 1].start_ms - n.start_ms < 250
                    and d[pos] > (n.start_ms + notes[i + 1].start_ms) / 2
                    and abs(d[pos] - notes[i + 1].start_ms) < abs(d[pos] - n.start_ms)
                )
                if not next_closer:
                    hit = pos
                    pos += 1
            offset = None if hit < 0 else float(d[hit] - n.start_ms)
            judgment = 5 if offset is None else _judge_window(abs(offset), OD9_WINDOWS)
            row = dict(key=k, start_ms=float(n.start_ms), end_ms=float(n.end_ms),
                       is_ln=bool(n.is_ln), down_ms=None if hit < 0 else float(d[hit] + lead),
                       offset_ms=offset, judgment=JUDGMENT_NAMES[judgment])
            if n.is_ln:
                release = float(u[hit]) if hit >= 0 and hit < len(u) else float(chart.duration_ms)
                tail_offset = release - n.end_ms
                tail = 5
                if judgment < 5 and hit >= 0 and release > d[hit]:
                    tail = _judge_window(abs(tail_offset), LN_TAIL_WINDOWS)
                row.update(tail_judgment=JUDGMENT_NAMES[tail],
                           tail_offset_ms=float(tail_offset) if judgment < 5 else None)
            rows.append(row)
    return sorted(rows, key=lambda r: (r["start_ms"], r["key"]))


def load_replay(folder: Path):
    """Open a replay for frame-by-frame playback using its exact stored raster."""
    with np.load(Path(folder) / "replay.npz", allow_pickle=False) as z:
        tiles = z["tiles"]
        bank = CompactRaster(tiles, z["index"]) if tiles.shape[-1] == 3 else Raster(tiles, z["index"])
        ids = z["ids"].copy()
        downs = [z[f"down_{k}"].copy() for k in range(4)]
        ups = [z[f"up_{k}"].copy() for k in range(4)]
    return bank, ids, downs, ups


def save_replay(folder: Path, chart, lead_in_ms, n_frames, downs, ups, metadata: dict, *, scroll_speed: float = 28.0):
    """Save and reopen a 200 Hz replay. Existing archives are protected."""
    if ("unseen_human_pick" in str(getattr(chart, "source_path", "")).lower()
            and metadata.get("stage") != "final_blind"):
        raise ValueError("Blind replay requires an already supplied final_blind chart")
    spd = float(scroll_speed)
    bank, ids, lead = render_compact_movie(chart, scroll_speed=spd)
    if int(lead) != int(lead_in_ms) or len(ids) != int(n_frames):
        raise ValueError("Replay timing does not match rendered chart")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    paths = [folder / name for name in ("replay.npz", "timeline.json", "replay.json")]
    if any(p.exists() for p in paths):
        raise FileExistsError("Replay files already exist")
    downs = [np.asarray(d, dtype=np.float64) for d in downs]
    ups = [np.asarray(u, dtype=np.float64) for u in ups]
    if len(downs) != 4 or len(ups) != 4:
        raise ValueError("Expected four key streams")
    if any(len(d) != len(u) or np.any(np.diff(d) < 0) or np.any(u < d)
           for d, u in zip(downs, ups)):
        raise ValueError("Key streams must have ordered paired down/up times")
    score = score_osu_4k(chart, downs, ups, lead_in_ms=lead)
    timeline = _timeline(chart, downs, ups, lead)
    np.savez_compressed(paths[0], tiles=bank.tiles, index=bank.index, ids=ids,
                        **{f"down_{k}": downs[k] for k in range(4)},
                        **{f"up_{k}": ups[k] for k in range(4)})
    reopened, rid, rd, ru = load_replay(folder)
    if not (np.array_equal(bank.tiles, reopened.tiles)
            and np.array_equal(bank.index, reopened.index)
            and np.array_equal(ids, rid)
            and all(np.array_equal(a, b) for a, b in zip(downs + ups, rd + ru))):
        raise RuntimeError("Replay round trip failed")
    # Every tile and index was compared above. Exercise Raster indexing at
    # representative positions without materializing every full screen.
    sample = np.unique(np.linspace(0, len(ids) - 1, min(len(ids), 32), dtype=int))
    if len(sample) and not np.array_equal(bank[ids[sample]], reopened[rid[sample]]):
        raise RuntimeError("Raster playback differs")
    if score != score_osu_4k(chart, rd, ru, lead_in_ms=lead):
        raise RuntimeError("Reopened replay score differs")
    counts = [0] * 6
    for row in timeline:
        counts[JUDGMENT_NAMES.index(row["judgment"])] += 1
        if row["is_ln"]:
            counts[JUDGMENT_NAMES.index(row["tail_judgment"])] += 1
    if counts != score["judgment_counts"]:
        raise RuntimeError("Judgment timeline differs from scorer")
    paths[1].write_text(json.dumps(timeline, indent=2), encoding="utf8")
    replay_scroll_speed = 28 if abs(spd - 28.0) < 1e-6 else spd
    paths[2].write_text(json.dumps(dict(metadata=metadata, scroll_speed=replay_scroll_speed, frame_ms=5,
        lead_in_ms=int(lead), n_frames=len(ids), score=score,
        playback_verified=True), indent=2), encoding="utf8")
    return score
