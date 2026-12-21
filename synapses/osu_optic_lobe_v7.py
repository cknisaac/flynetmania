"""Phase 7 Step 1: 100% Pixels-Only, Strictly Causal *Drosophila* Optic Lobe v7 (`synapses/osu_optic_lobe_v7.py`).

Replaces single-strip `tonic4` (`tau = 15 ms`) with a multi-strip, speed-aware,
strictly causal *Drosophila* optic-lobe stack built directly on `BoxEye` (`721`
ommatidia, ZERO 45k-neuron `FlyVis` replay):

  1. **4-Strip Center-Minus-Surround `BoxEye` Projections (`build_multistrip_boxeye_projections`)**:
     - `proj_hit` (`|y - HIT_Y| <= 8.0`): crisp `13 px` receptor at the judgment line so
       `90-120 ms` jacks drop cleanly between notes.
     - `proj_pre` (`|y - (HIT_Y - 12.0)| <= 6.0`): upper edge above judgment line,
       separates tap gaps from solid LN bodies and tracks tail exit.
     - `proj_mid` (`|y - (HIT_Y - 26.0)| <= 8.0`): strictly above a centered `34 px` tap
       head (`~0.0` at tap hit, `~0.30-0.50` on LN bodies).
     - `proj_hi` (`|y - (HIT_Y - 52.0)| <= 8.0`): paired with `proj_mid` (`d_y = 26 px`)
       for `T4/T5` elementary motion detection.
     - Same-`y` inter-lane surround subtraction (`x mod 104 < 6 or > 98`) cancels both the
       `0.5` background AND the `0.15` hitline (`y = 270..274`) to `< 1e-6`.
  2. **Fast `BoxEye`-Only Multi-Strip Extractor & Cache (`extract_chart_multistrip_v7`, `ensure_all_optic_v7_caches`)**:
     - Extracts `(T, 4)` non-negative `float32` `(s_hit, s_pre, s_mid, s_hi)` at `5 ms`
       frames in 64-frame batches via `build_osu_frame_schedule` + `render_osu_frame_batch`.
     - Caches all 38 compressed `.npz` streams (`7` pool maps x `4` anchors, `2` interp maps
       x `2` speeds, `unseen_human_pick` x `6` speeds) in `runs/osu-user-maps/optic_v7/`.
  3. **Strictly Causal `@njit` Optic-Lobe Circuits (`compute_optic_v7_streams`)**:
     - **(A) `T4/T5 -> VS` Optic-Flow Speed Estimator (`estimate_vs_speed_causal`)**:
       Sub-frame interpolated time-of-flight correlation from `s_hi` to `s_mid` (`d_y = 26 px`).
     - **(B) Speed-Compensated `L1 -> Mi1/Tm3` ON-Transient (`dn4_eff`)**:
       Light causal `s_hit` smoothing + `Mi1` band-pass + causal fractional-frame `VS` delay
       so `mi1_comp` peaks at the exact same `dt` relative to `t_start` across `S = 20..30`.
     - **(C) `LC10` Bar-Length LN Hold (`> 0`) & `L2/Tm1-Tm2 OFF` Extensor-Snap (`< 0`) (`tonic4_signed`)**:
       Latches ON only when `(s_hit, s_pre, s_mid)` confirm an elongated bar (`min >= bar_thresh`
       for `>= bar_confirm_px / v_vs`), holds via speed-compensated `s_mid`/`s_pre` until
       `~22-25 ms` before `t_end`, then emits a crisp negative `L2 OFF` snap pulse (plus gentle
       falling-edge `L2 OFF` snap on tap exits when `lc10_hold == 0`).
"""
from __future__ import annotations

import math
from pathlib import Path
import time
from typing import Any

from numba import njit
import numpy as np
import torch
from flyvis.datasets.rendering.eye import BoxEye

from .osu_mania_fly_arena import (
    DT_MS,
    FRAME_SIZE,
    HIT_Y,
    LANE_TO_KEY,
    LANE_WIDTH,
    OsuChart,
    parse_osu_4k,
)
from .osu_user_pool_multispeed import (
    ANCHOR_SPEEDS,
    INTERP_SLUGS,
    INTERP_SPEEDS,
    UNSEEN_SPEED_LADDER,
    speed_tag,
)
from .osu_user_pool_trainer import (
    POOL_DIR,
    UNSEEN_MAP_PATH,
    USER_POOL_MAPS,
    build_osu_frame_schedule,
    render_osu_frame_batch,
)


# ---------------------------------------------------------------------------
# Constants & Default Optic-Lobe v7 Configuration
# ---------------------------------------------------------------------------

OPTIC_V7_DIR = Path("runs/osu-user-maps/optic_v7")

BOXEYE_EXTENT: int = 15
BOXEYE_KERNEL_SIZE: int = 13
BOXEYE_BATCH: int = 64

STRIP_NAMES: tuple[str, str, str, str] = ("s_hit", "s_pre", "s_mid", "s_hi")
STRIP_SPECS: tuple[tuple[str, float, float], ...] = (
    ("s_hit", float(HIT_Y), 8.0),
    ("s_pre", float(HIT_Y) - 12.0, 6.0),
    ("s_mid", float(HIT_Y) - 26.0, 8.0),
    ("s_hi", float(HIT_Y) - 52.0, 8.0),
)

OPTIC_V7_DEFAULT_CFG: dict[str, float] = {
    "dn4_w": 0.01,
    "l1_w": 0.132,
    "tau_raw_ms": 5.0,
    "tau_mi1_ms": 13.0,
    "vs_edge_thresh": 0.12,
    "vs_dy_px": 26.0,
    "vs_dt_min_ms": 15.0,
    "vs_dt_max_ms": 110.0,
    "vs_v_init_px_ms": 0.58,
    "vs_v_ref_px_ms": 0.5948,
    "vs_alpha": 0.25,
    "vs_v_min_px_ms": 0.30,
    "vs_v_max_px_ms": 1.00,
    "vs_comp_gain_px": 16.0,
    "bar_thresh": 0.28,
    "bar_confirm_px": 14.0,
    "mid_off_thresh": 0.18,
    "hit_off_thresh": 0.15,
    "off_strip_mix": 0.0,
    "off_delay_px": 14.0,
    "lc10_hold_base": 0.42,
    "off_pulse_amp": 0.45,
    "tau_off_snap_ms": 22.0,
    "tau_tap_off_ms": 12.0,
    "tap_off_gain": 0.80,
}


def build_optic_v7_cfg(overrides: dict[str, Any] | None = None, **kwargs: Any) -> dict[str, float]:
    """Return a copy of `OPTIC_V7_DEFAULT_CFG` updated with optional overrides."""
    cfg = dict(OPTIC_V7_DEFAULT_CFG)
    if overrides:
        for k, v in overrides.items():
            if k in cfg and v is not None:
                cfg[k] = float(v)
    for k, v in kwargs.items():
        if v is not None:
            cfg[k] = float(v)
    return cfg


# ---------------------------------------------------------------------------
# 1. 4-Strip Center-Minus-Surround BoxEye Projections
# ---------------------------------------------------------------------------

def _build_single_strip_projection(
    yx: np.ndarray,
    y_center: float,
    half_h: float,
    *,
    center_half_w: float = 22.0,
    gap_margin_px: float = 6.0,
) -> np.ndarray:
    """Build one `(721, 4)` key-indexed center-minus-surround projection with same-`y` cancellation.

    Restricts each strip to the `y` row(s) within `|y - y_center| <= half_h` that contain BOTH
    inter-lane gap surround ommatidia (`x mod 104 < 6 or > 98`) and center ommatidia for all 4
    lanes. Matching center and surround at the identical `y` coordinate guarantees exact `0.0`
    cancellation on both the blank `0.5` + `0.15` hitline screen and any uniform steady screen.
    """
    y_vals = yx[:, 0]
    x_vals = yx[:, 1]
    band_mask = np.abs(y_vals - float(y_center)) <= float(half_h)
    if not np.any(band_mask):
        raise ValueError(f"No ommatidia found in band |y - {y_center}| <= {half_h}")

    x_mod = np.mod(x_vals, float(LANE_WIDTH))
    inter_all = (x_mod < float(gap_margin_px)) | (x_mod > float(LANE_WIDTH) - float(gap_margin_px))

    # Select y-rows within the vertical band that carry both surround and all-4-lane centers.
    valid_rows: list[float] = []
    for y_row in np.unique(y_vals[band_mask]):
        row_mask = np.abs(y_vals - float(y_row)) < 0.5
        if not np.any(row_mask & inter_all):
            continue
        has_all_lanes = True
        for lane in range(4):
            cx = float(lane) * float(LANE_WIDTH) + 0.5 * float(LANE_WIDTH)
            if not np.any(row_mask & (np.abs(x_vals - cx) <= float(center_half_w))):
                has_all_lanes = False
                break
        if has_all_lanes:
            valid_rows.append(float(y_row))

    if not valid_rows:
        raise ValueError(
            f"No same-y center+surround row found for |y - {y_center}| <= {half_h}"
        )

    proj = np.zeros((len(yx), 4), dtype=np.float32)
    n_rows = float(len(valid_rows))
    for y_row in valid_rows:
        row_mask = np.abs(y_vals - y_row) < 0.5
        s_mask = row_mask & inter_all
        s_w = s_mask.astype(np.float32) / float(s_mask.sum())
        for lane in range(4):
            cx = float(lane) * float(LANE_WIDTH) + 0.5 * float(LANE_WIDTH)
            c_mask = row_mask & (np.abs(x_vals - cx) <= float(center_half_w))
            c_w = c_mask.astype(np.float32) / float(c_mask.sum())
            key_idx = LANE_TO_KEY[lane]
            proj[:, key_idx] += (c_w - s_w) / np.float32(n_rows)
    return proj


def build_multistrip_boxeye_projections(
    yx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build `(proj_hit, proj_pre, proj_mid, proj_hi)` `(721, 4)` float32 BoxEye projections.

    Coordinates `yx` have shape `(721, 2)` (`boxeye.receptor_centers.cpu().numpy() + 208.0`).
    Each projection is key-indexed via `LANE_TO_KEY` and subtracts same-`y` inter-lane
    surround so blank `0.5` + `0.15` hitline and any uniform steady screen evaluate to `< 1e-6`.
    """
    yx_arr = np.asarray(yx, dtype=np.float64)
    if yx_arr.ndim != 2 or yx_arr.shape[1] != 2:
        raise ValueError(f"Expected yx shape (N, 2), got {yx_arr.shape}")

    projs = tuple(
        _build_single_strip_projection(yx_arr, y_center=yc, half_h=hh)
        for _name, yc, hh in STRIP_SPECS
    )
    return projs  # type: ignore[return-value]


class _DeviceAwareBoxEye(BoxEye):
    """`BoxEye` subclass that scopes `torch.device` to `receptor_centers.device` on calls.

    Importing `flyvis` on CUDA hosts sets PyTorch's global default device to `cuda:0`, which
    otherwise causes `BoxEye.__call__` / `hex_render`'s bare `torch.tensor(...)` calls to land
    on CUDA and crash when executing on `device="cpu"`.
    """

    def __call__(self, sequence: torch.Tensor, ftype: str = "mean", hex_sample: bool = True) -> torch.Tensor:
        with torch.device(self.receptor_centers.device):
            return super().__call__(sequence, ftype=ftype, hex_sample=hex_sample)

    def hex_render(self, sequence: torch.Tensor) -> torch.Tensor:
        with torch.device(self.receptor_centers.device):
            return super().hex_render(sequence)


def get_boxeye(device: str | torch.device | None = None) -> tuple[BoxEye, np.ndarray, torch.device]:
    """Instantiate `BoxEye(extent=15, kernel_size=13)` cleanly on GPU or CPU (even on CUDA hosts)."""
    dev = torch.device(device) if device is not None else torch.device(torch.get_default_device())
    with torch.device(dev):
        eye = _DeviceAwareBoxEye(extent=BOXEYE_EXTENT, kernel_size=BOXEYE_KERNEL_SIZE)
    if eye.receptor_centers.device != dev:
        eye.receptor_centers = eye.receptor_centers.to(dev)
    if hasattr(eye, "min_frame_size") and isinstance(eye.min_frame_size, torch.Tensor):
        eye.min_frame_size = eye.min_frame_size.to(dev)
    if hasattr(eye, "conv"):
        eye.conv = eye.conv.to(dev)
    yx = eye.receptor_centers.detach().cpu().numpy() + 0.5 * float(FRAME_SIZE)
    return eye, yx, dev


def verify_multistrip_zero_gates(
    boxeye: BoxEye | None = None,
    projections: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
    *,
    tol: float = 1e-6,
) -> dict[str, float | bool]:
    """Verify `< tol` (`1e-6`) output on blank `0.5`+`0.15` hitline and uniform `0..1` screens."""
    if boxeye is None:
        eye, yx, dev = get_boxeye()
    else:
        eye = boxeye
        dev = eye.receptor_centers.device
        yx = eye.receptor_centers.detach().cpu().numpy() + 0.5 * float(FRAME_SIZE)

    projs = projections if projections is not None else build_multistrip_boxeye_projections(yx)
    p_stack = torch.as_tensor(np.stack(projs, axis=1), dtype=torch.float32, device=dev)  # (721, 4, 4)

    blank = np.full((1, FRAME_SIZE, FRAME_SIZE), 0.5, dtype=np.float32)
    blank[:, 270:274, :] = 0.15
    screens: dict[str, np.ndarray] = {
        "blank_hitline": blank,
        "uniform_0.0": np.zeros((1, FRAME_SIZE, FRAME_SIZE), dtype=np.float32),
        "uniform_0.25": np.full((1, FRAME_SIZE, FRAME_SIZE), 0.25, dtype=np.float32),
        "uniform_0.5": np.full((1, FRAME_SIZE, FRAME_SIZE), 0.5, dtype=np.float32),
        "uniform_0.8": np.full((1, FRAME_SIZE, FRAME_SIZE), 0.8, dtype=np.float32),
        "uniform_1.0": np.ones((1, FRAME_SIZE, FRAME_SIZE), dtype=np.float32),
    }

    report: dict[str, float | bool] = {}
    all_ok = True
    with torch.no_grad(), torch.device(dev):
        for name, arr in screens.items():
            e = eye(torch.as_tensor(arr, dtype=torch.float32, device=dev)[None])[0, 0, 0]
            out = torch.einsum("r,rsk->sk", e, p_stack).cpu().numpy()
            max_abs = float(np.max(np.abs(out)))
            report[name] = max_abs
            if max_abs >= tol:
                all_ok = False
    report["passed"] = all_ok
    return report


# ---------------------------------------------------------------------------
# 2. Fast BoxEye-Only Multi-Strip Extractor & 38-Stream Cache
# ---------------------------------------------------------------------------

def extract_multistrip_from_chart(
    chart: OsuChart,
    scroll_speed: float = 28.0,
    boxeye: BoxEye | None = None,
) -> dict[str, Any]:
    """Extract raw non-negative `(T, 4)` float32 `(s_hit, s_pre, s_mid, s_hi)` via `BoxEye` ONLY.

    Uses `build_osu_frame_schedule` + `render_osu_frame_batch` in 64-frame batches (exact same
    rendering as `OsuUserPoolEncoder`, ZERO `FlyVis` replay). Suitable for live Fly-vs-Human
    inference and 3D replay rendering.
    """
    if boxeye is None:
        eye, yx, dev = get_boxeye()
    else:
        eye = boxeye
        dev = eye.receptor_centers.device
        yx = eye.receptor_centers.detach().cpu().numpy() + 0.5 * float(FRAME_SIZE)

    projs = build_multistrip_boxeye_projections(yx)
    p_stack = torch.as_tensor(np.stack(projs, axis=1), dtype=torch.float32, device=dev)  # (721, 4, 4)

    per_frame, targets_per_key, ln_intervals_per_key, lead_in_ms, n_frames = (
        build_osu_frame_schedule(chart, scroll_speed=float(scroll_speed))
    )

    strips = np.zeros((n_frames, 4, 4), dtype=np.float32)
    with torch.no_grad(), torch.device(dev):
        for s0 in range(0, n_frames, BOXEYE_BATCH):
            s1 = min(n_frames, s0 + BOXEYE_BATCH)
            # Empty 64-frame batches (blank 0.5 + 0.15 hitline) cancel identically to 0.0.
            has_notes = False
            for f in range(s0, s1):
                fl = per_frame[f]
                if fl[0] or fl[1] or fl[2] or fl[3]:
                    has_notes = True
                    break
            if not has_notes:
                continue
            arr = render_osu_frame_batch(per_frame, s0, s1, mirror=False)
            e = eye(torch.as_tensor(arr, dtype=torch.float32, device=dev)[None])[0, :, 0]
            strips[s0:s1] = torch.einsum("tr,rsk->tsk", e, p_stack).clamp(min=0.0).cpu().numpy()

    return {
        "s_hit": np.ascontiguousarray(strips[:, 0, :], dtype=np.float32),
        "s_pre": np.ascontiguousarray(strips[:, 1, :], dtype=np.float32),
        "s_mid": np.ascontiguousarray(strips[:, 2, :], dtype=np.float32),
        "s_hi": np.ascontiguousarray(strips[:, 3, :], dtype=np.float32),
        "frames": int(n_frames),
        "lead_in_ms": int(lead_in_ms),
        "scroll_speed": float(scroll_speed),
        "chart_sha": chart.digest(),
        "targets_per_key": targets_per_key,
        "ln_intervals_per_key": ln_intervals_per_key,
    }


def _optic_v7_npz_path(
    chart: OsuChart,
    scroll_speed: float,
    *,
    cache_dir: Path | str = OPTIC_V7_DIR,
    slug: str | None = None,
    tag: str | None = None,
) -> Path:
    cdir = Path(cache_dir)
    if tag is not None:
        stem = tag
    elif slug is not None:
        stem = speed_tag(slug, scroll_speed)
    else:
        stem = f"{chart.digest()[:12]}_s{int(round(float(scroll_speed)))}"
    return cdir / f"{stem}.npz"


def load_cached_optic_v7_stream(
    chart: OsuChart,
    slug: str,
    scroll_speed: float,
    *,
    cache_dir: Path | str = OPTIC_V7_DIR,
    verify_sha: bool = True,
) -> dict[str, Any]:
    """Load cached `(s_hit, s_pre, s_mid, s_hi)` `.npz` without instantiating `BoxEye` or PyTorch."""
    npz_path = _optic_v7_npz_path(chart, scroll_speed, cache_dir=cache_dir, slug=slug)
    if not npz_path.exists():
        raise FileNotFoundError(f"Missing cached optic_v7 stream: {npz_path}")

    targets_per_key, ln_intervals_per_key, total_ms, lead_in_ms = chart.aligned_targets_and_lns()
    n_frames = total_ms // DT_MS
    expected_sha = chart.digest()

    with np.load(npz_path, allow_pickle=False) as z:
        saved_sha = str(z["chart_sha"].item())
        saved_spd = float(z["scroll_speed"].item())
        if verify_sha and saved_sha != expected_sha:
            raise ValueError(f"chart_sha mismatch for {npz_path}: {saved_sha} != {expected_sha}")
        if abs(saved_spd - float(scroll_speed)) > 1e-4:
            raise ValueError(f"scroll_speed mismatch for {npz_path}: {saved_spd} != {scroll_speed}")
        s_hit = np.ascontiguousarray(z["s_hit"], dtype=np.float32)
        s_pre = np.ascontiguousarray(z["s_pre"], dtype=np.float32)
        s_mid = np.ascontiguousarray(z["s_mid"], dtype=np.float32)
        s_hi = np.ascontiguousarray(z["s_hi"], dtype=np.float32)
        saved_frames = int(z["frames"].item())

    if saved_frames != n_frames or s_hit.shape != (n_frames, 4):
        raise ValueError(f"Frame shape mismatch in {npz_path}: {s_hit.shape} vs ({n_frames}, 4)")

    return {
        "s_hit": s_hit,
        "s_pre": s_pre,
        "s_mid": s_mid,
        "s_hi": s_hi,
        "frames": int(n_frames),
        "lead_in_ms": int(lead_in_ms),
        "scroll_speed": float(scroll_speed),
        "chart_sha": saved_sha,
        "targets_per_key": targets_per_key,
        "ln_intervals_per_key": ln_intervals_per_key,
        "path": str(npz_path),
        "cached": True,
    }


def extract_chart_multistrip_v7(
    chart: OsuChart,
    scroll_speed: float = 28.0,
    *,
    cache_dir: Path | str | None = OPTIC_V7_DIR,
    slug: str | None = None,
    tag: str | None = None,
    boxeye: BoxEye | None = None,
    verify_sha: bool = True,
) -> dict[str, Any]:
    """Extract (or load verified cached) 4-strip `BoxEye` streams for `(chart, scroll_speed)`."""
    if cache_dir is not None:
        npz_path = _optic_v7_npz_path(
            chart, scroll_speed, cache_dir=cache_dir, slug=slug, tag=tag
        )
        if npz_path.exists():
            try:
                targets_per_key, ln_intervals_per_key, total_ms, lead_in_ms = (
                    chart.aligned_targets_and_lns()
                )
                n_frames = total_ms // DT_MS
                with np.load(npz_path, allow_pickle=False) as z:
                    saved_sha = str(z["chart_sha"].item())
                    saved_spd = float(z["scroll_speed"].item())
                    if (
                        (not verify_sha or saved_sha == chart.digest())
                        and abs(saved_spd - float(scroll_speed)) < 1e-4
                        and int(z["frames"].item()) == n_frames
                        and z["s_hit"].shape == (n_frames, 4)
                    ):
                        return {
                            "s_hit": np.ascontiguousarray(z["s_hit"], dtype=np.float32),
                            "s_pre": np.ascontiguousarray(z["s_pre"], dtype=np.float32),
                            "s_mid": np.ascontiguousarray(z["s_mid"], dtype=np.float32),
                            "s_hi": np.ascontiguousarray(z["s_hi"], dtype=np.float32),
                            "frames": int(n_frames),
                            "lead_in_ms": int(lead_in_ms),
                            "scroll_speed": float(scroll_speed),
                            "chart_sha": saved_sha,
                            "targets_per_key": targets_per_key,
                            "ln_intervals_per_key": ln_intervals_per_key,
                            "path": str(npz_path),
                            "cached": True,
                        }
            except (OSError, KeyError, ValueError):
                pass

    t0 = time.perf_counter()
    res = extract_multistrip_from_chart(chart, scroll_speed=scroll_speed, boxeye=boxeye)
    wall_s = round(time.perf_counter() - t0, 3)

    if cache_dir is not None:
        npz_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            npz_path,
            s_hit=res["s_hit"],
            s_pre=res["s_pre"],
            s_mid=res["s_mid"],
            s_hi=res["s_hi"],
            chart_sha=np.asarray(res["chart_sha"]),
            scroll_speed=np.float64(res["scroll_speed"]),
            frames=np.int64(res["frames"]),
            lead_in_ms=np.int64(res["lead_in_ms"]),
        )
        res["path"] = str(npz_path)

    res["cached"] = False
    res["extract_wall_s"] = wall_s
    return res


def all_optic_v7_targets(
    *,
    pool_dir: Path = POOL_DIR,
    unseen_path: Path = UNSEEN_MAP_PATH,
) -> list[tuple[str, Path, float]]:
    """Return the exact 38 `(slug, osu_path, scroll_speed)` targets for Phase 7 caching."""
    slug_to_path = {slug: pool_dir / fname for slug, fname, _star in USER_POOL_MAPS}
    targets: list[tuple[str, Path, float]] = []
    for slug, _fname, _star in USER_POOL_MAPS:
        for spd in ANCHOR_SPEEDS:
            targets.append((slug, slug_to_path[slug], float(spd)))
    for slug in INTERP_SLUGS:
        for spd in INTERP_SPEEDS:
            targets.append((slug, slug_to_path[slug], float(spd)))
    for spd in UNSEEN_SPEED_LADDER:
        targets.append(("unseen_human_pick", unseen_path, float(spd)))
    return targets


def ensure_all_optic_v7_caches(
    *,
    cache_dir: Path | str = OPTIC_V7_DIR,
    pool_dir: Path = POOL_DIR,
    unseen_path: Path = UNSEEN_MAP_PATH,
    boxeye: BoxEye | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Extract and SHA-verify all 38 `(slug, speed)` `BoxEye` multi-strip caches."""
    t0 = time.perf_counter()
    cdir = Path(cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    targets = all_optic_v7_targets(pool_dir=pool_dir, unseen_path=unseen_path)

    parsed_charts: dict[Path, OsuChart] = {}
    eye = boxeye
    entries: list[dict[str, Any]] = []
    n_cached = 0
    n_extracted = 0
    total_frames = 0

    for idx, (slug, osu_path, spd) in enumerate(targets, start=1):
        if osu_path not in parsed_charts:
            parsed_charts[osu_path] = parse_osu_4k(osu_path)
        chart = parsed_charts[osu_path]
        # Lazy-init BoxEye only if at least one cache miss occurs.
        npz_path = _optic_v7_npz_path(chart, spd, cache_dir=cdir, slug=slug)
        if eye is None and not npz_path.exists():
            eye, _yx, _dev = get_boxeye()

        res = extract_chart_multistrip_v7(
            chart,
            scroll_speed=spd,
            cache_dir=cdir,
            slug=slug,
            boxeye=eye,
            verify_sha=True,
        )
        if res["cached"]:
            n_cached += 1
        else:
            n_extracted += 1
        total_frames += int(res["frames"])
        entries.append(
            {
                "slug": slug,
                "scroll_speed": float(spd),
                "frames": int(res["frames"]),
                "cached": bool(res["cached"]),
                "path": res["path"],
            }
        )
        if verbose:
            status = "cached" if res["cached"] else f"{res.get('extract_wall_s', 0.0):.2f}s"
            print(
                f"  [{idx:02d}/{len(targets)}] {speed_tag(slug, spd):24s} "
                f"({res['frames']:5d} frames) -> {status}",
                flush=True,
            )

    total_wall_s = round(time.perf_counter() - t0, 3)
    return {
        "count": len(targets),
        "n_cached": n_cached,
        "n_extracted": n_extracted,
        "total_frames": total_frames,
        "total_wall_s": total_wall_s,
        "cache_dir": str(cdir),
        "entries": entries,
    }


# ---------------------------------------------------------------------------
# 3. Strictly Causal @njit Drosophila Optic-Lobe Circuits
# ---------------------------------------------------------------------------

@njit(cache=True)
def _estimate_vs_speed_causal_njit(
    s_hi: np.ndarray,
    s_mid: np.ndarray,
    edge_thresh: float,
    dy_px: float,
    dt_min_ms: float,
    dt_max_ms: float,
    v_init: float,
    alpha: float,
    v_min: float,
    v_max: float,
    dt_ms: float,
) -> np.ndarray:
    """Strictly causal T4/T5 time-of-flight EMD -> Lobula Plate `VS` speed trace (`px/ms`)."""
    n_frames = s_hi.shape[0]
    out = np.empty(n_frames, dtype=np.float32)
    if n_frames == 0:
        return out

    v_vs = float(v_init)
    if v_vs < v_min:
        v_vs = v_min
    elif v_vs > v_max:
        v_vs = v_max

    # 2-slot FIFO per lane prevents ultra-fast jacks from overwriting an in-flight note's hi time.
    hi_q0 = np.full(4, -1.0, dtype=np.float64)
    hi_q1 = np.full(4, -1.0, dtype=np.float64)
    hi_prev = np.zeros(4, dtype=np.float64)
    mid_prev = np.zeros(4, dtype=np.float64)
    one_m_alpha = 1.0 - alpha

    for f in range(n_frames):
        for k in range(4):
            hc = float(s_hi[f, k])
            hp = hi_prev[k]
            if hp < edge_thresh <= hc:
                frac = (edge_thresh - hp) / (hc - hp)
                t_hi = (float(f) - 1.0 + frac) * dt_ms if f > 0 else 0.0
                if hi_q0[k] < 0.0:
                    hi_q0[k] = t_hi
                elif hi_q1[k] < 0.0:
                    hi_q1[k] = t_hi
                else:
                    hi_q0[k] = hi_q1[k]
                    hi_q1[k] = t_hi
            hi_prev[k] = hc

            mc = float(s_mid[f, k])
            mp = mid_prev[k]
            if mp < edge_thresh <= mc:
                frac = (edge_thresh - mp) / (mc - mp)
                t_mid = (float(f) - 1.0 + frac) * dt_ms if f > 0 else 0.0
                matched_dt = -1.0
                if hi_q0[k] >= 0.0:
                    dt0 = t_mid - hi_q0[k]
                    if dt_min_ms <= dt0 <= dt_max_ms:
                        matched_dt = dt0
                        hi_q0[k] = hi_q1[k]
                        hi_q1[k] = -1.0
                    elif dt0 > dt_max_ms:
                        hi_q0[k] = hi_q1[k]
                        hi_q1[k] = -1.0
                        if hi_q0[k] >= 0.0:
                            dt1 = t_mid - hi_q0[k]
                            if dt_min_ms <= dt1 <= dt_max_ms:
                                matched_dt = dt1
                                hi_q0[k] = -1.0
                if matched_dt > 0.0:
                    v_inst = dy_px / matched_dt
                    if v_inst < v_min:
                        v_inst = v_min
                    elif v_inst > v_max:
                        v_inst = v_max
                    v_vs = one_m_alpha * v_vs + alpha * v_inst
                    if v_vs < v_min:
                        v_vs = v_min
                    elif v_vs > v_max:
                        v_vs = v_max
            mid_prev[k] = mc
        out[f] = np.float32(v_vs)
    return out


def estimate_vs_speed_causal(
    s_hi: np.ndarray,
    s_mid: np.ndarray,
    cfg: dict[str, Any] | None = None,
    *,
    dt_ms: float = float(DT_MS),
) -> np.ndarray:
    """Estimate causal optic-flow scroll speed `v_vs [T]` (`px/ms`) from `(s_hi, s_mid)`."""
    c = build_optic_v7_cfg(cfg)
    hi_arr = np.ascontiguousarray(s_hi, dtype=np.float32)
    mid_arr = np.ascontiguousarray(s_mid, dtype=np.float32)
    if hi_arr.shape != mid_arr.shape or hi_arr.ndim != 2 or hi_arr.shape[1] != 4:
        raise ValueError(f"Expected matching (T, 4) arrays, got {hi_arr.shape} and {mid_arr.shape}")
    return _estimate_vs_speed_causal_njit(
        hi_arr,
        mid_arr,
        c["vs_edge_thresh"],
        c["vs_dy_px"],
        c["vs_dt_min_ms"],
        c["vs_dt_max_ms"],
        c["vs_v_init_px_ms"],
        c["vs_alpha"],
        c["vs_v_min_px_ms"],
        c["vs_v_max_px_ms"],
        float(dt_ms),
    )


@njit(cache=True)
def _compute_optic_v7_streams_njit(
    dn4: np.ndarray,
    s_hit: np.ndarray,
    s_pre: np.ndarray,
    s_mid: np.ndarray,
    s_hi: np.ndarray,
    dn4_w: float,
    l1_w: float,
    tau_raw_ms: float,
    tau_mi1_ms: float,
    vs_edge_thresh: float,
    vs_dy_px: float,
    vs_dt_min_ms: float,
    vs_dt_max_ms: float,
    vs_v_init_px_ms: float,
    vs_v_ref_px_ms: float,
    vs_alpha: float,
    vs_v_min_px_ms: float,
    vs_v_max_px_ms: float,
    vs_comp_gain_px: float,
    bar_thresh: float,
    bar_confirm_px: float,
    mid_off_thresh: float,
    hit_off_thresh: float,
    off_strip_mix: float,
    off_delay_px: float,
    lc10_hold_base: float,
    off_pulse_amp: float,
    tau_off_snap_ms: float,
    tau_tap_off_ms: float,
    tap_off_gain: float,
    dt_ms: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Single-pass strictly causal `@njit` Optic Lobe v7 (VS + Mi1 + LC10 + L2 OFF)."""
    n_frames = s_hit.shape[0]
    dn4_eff = np.empty((n_frames, 4), dtype=np.float32)
    tonic4_signed = np.empty((n_frames, 4), dtype=np.float32)
    mi1_comp = np.empty((n_frames, 4), dtype=np.float32)
    lc10_hold = np.empty((n_frames, 4), dtype=np.float32)

    v_vs_arr = _estimate_vs_speed_causal_njit(
        s_hi,
        s_mid,
        vs_edge_thresh,
        vs_dy_px,
        vs_dt_min_ms,
        vs_dt_max_ms,
        vs_v_init_px_ms,
        vs_alpha,
        vs_v_min_px_ms,
        vs_v_max_px_ms,
        dt_ms,
    )
    if n_frames == 0:
        return dn4_eff, tonic4_signed, v_vs_arr, mi1_comp, lc10_hold

    q_raw = math.exp(-dt_ms / tau_raw_ms) if tau_raw_ms > 0.0 else 0.0
    one_m_qraw = 1.0 - q_raw
    q_mi1 = math.exp(-dt_ms / tau_mi1_ms) if tau_mi1_ms > 0.0 else 0.0
    one_m_qmi1 = 1.0 - q_mi1
    q_tap_off = math.exp(-dt_ms / tau_tap_off_ms) if tau_tap_off_ms > 0.0 else 0.0
    one_m_qtap = 1.0 - q_tap_off
    q_snap = math.exp(-dt_ms / tau_off_snap_ms) if tau_off_snap_ms > 0.0 else 0.0

    x_hit = np.zeros(4, dtype=np.float64)
    ema_mi1 = np.zeros(4, dtype=np.float64)
    ema_tap_off = np.zeros(4, dtype=np.float64)
    mi1_buf = np.zeros((n_frames, 4), dtype=np.float64)
    off_sig_buf = np.zeros((n_frames, 4), dtype=np.float64)

    bar_ms = np.zeros(4, dtype=np.float64)
    hold_on = np.zeros(4, dtype=np.int8)
    snap_state = np.zeros(4, dtype=np.float64)
    max_delay_frames = 24
    inv_v_ref = 1.0 / vs_v_ref_px_ms
    one_m_mix = 1.0 - off_strip_mix

    for f in range(n_frames):
        v = float(v_vs_arr[f])
        inv_v_diff = (1.0 / v) - inv_v_ref
        if inv_v_diff < 0.0:
            inv_v_diff = 0.0

        # Causal fractional-frame delay for Mi1 ON-transient speed compensation
        mi1_delay_frames = (vs_comp_gain_px * inv_v_diff) / dt_ms
        d0 = int(math.floor(mi1_delay_frames))
        if d0 > max_delay_frames:
            d0 = max_delay_frames
            d1 = max_delay_frames
            frac_mi1 = 0.0
        else:
            d1 = d0 + 1 if d0 < max_delay_frames else max_delay_frames
            frac_mi1 = mi1_delay_frames - float(d0)

        # Causal fractional-frame delay for speed-compensated LN tail release
        off_delay_frames = (off_delay_px * inv_v_diff) / dt_ms
        do0 = int(math.floor(off_delay_frames))
        if do0 > max_delay_frames:
            do0 = max_delay_frames
            do1 = max_delay_frames
            frac_off = 0.0
        else:
            do1 = do0 + 1 if do0 < max_delay_frames else max_delay_frames
            frac_off = off_delay_frames - float(do0)

        confirm_req_ms = bar_confirm_px / v

        for k in range(4):
            sh = float(s_hit[f, k])
            sp = float(s_pre[f, k])
            sm = float(s_mid[f, k])

            # (B) Un-smeared L1 -> Mi1/Tm3 ON-transient + causal VS delay compensation
            if tau_raw_ms > 0.0:
                x_hit[k] = q_raw * x_hit[k] + one_m_qraw * sh
            else:
                x_hit[k] = sh
            if tau_mi1_ms > 0.0:
                ema_mi1[k] = q_mi1 * ema_mi1[k] + one_m_qmi1 * x_hit[k]
                mi1_raw = x_hit[k] - ema_mi1[k]
                if mi1_raw < 0.0:
                    mi1_raw = 0.0
            else:
                mi1_raw = 0.0
            mi1_buf[f, k] = mi1_raw

            m_a = mi1_buf[f - d0, k] if f - d0 >= 0 else 0.0
            m_b = mi1_buf[f - d1, k] if f - d1 >= 0 else 0.0
            mi1_c = (1.0 - frac_mi1) * m_a + frac_mi1 * m_b
            mi1_comp[f, k] = np.float32(mi1_c)
            dn4_eff[f, k] = np.float32(dn4_w * float(dn4[f, k]) - l1_w * mi1_c)

            # (C) Spatial bar-length LC10 LN hold (+) & L2 OFF extensor-snap (-)
            off_sig_buf[f, k] = one_m_mix * sm + off_strip_mix * sp
            o_a = off_sig_buf[f - do0, k] if f - do0 >= 0 else 0.0
            o_b = off_sig_buf[f - do1, k] if f - do1 >= 0 else 0.0
            off_del = (1.0 - frac_off) * o_a + frac_off * o_b

            # All 3 contiguous strips (hit, pre, mid) must be bright together (rejects tap gaps)
            bar3 = sh
            if sp < bar3:
                bar3 = sp
            if sm < bar3:
                bar3 = sm

            if bar3 > bar_thresh:
                bar_ms[k] += dt_ms
            else:
                bar_ms[k] = 0.0

            if hold_on[k] == 1:
                snap_state[k] = 0.0
            else:
                snap_state[k] *= q_snap
                if abs(snap_state[k]) < 1e-12:
                    snap_state[k] = 0.0

            if hold_on[k] == 0:
                if bar_ms[k] >= confirm_req_ms and sh > bar_thresh and sm > mid_off_thresh:
                    hold_on[k] = 1
                    snap_state[k] = 0.0
            else:
                if off_del <= mid_off_thresh or sh <= hit_off_thresh:
                    hold_on[k] = 0
                    snap_state[k] = -off_pulse_amp

            ema_tap_off[k] = q_tap_off * ema_tap_off[k] + one_m_qtap * sh
            off_hit = ema_tap_off[k] - sh
            if off_hit < 0.0:
                off_hit = 0.0

            if hold_on[k] == 1:
                hold_val = lc10_hold_base if lc10_hold_base > off_del else off_del
                lc10_hold[f, k] = np.float32(hold_val)
                tonic4_signed[f, k] = np.float32(hold_val)
            else:
                lc10_hold[f, k] = np.float32(0.0)
                ts_val = snap_state[k] - tap_off_gain * off_hit
                tonic4_signed[f, k] = np.float32(ts_val)

    return dn4_eff, tonic4_signed, v_vs_arr, mi1_comp, lc10_hold


def compute_optic_v7_streams(
    dn4: np.ndarray,
    s_hit: np.ndarray,
    s_pre: np.ndarray,
    s_mid: np.ndarray,
    s_hi: np.ndarray,
    cfg: dict[str, Any] | None = None,
    *,
    dt_ms: float = float(DT_MS),
) -> dict[str, np.ndarray]:
    """Compute strictly causal Optic Lobe v7 drives `(dn4_eff, tonic4_signed, v_vs, mi1_comp, lc10_hold)`."""
    c = build_optic_v7_cfg(cfg)
    d4 = np.ascontiguousarray(dn4, dtype=np.float32)
    sh = np.ascontiguousarray(s_hit, dtype=np.float32)
    sp = np.ascontiguousarray(s_pre, dtype=np.float32)
    sm = np.ascontiguousarray(s_mid, dtype=np.float32)
    shi = np.ascontiguousarray(s_hi, dtype=np.float32)

    expected_shape = d4.shape
    if d4.ndim != 2 or d4.shape[1] != 4:
        raise ValueError(f"Expected (T, 4) shape for dn4, got {d4.shape}")
    for name, arr in (("s_hit", sh), ("s_pre", sp), ("s_mid", sm), ("s_hi", shi)):
        if arr.shape != expected_shape:
            raise ValueError(f"Shape mismatch for {name}: {arr.shape} vs {expected_shape}")

    dn4_eff, tonic4_signed, v_vs, mi1_comp, lc10_hold = _compute_optic_v7_streams_njit(
        d4,
        sh,
        sp,
        sm,
        shi,
        c["dn4_w"],
        c["l1_w"],
        c["tau_raw_ms"],
        c["tau_mi1_ms"],
        c["vs_edge_thresh"],
        c["vs_dy_px"],
        c["vs_dt_min_ms"],
        c["vs_dt_max_ms"],
        c["vs_v_init_px_ms"],
        c["vs_v_ref_px_ms"],
        c["vs_alpha"],
        c["vs_v_min_px_ms"],
        c["vs_v_max_px_ms"],
        c["vs_comp_gain_px"],
        c["bar_thresh"],
        c["bar_confirm_px"],
        c["mid_off_thresh"],
        c["hit_off_thresh"],
        c["off_strip_mix"],
        c["off_delay_px"],
        c["lc10_hold_base"],
        c["off_pulse_amp"],
        c["tau_off_snap_ms"],
        c["tau_tap_off_ms"],
        c["tap_off_gain"],
        float(dt_ms),
    )
    return {
        "dn4_eff": dn4_eff,
        "tonic4_signed": tonic4_signed,
        "v_vs": v_vs,
        "mi1_comp": mi1_comp,
        "lc10_hold": lc10_hold,
    }


__all__ = [
    "BOXEYE_BATCH",
    "BOXEYE_EXTENT",
    "BOXEYE_KERNEL_SIZE",
    "OPTIC_V7_DEFAULT_CFG",
    "OPTIC_V7_DIR",
    "STRIP_NAMES",
    "STRIP_SPECS",
    "all_optic_v7_targets",
    "build_multistrip_boxeye_projections",
    "build_optic_v7_cfg",
    "compute_optic_v7_streams",
    "ensure_all_optic_v7_caches",
    "estimate_vs_speed_causal",
    "extract_chart_multistrip_v7",
    "extract_multistrip_from_chart",
    "get_boxeye",
    "load_cached_optic_v7_stream",
    "verify_multistrip_zero_gates",
]
