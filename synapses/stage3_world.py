"""Opt-in, chart-independent sensory world for Stage 3.

Coordinates are in a right-handed body frame (x forward, y left, z up).
All drives are dimensionless candidate inputs. They are not identified
connectome spikes or calibrated biological firing rates.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math

import numpy as np


# Selected curated values in level1_full_world.DOOR_ODOR_METADATA.
# These are approximate receptor proxies, not raw DoOR measurements.
RECEPTORS = ("ORN_DM1", "ORN_DM2", "ORN_DM4", "ORN_VA2", "ORN_VM2",
             "ORN_DA2", "ORN_V", "ORN_DC4", "ORN_DL4", "ORN_DC2", "ORN_DL1")
ODOR_NAMES = ("apple_cider_vinegar_ethyl_acetate", "geosmin_co2",
              "benzaldehyde_1_octen_3_ol")
DOOR = np.array([
    [.95, .85, .82, .78, .68, 0, 0, 0, 0, 0, .28],
    [0, 0, 0, 0, 0, .98, .92, .15, .12, 0, 0],
    [.30, .35, 0, 0, 0, 0, 0, 0, .40, .88, .85],
], dtype=np.float64)


def _array(value, shape, name):
    a = np.asarray(value, dtype=np.float64)
    if a.shape != shape or not np.isfinite(a).all():
        raise ValueError(f"{name} must be finite with shape {shape}")
    return a


@dataclass(frozen=True)
class Plume:
    """Advected Gaussian packets with smoothly varying transverse meander.

    The source and time are environmental state and never sensory features.
    Lengths in mm, time in seconds. Seed fixes the spatial packet pattern.
    """
    source: tuple[float, float, float] = (0., 0., 0.)
    wind: tuple[float, float, float] = (8., 0., 0.)
    seed: int = 7
    packets: int = 48
    spread_mm: float = 1.4

    def sample(self, positions, time_s):
        p = np.asarray(positions, dtype=np.float64)
        if p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all():
            raise ValueError("positions must be finite N by 3")
        source = _array(self.source, (3,), "source")
        wind = _array(self.wind, (3,), "wind")
        speed = np.linalg.norm(wind)
        if speed <= 0 or self.packets < 1 or self.spread_mm <= 0 or not math.isfinite(time_s):
            raise ValueError("invalid plume parameters")
        direction = wind / speed
        ref = np.array([0., 0., 1.]) if abs(direction[2]) < .9 else np.array([0., 1., 0.])
        side = np.cross(direction, ref)
        side /= np.linalg.norm(side)
        up = np.cross(side, direction)
        rng = np.random.default_rng(self.seed)
        phase = rng.uniform(0, 2 * np.pi, self.packets)
        offsets = rng.uniform(0, 12, self.packets)
        # Periodic release through a finite downstream domain.
        age = (time_s + offsets) % 12
        centers = source + age[:, None] * wind
        centers += (np.sin(1.7 * age + phase)[:, None] * side
                    + .6 * np.cos(2.3 * age + phase)[:, None] * up) * self.spread_mm
        width = self.spread_mm * np.sqrt(1 + age)
        delta = (p[:, None, :] - centers[None, :, :]) / width[None, :, None]
        concentration = (np.exp(-.5 * (delta * delta).sum(axis=2))
                         * np.exp(-age[None, :] / 8)).sum(axis=1)
        return concentration / (1 + concentration)


def antenna_positions(head_position, yaw_rad, separation_mm=.5):
    """Left and right antenna positions for a head yaw in the world frame."""
    head = _array(head_position, (3,), "head position")
    if not math.isfinite(yaw_rad) or separation_mm <= 0:
        raise ValueError("invalid antenna geometry")
    left = np.array([-math.sin(yaw_rad), math.cos(yaw_rad), 0.])
    return np.stack((head + .5 * separation_mm * left, head - .5 * separation_mm * left))


class Chemotaxis:
    """Causal receptor filtering and bilateral contrast/lagged correlation."""
    def __init__(self, dt_s=.01, tau_s=.08, lag_s=.05):
        if min(dt_s, tau_s, lag_s) <= 0:
            raise ValueError("time constants must be positive")
        self.alpha = -math.expm1(-dt_s / tau_s)
        self.lag = max(1, round(lag_s / dt_s))
        self.history = deque(maxlen=self.lag)
        self.activity = np.zeros((2, len(RECEPTORS)))

    def step(self, concentrations):
        # Rows are left/right antennae, columns are odor species.
        c = _array(concentrations, (2, len(ODOR_NAMES)), "concentrations")
        if (c < 0).any():
            raise ValueError("negative concentration")
        response = np.minimum(1., c @ DOOR)
        self.activity += self.alpha * (response - self.activity)
        # Food-selective projection for navigation, with explicit proxy valence.
        score = self.activity[:, :5].mean(axis=1)
        contrast = float(score[0] - score[1])
        delayed = self.history[0] if len(self.history) == self.lag else np.zeros(2)
        motion = float(delayed[0] * score[1] - delayed[1] * score[0])
        self.history.append(score.copy())
        return {"receptors": self.activity.copy(), "contrast": contrast,
                "odor_motion_left_to_right": motion, "food": float(score.mean())}


class Looming:
    """Image-only expansion and size proxy for LC4/LPLC2 → GF.

    Fixed pinhole calibration in pixels. The scene must have a uniform
    background for this simple contrast-moment estimator to be interpretable.
    """
    def __init__(self, focal_px, dt_s=.01, size_peak_rad=.35, size_width_rad=.18):
        if min(focal_px, dt_s, size_peak_rad, size_width_rad) <= 0:
            raise ValueError("invalid looming calibration")
        self.focal = focal_px
        self.dt = dt_s
        self.peak = size_peak_rad
        self.width = size_width_rad
        self.previous = None
        self.gf = 0.

    def step(self, pixels, gf_enabled=True):
        im = np.asarray(pixels, dtype=np.float64)
        if im.ndim != 2 or min(im.shape) < 3 or not np.isfinite(im).all():
            raise ValueError("expected finite grayscale frame")
        border = np.concatenate((im[0], im[-1], im[1:-1, 0], im[1:-1, -1]))
        weight = np.abs(im - np.median(border))
        mass = weight.sum()
        radius = 0.
        if mass > 1e-9:
            y, x = np.indices(im.shape)
            cx, cy = (weight * x).sum() / mass, (weight * y).sum() / mass
            # Uniform disk has mean squared radius R²/2.
            r = math.sqrt(2 * (weight * ((x-cx)**2 + (y-cy)**2)).sum() / mass)
            radius = 2 * math.atan(r / self.focal)
        velocity = max(0., (radius - self.previous) / self.dt) if self.previous is not None else 0.
        self.previous = radius
        lc4 = velocity / (1 + velocity)
        lplc2 = math.exp(-.5 * ((radius - self.peak) / self.width)**2) if radius > 0 else 0.
        target = .5 * lc4 + .5 * lc4 * lplc2 if gf_enabled else 0.
        self.gf += -math.expm1(-self.dt / .025) * (target - self.gf)
        return {"angular_size": radius, "lc4": lc4, "lplc2": lplc2, "gf": self.gf}


BRISTLE_REGIONS = ("antenna_left", "antenna_right", "eye_left", "eye_right",
                  "thorax", "abdomen")


class Grooming:
    """Somatotopic displacement with recurrent suppression of posterior drive."""
    def __init__(self, dt_s=.01, tau_s=.1):
        if min(dt_s, tau_s) <= 0:
            raise ValueError("time constants must be positive")
        self.alpha = -math.expm1(-dt_s / tau_s)
        self.activity = np.zeros(len(BRISTLE_REGIONS))

    def step(self, displacement, silenced=()):
        d = _array(displacement, (len(BRISTLE_REGIONS),), "bristle displacement")
        if any(i < 0 or i >= len(d) for i in silenced):
            raise ValueError("invalid silenced region")
        d = np.abs(d)
        d[list(silenced)] = 0
        self.activity += self.alpha * (d / (1 + d) - self.activity)
        anterior = float(self.activity[:4].max())
        output = self.activity.copy()
        output[4:] /= 1 + 4 * anterior
        return output


def candidate_vnc_drives(chem, loom, groom):
    """Separate candidate drive channels for a caller's identified VNC adapter.

    No automatic mapping to named MANC neurons is asserted here.
    """
    g = _array(groom, (len(BRISTLE_REGIONS),), "groom")
    contrast = float(chem["contrast"])
    return {"chem_left": max(0., contrast), "chem_right": max(0., -contrast),
            "escape_gf": float(loom["gf"]), "groom_regions": g.copy()}


def independent_assays():
    """CPU sensory-proxy interventions, independent of game and motor scores.

    These checks establish causal sensitivity at the sensory boundary only.
    A complete animal assay must additionally measure actual limb motion.
    """
    def odor_response(left, right):
        model = Chemotaxis()
        for _ in range(30):
            out = model.step(np.array([left, right], dtype=float))
        return out["contrast"]

    food, blank = [1., 0., 0.], [0., 0., 0.]
    left = odor_response(food, blank)
    right = odor_response(blank, food)
    equal = odor_response(food, food)
    no_odor = odor_response(blank, blank)

    def disk(radius):
        y, x = np.indices((81, 81))
        return (np.hypot(x - 40, y - 40) > radius).astype(float)

    def looming_response(radii, enabled=True):
        model = Looming(100.)
        for r in radii:
            out = model.step(disk(r), gf_enabled=enabled)
        return out["gf"]

    looming = looming_response([3, 5, 8, 12])
    static = looming_response([8, 8, 8, 8])
    receding = looming_response([12, 8, 5, 3])
    gf_off = looming_response([3, 5, 8, 12], False)

    def groom_response(d, silenced=()):
        model = Grooming()
        for _ in range(30):
            out = model.step(d, silenced)
        return out

    posterior = np.array([0., 0., 0., 0., 2., 0.])
    mixed = posterior.copy()
    mixed[0] = 2.
    post = groom_response(posterior)
    both = groom_response(mixed)
    silenced = groom_response(mixed, (0,))
    return {
        "chemotaxis": {"left": left, "right": right, "bilateral": equal,
                       "blank": no_odor,
                       "pass": bool(left > 0 and right < 0 and
                                    abs(left + right) < 1e-12 and equal == no_odor == 0)},
        "looming": {"expansion": looming, "static": static, "receding": receding,
                    "gf_silenced": gf_off,
                    "pass": bool(looming > 0 and static == receding == gf_off == 0)},
        "grooming": {"posterior_alone": float(post[4]),
                     "posterior_with_head": float(both[4]),
                     "head_silenced": float(silenced[0]),
                     "pass": bool(post[4] > both[4] and both[0] > 0 and
                                  silenced[0] == 0 and np.isclose(silenced[4], post[4]))},
    }
