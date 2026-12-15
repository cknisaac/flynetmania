"""Small pixel movies for validating the visual front end.

Frames are grayscale floats in [0, 1], on a 0.5 background. At 200 Hz,
one frame represents 5 ms. These are diagnostic stimuli, not game inputs.
"""

import numpy as np


def movie(
    kind: str,
    direction: str = "right",
    polarity: int = 1,
    speed: float = 1.0,
    size: int = 416,
    frames: int = 100,
) -> np.ndarray:
    """Return a deterministic (frames, height, width) float32 pixel movie.

    Supported kinds are blank, flash, stationary, edge, and spot. Moving
    stimuli are centered at frame 50; speed is in units of 5 pixels/frame.
    Objects leaving the image are clipped by the image boundary.
    """
    if kind not in {"blank", "flash", "stationary", "edge", "spot"}:
        raise ValueError(f"unknown stimulus kind: {kind}")
    if direction not in {"right", "left", "up", "down"}:
        raise ValueError(f"unknown direction: {direction}")
    if polarity not in {-1, 1}:
        raise ValueError("polarity must be -1 (dark) or +1 (bright)")
    if not isinstance(size, int) or size < 1 or not isinstance(frames, int) or frames < 1:
        raise ValueError("size and frames must be positive integers")
    if not np.isfinite(speed) or speed <= 0:
        raise ValueError("speed must be finite and positive")

    gray = np.float32(0.5)
    value = np.float32(1.0 if polarity > 0 else 0.0)
    out = np.full((frames, size, size), gray, dtype=np.float32)
    if kind == "blank":
        return out
    if kind == "flash":
        out[20:min(40, frames)] = value
        return out
    if kind == "stationary":
        lo, hi = (size - 52) // 2, (size - 52) // 2 + 52
        out[20:min(80, frames), max(0, lo):min(size, hi), max(0, lo):min(size, hi)] = value
        return out

    axis = 1 if direction in {"right", "left"} else 0
    sign = 1 if direction in {"right", "down"} else -1
    for t in range(frames):
        offset = int(round((t - 50) * speed * 5 * sign))
        center = size // 2 + offset
        if kind == "edge":
            split = max(0, min(size, center))
            changed = slice(0, split) if sign == 1 else slice(split, size)
            np.moveaxis(out[t], axis, 0)[changed] = value
            continue
        start, stop = max(0, center - 26), max(0, center + 26)
        cross = max(0, size // 2 - 26)
        np.moveaxis(out[t], axis, 0)[start:stop, cross:size // 2 + 26] = value
    return out
