"""Render saved sensory activity. No simulated activity is inferred by the viewer."""
import json
from pathlib import Path
import sys

import imageio_ffmpeg as video
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .stimuli import movie


def inspect(folder):
    """Additional diagnostics, separate from the original signed comparisons."""
    mask = np.linalg.norm(np.load(folder / "centers.npy") - 208, axis=1) <= 16
    report = {}
    for step in (5, 2.5):
        def trace(name):
            with np.load(folder / f"{name}_{step}.npz") as f:
                return f["activity"][:, :, mask].mean(axis=-1)
        blank = trace("blank")
        report[str(step)] = {
            "full_flash_peak_ms_from_onset": {
                k: ((np.abs(trace(k) - blank)[20:, :2].argmax(0) + 1) * 5).tolist()
                for k in ("flash_on", "flash_off")
            },
            "T4d_signed_extrema_vs_blank": {
                name: [float(fn((trace(name)-blank)[25:90, 5])) for fn in (np.min, np.max)]
                for name in ("on_down", "on_up", "off_down", "off_up")
            },
        }
    return report


def render(folder, destination):
    meta = json.loads((folder / "manifest.json").read_text())
    yx = np.load(folder / "centers.npy")
    with np.load(folder / "blank_5.npz") as f:
        blank = f["activity"]
    bg, white, muted, mint, coral = "#0b1420", "#ecf2fb", "#a2b5c8", "#69e6c2", "#ff9979"
    fonts = {}

    def font(px, bold=False):
        key = px, bold
        if key not in fonts:
            fonts[key] = ImageFont.truetype("segoeuib.ttf" if bold else "segoeui.ttf", px)
        return fonts[key]

    titles = {"blank": "Neutral grey", "still": "Stationary square",
              "flash_on": "Bright flash", "flash_off": "Dark flash",
              "speed_0.5": "Downward square   /   0.5× speed",
              "speed_1.5": "Downward square   /   1.5× speed"}
    for direction in ("up", "down", "left", "right"):
        for key, label in [("on", "Bright edge"), ("off", "Dark edge"), ("spot", "Square")]:
            titles[f"{key}_{direction}"] = f"{label} moving {direction}"
    writer = video.write_frames(str(destination), (1280, 720), fps=25,
                                codec="libx264", quality=8, macro_block_size=1)
    writer.send(None)
    try:
        for number, (name, spec) in enumerate(meta["trials"].items(), 1):
            with np.load(folder / f"{name}_5.npz") as f:
                eye, response = f["retina"], f["activity"] - blank
            screen = movie(**spec)
            base = Image.new("RGB", (1280, 720), bg)
            draw = ImageDraw.Draw(base)
            draw.text((50, 30), "RHYTHM SWARM     /     01   VISION", mint, font(18, True))
            draw.text((50, 65), titles[name], white, font(37, True))
            draw.text((1218, 34), f"TRIAL   {number:02d}  /  18", muted, font(18, True), anchor="ra")
            for x, label in [(50, "Screen"), (454, "721 receptors"), (858, "Central motion response")]:
                draw.text((x, 148), label, white, font(24, True))
            draw.text((50, 582), "416 × 416 px    /    200 Hz", muted, font(18))
            draw.text((454, 582), "13 × 13 px per sample", muted, font(18))
            draw.text((858, 582), "Change from grey    /    ±1.5 units", muted, font(18))
            draw.text((50, 656), "FlyVis   0000 / 000      •      8× slow motion      •      No learning", white, font(19))
            center = np.linalg.norm(yx - 208, axis=1) <= 16
            bars = response[:, 2:, center].mean(axis=-1)
            for j in range(8):
                y = 202 + 45*j
                label = meta["channels"][j+2] + "  " + ("←", "→", "↑", "↓")[j%4]
                draw.text((858, y), label, mint if j < 4 else coral, font(21, True))
                draw.rectangle((948, y+7, 1220, y+21), "#1d2e41")
                draw.line((1084, y+3, 1084, y+25), muted)
            coords = [(454 + int(x*0.89), 190 + int(y*0.89)) for y, x in yx]
            for t in range(100):
                canvas = base.copy()
                draw = ImageDraw.Draw(canvas)
                canvas.paste(Image.fromarray((screen[t]*255).astype("uint8")).resize((370, 370)), (50, 190))
                for (x, y), value in zip(coords, (eye[t]*255).astype("uint8").tolist()):
                    draw.ellipse((x-5, y-5, x+5, y+5), (value,)*3)
                for j, value in enumerate(bars[t]):
                    x = 1084 + round(float(np.clip(value/1.5, -1, 1))*136)
                    y = 209 + 45*j
                    if x != 1084:
                        draw.rectangle((min(x,1084), y, max(x,1084), y+14), mint if j < 4 else coral)
                draw.text((1220, 656), f"{(t+1)*5:03d} ms   /   500 ms", white, font(19), anchor="ra")
                draw.rectangle((50, 634, 1220, 636), "#283849")
                draw.rectangle((50, 634, 50+round(1170*(t+1)/100), 636), mint)
                writer.send(canvas.tobytes())
    finally:
        writer.close()
    reader = video.read_frames(str(destination))
    info = next(reader)
    count = 0
    for count, pixels in enumerate(reader, 1):
        if count == 660:
            Image.frombytes("RGB", info["size"], pixels).save(destination.with_suffix(".png"))
    if count != 100*len(meta["trials"]) or info["size"] != (1280, 720):
        raise ValueError("Incomplete viewing replay")
    print(f"Decoded {count} frames at {info['fps']} fps.")


if __name__ == "__main__":
    folder, out = map(Path, sys.argv[1:3])
    out.mkdir(exist_ok=True, parents=True)
    diagnostics = inspect(folder)
    print(diagnostics)
    (out / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2)+"\n")
    render(folder, out / "vision.mp4")
