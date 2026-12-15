"""Document the timing diagnostic from saved pixel recipes and KC snapshots."""
from pathlib import Path
import json
import sys

import imageio_ffmpeg as video
import numpy as np
from PIL import Image, ImageDraw

from .crossing import render, SPEEDS, SEEDS
from .followup_replay import text, MINT, DIM, WHITE, CORAL, BLUE, EMPTY


def base(title, caption):
    im = Image.new("RGB", (1280, 720), "#0b1420")
    draw = ImageDraw.Draw(im)
    text(draw, 58, 45, "RHYTHM SWARM    /    CROSSING   001", 19, MINT, True)
    text(draw, 58, 88, title, 38, WHITE, True)
    text(draw, 58, 150, caption, 22, DIM)
    return im, draw


def build(folder):
    runs = json.loads((folder/"manifest.json").read_text())
    scores = json.loads((folder/"scores.json").read_text())
    with np.load(folder/"kc.npz") as f:
        kc = f["combined_818"]
    film = video.write_frames(str(folder/"crossing.mp4"), (1280,720), fps=25,
                              codec="libx264", quality=8, macro_block_size=1)
    film.send(None)

    def hold(image, n):
        pixels = image.tobytes()
        for _ in range(n):
            film.send(pixels)

    try:
        for index, speed in enumerate(SPEEDS):
            example = 200*index+100
            spec = runs["cases"][example]
            assert spec["speed"] == speed
            movie = render(spec)[-41:]
            frame, d = base(f"Approaching the stripe   /   {speed:,} px per second",
                            "First held-out example at this speed. All overlays were added after recording.")
            text(d, 58, 205, "Screen   ·   16× slow motion", 20, WHITE, True)
            text(d, 539, 205, "147 modeled Kenyon cells   /   channel mixture 818", 21, WHITE, True)
            text(d, 539, 244, "Each dot is one cell. Brighter dots indicate more activity.", 19, DIM)
            for t in range(41):
                im = frame.copy()
                d = ImageDraw.Draw(im)
                im.paste(Image.fromarray((movie[t]*255).astype("uint8")), (58, 248))
                for j in range(3):
                    ready = t >= 32+4*j
                    y = 292+j*100
                    text(d, 542, y+19, ("−40 ms", "−20 ms", "0 ms")[j], 20, MINT if ready else DIM, True)
                    for i, value in enumerate(kc[example,j]):
                        x, h = 672+11*(i%49), y+14*(i//49)
                        strength = np.sqrt(value/max(float(kc[example].max()),1e-9))
                        color = (int(32+80*strength),int(54+184*strength),int(73+135*strength))
                        d.ellipse((x,h,x+8,h+8), color if ready else EMPTY)
                text(d, 542, 596, "Brightness scaled within this example. Times are relative", 19, DIM)
                text(d, 542, 625, "to center alignment. No action was taken.", 19, DIM)
                hold(im, 2)
                if t in (32,36,40):
                    hold(im, 40)
        im,d = base("Can we distinguish moments 20 ms apart?",
                    "Held-out accuracy at mixed speeds. A constant guess gives 50%.")
        text(d, 62, 234, "Signal", 20, DIM)
        text(d, 467, 234, "−40 vs −20 ms", 20, DIM)
        text(d, 860, 234, "−20 vs 0 ms", 20, DIM)
        lines = [("Stripe alone", scores["stripe"]["mixed"], DIM),
                 ("Receptor image", scores["retina"]["mixed"], BLUE),
                 ("Motion channels", scores["motion"]["mixed"], BLUE),
                 ("All ten visual channels", scores["all"]["mixed"], BLUE)]
        for kind, desc in (("combined","Measured wiring"), ("shuffled","Shuffled wiring")):
            mean = np.mean([scores[f"{kind}_{seed}"]["mixed"] for seed in SEEDS], 0)
            lines.append((desc, mean, MINT if kind == "combined" else CORAL))
        for j,(name, pair, color) in enumerate(lines):
            y = 282+52*j
            text(d, 62, y, name, 22, WHITE)
            for i, value in enumerate(pair):
                x = 467+393*i
                d.rectangle((x,y,x+230,y+21), EMPTY)
                d.rectangle((x,y,x+int(value*230),y+21), color)
                d.line((x+115,y-4,x+115,y+24), WHITE, 2)
                text(d, x+245,y, f"{value:.1%}", 21, color, True)
        text(d, 62, 622, "Wiring rows average three synthetic channel mixtures. These are offline probes.", 21, DIM)
        text(d, 62, 655, "The fly received no labels or timing feedback.", 21, DIM)
        hold(im, 194)
        im.save(folder/"crossing.png")
    finally:
        film.close()
    reader = video.read_frames(str(folder/"crossing.mp4"))
    meta = next(reader)
    n = sum(1 for _ in reader)
    assert n == 800 and meta["fps"] == 25 and meta["size"] == (1280,720)
    print("Verified 32 s at 25 fps")


if __name__ == "__main__":
    build(Path(sys.argv[1]))
