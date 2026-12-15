"""Make a compact, silent viewing copy from recorded results, independent of FlyVis."""
import csv
import json
from pathlib import Path
import sys

import imageio_ffmpeg as video
from PIL import Image, ImageDraw, ImageFont
import numpy as np

from .probes import square

MINT, CORAL, BLUE = "#76efd3", "#ff967a", "#89b9ff"
WHITE, DIM, EMPTY = "#eff6ff", "#a6b8ce", "#223649"
FONTS = {}


def text(draw, x, y, label, size=22, color=WHITE, bold=False):
    key = size, bold
    if key not in FONTS:
        FONTS[key] = ImageFont.truetype("segoeuib.ttf" if bold else "segoeui.ttf", size)
    draw.text((x, y), label, font=FONTS[key], fill=color, anchor="lt")


def page(part, title, subtitle):
    image = Image.new("RGB", (1280, 720), "#0b1420")
    d = ImageDraw.Draw(image)
    text(d, 60, 40, f"RHYTHM SWARM     /     VISION     ·     {part}   OF   4", 19, MINT, True)
    text(d, 60, 85, title, 40, bold=True)
    text(d, 60, 148, subtitle, 23, DIM)
    return image, d


def render(folder):
    scores = json.loads((folder/"000_results.json").read_text())
    with (folder/"margins.csv").open() as f:
        margins = list(csv.DictReader(f))
    with np.load(folder/"traces.npz") as f:
        edges = dict(f)
    frames = video.write_frames(str(folder/"followup.mp4"), (1280, 720), fps=25,
                                codec="libx264", quality=8, macro_block_size=1)
    frames.send(None)

    def show(im, count=1):
        pixels = im.tobytes()
        for _ in range(count):
            frames.send(pixels)

    try:
        im, d = page(1, "Do the same cells fail in every model?",
                     "Each column is one FlyVis model. Each row is a motion channel.")
        for i, cell in enumerate(("T4a", "T4b", "T4c", "T4d", "T5a", "T5b", "T5c", "T5d")):
            y = 225+43*i
            text(d, 60, y, cell, 21, WHITE, True)
            for k in range(50):
                x = 140+k*21
                rows = [r for r in margins if r["cell"] == cell and int(r["model"]) == k]
                assert len(rows) == 2
                ok = all(float(r["original_"+m]) > 0 for r in rows for m in ("direction","contrast"))
                d.rounded_rectangle((x,y,x+16,y+26), 3, MINT if ok else CORAL)
        text(d, 60, 600, "Passed at both steps", 22, MINT, True)
        text(d, 335, 600, "Missed at least one check", 22, CORAL, True)
        text(d, 60, 652, "At 1,000 px/s, no model passed every channel. We kept model 000.", 23)
        show(im, 150)
        for speed in (169, 325, 1000):
            traces = [(edges[f"{p}_down_{speed}_5"]-edges[f"blank_{speed}_5"])[:,5].mean(1)
                      for p in ("on", "off")]
            mid = len(traces[0])//2
            base, d = page(2, f"Downward edges   /   {speed:,} px per second",
                          "T4d response relative to grey, averaged over seven central positions.")
            text(d, 62, 218, "Bright edge", 21, MINT, True)
            text(d, 328, 218, "Dark edge", 21, CORAL, True)
            text(d, 632, 218, "Measured activity   /   ±0.30", 21, DIM)
            d.line((632, 376, 1215, 376), DIM)
            d.line((830, 255, 830, 495), EMPTY, 2)
            text(d, 632, 530, "−100 ms", 18, DIM)
            text(d, 794, 530, "Crossing", 18, DIM)
            text(d, 1130, 530, "+195 ms", 18, DIM)
            for j in range(60):
                im = base.copy()
                d = ImageDraw.Draw(im)
                n = min(416, max(0, 208+round((j-20)*speed/200)))
                for idx, color in enumerate((MINT, CORAL)):
                    x = 62+266*idx
                    d.rectangle((x,260,x+235,495), "#808080")
                    if n:
                        d.rectangle((x,260,x+235,259+round(236*n/416)), "white" if not idx else "black")
                    line = [(632+round(t*583/59),376-round(400*float(traces[idx][mid-20+t])))
                            for t in range(j+1)]
                    if j:
                        d.line(line, color, 4)
                text(d, 62, 614, "Model 000    /    5 ms steps    /    16× slow motion", 21, DIM)
                show(im, 2)
            show(im, 30)
        im, d = page(3, "How small and how fast?",
                     "Bright squares compared with a grey screen. Each cell shows minimum peak change.")
        for i, row in enumerate(scores["grid"]):
            x, y = 225+163*(i%6), 255+52*(i//6)
            if i < 6:
                text(d, x+12, 212, f"{row['speed']:,} px/s", 19, DIM)
            if i%6 == 0:
                text(d, 62, y+10, f"{row['width']} px", 21, WHITE, True)
            d.rounded_rectangle((x,y,x+148,y+43), 6, "#19453f" if row["passed"] else "#482d30")
            text(d, x+39, y+10, f"{row['min_peak']:.3f}", 22, MINT if row["passed"] else CORAL, True)
        text(d, 60, 600, "28 of 36 passed the 0.01 signal cutoff and all six direction comparisons.", 23)
        text(d, 60, 650, "This engineering cutoff is not a measured animal threshold.", 21, DIM)
        show(im, 175)
        spec = json.loads((folder/"example.json").read_text())
        clips = [square(**case["args"]) for case in spec]
        assert np.array_equal(clips[0][-1], clips[1][-1])
        for t in range(41):
            im, d = page(4, "The same image can have two histories",
                         "One unseen pair. The squares end at the same pixels after opposite movements.")
            for i, label in enumerate(("Moving up", "Moving down")):
                x = 60+310*i
                text(d, x, 225, label, 21, WHITE, True)
                im.paste(Image.fromarray((clips[i][t]*255).astype("uint8")).resize((288,288)), (x,270))
            text(d, 715, 230, "Held-out accuracy", 24, WHITE, True)
            text(d, 715, 286, "Task", 19, DIM)
            text(d, 910, 286, "Retina", 19, DIM)
            text(d, 1060, 286, "Motion cells", 19, DIM)
            for j, (task, data) in enumerate(scores["pairs"].items()):
                y = 340+j*65
                text(d, 715, y, task.title(), 23)
                for x, key in [(910, "retina"), (1060, "motion")]:
                    text(d, x, y, f"{data[key]['accuracy']:.1%}", 25, BLUE if key=="retina" else MINT, True)
            text(d, 60, 610, "An offline diagnostic reads the saved signals. No fly policy has been trained.", 23)
            show(im, 3)
        show(im, 102)
        im.save(folder/"comparison.png")
    finally:
        frames.close()
    reader = video.read_frames(str(folder/"followup.mp4"))
    meta = next(reader)
    count = sum(1 for _ in reader)
    assert count == 1000 and meta["size"] == (1280,720) and meta["fps"] == 25
    print("Verified 1,000 frames, 40 seconds.")


if __name__ == "__main__":
    render(Path(sys.argv[1]))
