"""Document the early peak and the crossed replay from the saved interventions."""
import json
from pathlib import Path
import sys

import imageio_ffmpeg as ff
import numpy as np

from .playback import panel, text, WHITE, BLUE, MINT, DIM
from .specificity import OUT
from .visual_playback import screen, movie


def trace(d, curve, y, t, color):
    left, width = 530, 650
    x = lambda i: left + round(i * width / 399)
    low, high = min(0., curve.min()), max(0., curve.max())
    level = lambda v: y - 93 + round(126 * (high - v) / (high - low))
    d.rectangle((x(127), y - 100, x(239), y + 40), "#153041")
    d.line((left, level(0), left + width, level(0)), DIM, 1)
    points = [(x(i), level(v)) for i, v in enumerate(curve[:t + 1])]
    if len(points) > 1:
        d.line(points, color, 3)
    d.line((x(t), y - 100, x(t), y + 40), WHITE, 1)
    p = int(curve.argmax())
    if t >= p:
        a, b = x(p), level(curve[p])
        d.ellipse((a - 6, b - 6, a + 6, b + 6), fill=color)


def frames():
    bank, ids = movie(800)
    folder = OUT / "crossed"
    report = json.loads((folder / "summary.json").read_text())
    with np.load(folder / "800_819.npz") as z:
        instant = z["instant_four_probes"]
        train = z["train_four_probes"]
    def crossed(a):
        return (a[0, 0] - a[0, 1]) - (a[1, 0] - a[1, 1])
    first = instant[0, 0] - instant[1, 1]
    for section, pair in enumerate(((first, crossed(instant)), (crossed(instant), crossed(train)))):
        for i in range(300):
            t = min(399, i * 2 + 1)
            if section == 0:
                title = "Why did the response peak before the note?"
                sub = "Same 1,000 ms intervention    /    800 px per second    /    projection 819    /    quarter speed"
                labels = ("Pair each screen with its own weights", "Test both screens with each set of weights")
                footer = "Shading marks note visibility. Each curve shows loss of input to MBON05 on its own scale."
            else:
                title = "A longer signal moves the peak"
                sub = "Both screens through both learned states    /    same onset and speed    /    quarter speed"
                labels = ("One 5 ms sample", "Five pulses over 580 ms")
                footer = "The short pulse tests the model’s timing limit. Its duration is a simulation choice."
            im, d = panel(title, sub)
            screen(im, bank, ids, t)
            text(d, 58, 636, f"{(t+1)*5:>4} ms    /    " + ("Note visible" if ids[t] else "Stripe only"), 21, WHITE)
            for j, color in enumerate((MINT, BLUE)):
                data = pair[j][1]
                peak = int(data.argmax())
                y = 350 + 210*j
                text(d, 530, y-147, labels[j], 21, color, True)
                trace(d, data, y, t, color)
                if t >= peak:
                    text(d, 1004, y+49, f"Peak at {5*(peak+1)} ms", 20, color, True)
            text(d, 58, 682, footer, 18, DIM)
            yield im
    for i in range(300):
        im, d = panel("Does the peak follow a later signal?",
                      "Peak loss of input to MBON05    /    moving note isolated    /    projection 819 at 800 px per second")
        text(d, 60, 225, "Signal onset", 23, DIM)
        for k, onset in enumerate((900, 1000, 1100)):
            text(d, 473 + 240*k, 225, f"{onset:,} ms", 23, DIM)
        for j, kind in enumerate(("instant", "train")):
            y = 304 + j*90
            color = (MINT, BLUE)[j]
            text(d, 60, y, ("One sample", "Five pulses")[j], 27, color, True)
            for k, val in enumerate(report[kind]["800_819"]["crossed"]["ms"]):
                if i >= 16*k:
                    text(d, 473 + 240*k, y, f"{val:,} ms", 27, WHITE, True)
            if i >= 80:
                count = sum(r["crossed"]["ordered"] and r["crossed"]["visible"] for r in report[kind].values())
                text(d, 60, 520 + j*50, f"{count} of 9 conditions had later peaks during the note with " +
                     ("a single sample." if j == 0 else "five pulses."), 24, color, True)
        d.line((60, 476, 1200, 476), "#284155", 2)
        text(d, 60, 656, "Three speeds and three projections. This test measures synaptic input. No key was pressed.", 21, DIM)
        yield im


def render(dest):
    if dest.exists():
        raise FileExistsError(dest)
    writer = ff.write_frames(str(dest), (1280, 720), fps=25, codec="libx264", quality=8,
                             macro_block_size=1, output_params=["-movflags", "+faststart"])
    writer.send(None)
    try:
        for im in frames():
            writer.send(im.tobytes())
    finally:
        writer.close()
    reader = ff.read_frames(str(dest))
    info = next(reader)
    assert info["fps"] == 25 and info["size"] == (1280, 720)
    assert sum(1 for _ in reader) == 900
    print("Decoded 900 frames")


if __name__ == "__main__":
    render(Path(sys.argv[1]))
