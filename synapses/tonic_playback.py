"""Document a visual onset control and two post-record assumptions."""
import json
import sys
from pathlib import Path

import imageio_ffmpeg as ff
import numpy as np

from .tonic import constant, recovery
from .tonic_study import OUT, SOURCE, VIS, load, mean_change, CLOCKS
from .playback import panel, text, WHITE, DIM, MINT, BLUE, CORAL
from .visual_playback import screen, movie


def trajectories():
    cfg = json.loads((OUT / "study.json").read_text())
    rates = np.array(cfg["rate_hz"][1:])
    counts = np.array(cfg["contacts"])[:1]
    delta = (load(VIS, 800)["818"].astype(float) - load(VIS, 0)["818"])[:, cfg["slots"]]
    with np.load(OUT / "continuation/800_818.npz") as z:
        c, p = z["shock4_drive"][1], z["shock4_pre"][1]
        expected = z["shock4_0_means"][1, :2, 1]
    with np.load(SOURCE / "800_818_shock4.npz") as a, np.load(SOURCE / "0_818_shock4.npz") as b:
        w = (a["changes"] - b["changes"])[:, 2, 1, 1].mean(0)
    onset = np.array([mean_change(constant(delta, t, rates[1]), delta, counts)[0]
                      for t in range(1, 401)])
    with np.load(OUT / "800_818.npz") as z:
        np.testing.assert_allclose(onset[-1], z["shock4_tonic_mean"][int(np.argmax(cfg["rest_rates"])), 1, 0, 0])
    post = np.array([mean_change(recovery(w, p, c, rates, s)[0], delta, counts)[:, 0]
                     for s in np.linspace(0., 60., 251)])
    final = mean_change(recovery(w, p, c, rates, 300)[0], delta, counts)[:, 0]
    np.testing.assert_allclose(final, expected, atol=1e-11)
    return rates, onset, post, final


def curve(d, x, width, zero, scale, values, stop, color):
    pts = [(x + round(width*i/(len(values)-1)), zero-round(v*scale)) for i,v in enumerate(values[:stop+1])]
    if len(pts)>1:
        d.line(pts, color, 4)
    u,v = pts[-1]
    d.ellipse((u-5,v-5,u+5,v+5), fill=color)


def frames():
    rates, onset, post, final = trajectories()
    bank, ids = movie(800)
    for i in range(250):
        t = min(399, 2*i+1)
        im, d = panel("The model strengthens a connection without reward",
                      "Constant dopamine drive    /    800 px per second    /    projection 818    /    MBON12, first output")
        screen(im, bank, ids, t)
        text(d, 534, 217, "Change in input specific to the note", 24, WHITE, True)
        text(d, 534, 269, f"Steady release equivalent to {rates[1]:.3f} spikes/s", 20, DIM)
        d.line((540, 558, 1180, 558), DIM, 2)
        curve(d, 540, 640, 558, 220 / abs(onset).max(), onset, t, MINT)
        text(d, 538, 580, "0 s", 18, DIM)
        text(d, 1150, 580, "2 s", 18, DIM)
        text(d, 58, 656, "The model replays the note and stripe through both sets of weights. No feedback event occurs.", 21, WHITE)
        yield im
    for i in range(350):
        t = min(250, i)
        im, d = panel("The same punishment history has two possible endings",
                      "Mean of 12 PPL103 recordings    /    4 s punishment clock    /    1,000 ms alignment    /    simulated recovery")
        for j, color in enumerate((BLUE, MINT)):
            text(d, 68+520*j, 211, f"Recovery at {rates[j]:.3f} spikes/s", 23, color, True)
        zero = 439
        d.line((168, zero, 1168, zero), DIM, 2)
        text(d, 60, 315, "Stronger", 19, DIM)
        text(d, 60, 431, "Zero", 19, DIM)
        text(d, 60, 533, "Weaker", 19, DIM)
        for j,color in enumerate((BLUE, MINT)):
            curve(d, 168, 1000, zero, 147 / abs(post).max(), post[:,j], t, color)
        text(d, 167, 603, "End of recording", 18, DIM)
        text(d, 1080, 603, "+60 s", 18, DIM)
        if i >= 250:
            msg = f"At five minutes the modeled changes per unit coupling are {final[0]:+.3f} and {final[1]:+.3f}."
        else:
            msg = "Both start at the same learned state. Only the assumed firing rate after recording changes."
        text(d, 58, 660, msg, 21, WHITE)
        yield im
    report = json.loads((OUT / "continuation/summary.json").read_text())
    matched = json.loads((OUT / "summary.json").read_text())
    for i in range(300):
        im, d = panel("How often did the expected direction hold?",
                      "Each row covers 18 comparisons    /    3 speeds, 3 projections and 2 outputs    /    no motor actions")
        for j, label in enumerate(("Matched rates", "All rate pairs", "All 160 traces")):
            text(d, 474+255*j, 232, label, 22, DIM)
        for j, (key,label) in enumerate(zip(CLOCKS, ("Punishment at 4 s", "Punishment at 5 s", "Feeding"))):
            y = 310 + j*79
            text(d, 60, y, label, 25, WHITE, True)
            rows = [v for k,v in report.items() if k.startswith(key)]
            same = sum(all(r[f"{key}_{cell}"]["signs"]) for r in matched.values() for cell in range(2))
            for k,n in enumerate([same, sum(v["corners"]["sign"] for v in rows), sum(v["trials"]["sign"] for v in rows)]):
                if i >= 30*k:
                    text(d, 480+255*k, y, f"{n} / 18", 26, (MINT,BLUE,CORAL)[k], True)
        if i >= 95:
            text(d, 60, 573, "No comparison passed the full timing test.", 28, WHITE, True)
        text(d, 60, 652, "Huang, Luo et al. 2024    /    Zenodo 10998457    /    CC BY 4.0    /    simulated continuations", 19, DIM)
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
