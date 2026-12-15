"""Documentary cut of paired test actions and complete cohort learning curves."""
import json
import sys
from pathlib import Path

import imageio_ffmpeg as video
import numpy as np
from PIL import Image, ImageDraw

from .core import NAMES
from .records import load_movie
from vision.followup_replay import text, WHITE, MINT, BLUE, DIM, CORAL, EMPTY

BG = "#0b1420"


def header(label,title,subtitle):
    im = Image.new("RGB",(1280,720),BG)
    d = ImageDraw.Draw(im)
    text(d,58,44,"RHYTHM SWARM     /     OD9      •      "+label,19,MINT,True)
    text(d,58,88,title,40,WHITE,True)
    text(d,58,151,subtitle,22,DIM)
    return im,d


def panel(d,left,t,log,name,color):
    x = left+22
    d.rounded_rectangle((left,211,left+325,625),16,"#132435")
    text(d,x,237,name,23,color,True)
    j = log["judgments"]
    n = j[:,0].searchsorted(t,"right")
    downs = log["down"]
    k = downs.searchsorted(t,"right")
    active = k and log["up"][k-1]>t
    pending = log["commands"].searchsorted(t,"right")>k
    d.rounded_rectangle((x,291,x+282,369),10,color if active else EMPTY)
    text(d,x+18,313,"DOWN" if active else "Pending" if pending else "UP",
         29,BG if active else WHITE,True)
    d.line((x,429,x+282,429),EMPTY,4)
    for moment in downs[downs.searchsorted(t-1500):k]:
        pos = x+282-round((t-moment)*282/1500)
        d.line((pos,414,pos,444),color,4)
    text(d,x,456,f"{k} key presses",18,DIM)
    text(d,x,518,"Latest judgment",17,DIM)
    if n:
        _,result,when = j[n-1]
        delta = f"   {when-log['presentation'][n-1]:+d} ms" if when>=0 else "   timeout"
        text(d,x,556,NAMES[result]+delta,25,CORAL if result==5 else WHITE,True)
    else:
        text(d,x,556,"—",25,WHITE,True)


def pair(out,seed,stage):
    file = out/f"{seed}_{stage}_initial.npz"
    cfg,bank,ids,before = load_movie(file)
    with np.load(out/f"{seed}_{stage}_plastic.npz") as f:
        after = dict(f)
    assert cfg["sensor"]==json.loads(str(after["config"]))["sensor"]
    np.testing.assert_array_equal(before["presentation"],after["presentation"])
    unseen = stage=="transfer"
    title = "Unfamiliar speeds and rhythm" if unseen else "Can it learn when to tap?"
    im,d = header(f"SEED {seed}     /     "+("TRANSFER" if unseen else "FAMILIAR"),title,
                  "Both players see the same screen. A falling bar should meet the dark stripe at key down.")
    text(d,58,661,"200 Hz monitor     /     8× slow motion     /     Key traces show the last 1.5 seconds",18,DIM)
    for i in range(620):
        frame = im.copy()
        frame.paste(Image.fromarray(np.rint(bank[ids[i]]*255).astype("uint8")),(432,210))
        d = ImageDraw.Draw(frame)
        t = 5*(i+1)
        panel(d,58,t,before,"Untrained",BLUE)
        panel(d,897,t,after,"After 2,000 notes",MINT)
        text(d,1090,661,f"{t/1000:5.3f} s",18,WHITE,True)
        yield frame


def cohort(out):
    rows = json.loads((out/"train.json").read_text())
    im,d = header("ALL 12 SEEDS     /     ONLINE TRAINING","How did first attempts change?",
                  "Each dot covers 250 training notes. Thin lines show individual players. The thick line is the mean.")
    for x,metric,label,color in [(58,"first_hit","Meh or better",BLUE),(664,"first_great","Great or better",MINT)]:
        text(d,x,226,label,24,color,True)
        values = np.array([[b[metric] for b in r["plastic"]["blocks"]] for r in rows.values()])
        for pct in range(0,101,25):
            y = 586-2.8*pct
            d.line((x+60,y,x+540,y),EMPTY,2)
            text(d,x,y-7,f"{pct}%",17,DIM)
        def points(v):
            return [(x+60+i*68,586-280*z) for i,z in enumerate(v)]
        for v in values:
            d.line(points(v),"#465a6d",2)
        xy = points(values.mean(axis=0))
        d.line(xy,color,5)
        for i,(u,y) in enumerate(xy):
            d.ellipse((u-5,y-5,u+5,y+5),color)
            if i in (0,3,7):
                text(d,u-18,606,str(250*(i+1)),17,DIM)
                text(d,u-18,y-30,f"{values[:,i].mean():.0%}",18,color,True)
    text(d,58,663,"Scheduled notes     /     Empty first presses and misses count as failures.",19,DIM)
    return im


def render(out):
    seed = json.loads((out/"study.json").read_text())["config"]["seeds"][0]
    dest = out/"comparison.mp4"
    if dest.exists():
        raise FileExistsError(dest)
    writer = video.write_frames(str(dest),(1280,720),fps=25,codec="libx264",
                                quality=8,macro_block_size=1)
    writer.send(None)
    try:
        for frame in pair(out,seed,"familiar"):
            writer.send(frame.tobytes())
        chart = cohort(out).tobytes()
        for _ in range(175):
            writer.send(chart)
        for frame in pair(out,seed,"transfer"):
            writer.send(frame.tobytes())
    finally:
        writer.close()
    reader = video.read_frames(str(dest))
    info = next(reader)
    assert info["size"]==(1280,720) and info["fps"]==25
    assert sum(1 for _ in reader)==1415
    print(dest,"1415 verified frames")


if __name__=="__main__":
    render(Path(sys.argv[1]))
