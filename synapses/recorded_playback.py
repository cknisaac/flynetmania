"""Render the dopamine event raster, visual sensitivity and individual results."""
from pathlib import Path
import json
import sys
import numpy as np
import imageio_ffmpeg as ff
from vision.followup_replay import text, WHITE, DIM, BLUE, CORAL, MINT, EMPTY
from .playback import panel
from .recorded import OUT, PHYS, by_fly
from .visual_playback import screen, movie


def frames(folder):
    data=by_fly(json.loads((PHYS/"events.json").read_text()))
    flies=[data["PPL103","sucrose",f][1] for f in range(1,11)]
    for i in range(250):
        t=min(15000,75*(i+1))
        im,d=panel("A reward can reduce dopamine neuron firing",
                   "Recorded PPL103 spikes    /    one fly per row    /    each mark is one detected spike")
        d.rectangle((506,202,850,528),EMPTY)
        text(d,513,213,"Sucrose delivery",20,WHITE,True)
        for k,events in enumerate(flies):
            y=256+27*k
            text(d,77,y,f"{k+1:02}",16,DIM)
            for v in events[events<t]:
                x=162+v*.0688
                d.line((x,y,x,y+16),MINT if 5000<=v<10000 else BLUE,1)
        for j in range(4):
            text(d,150+j*344,546,f"{5*j} s",18,DIM)
        x=162+t*.0688
        d.line((x,244,x,530),WHITE,2)
        if i>=166:
            text(d,58,595,"Mean firing fell from 16.86 to 8.18 spikes/s during feeding.",26,WHITE,True)
        text(d,58,659,"Huang, Luo et al. 2024    /    Zenodo 10998457    /    CC BY 4.0    /    plotted from spike times",19,DIM)
        yield im
    bank,ids=movie(800)
    with np.load(folder/"800_818_sucrose5.npz") as f:
        states=f["sample"][1]
    scale=np.max(np.abs(states))
    for i in range(250):
        t=min(2000,10*(i+1))
        im,d=panel("What would those spikes change?",
                   "Fly 01 paired offline with a simulated note    /    quarter speed    /    five-second learning rule")
        screen(im,bank,ids,t//5-1)
        text(d,530,220,"Recorded spikes    /    4 to 6 s",22,WHITE,True)
        d.rectangle((530,268,1200,306),EMPTY)
        for v in flies[0]:
            if 4000<=v<4000+t:
                x=530+(v-4000)*.335
                d.line((x,270,x,304),BLUE,2)
        d.line((865,264,865,310),WHITE,2)
        text(d,530,339,"47 visual inputs to two MBON12 cells",22,WHITE,True)
        for k,v in enumerate(states[t]):
            x=530+k*14
            y=471-round(v*82/scale)
            d.rectangle((x,min(y,471),x+10,max(y,471)),MINT if v>0 else CORAL)
        d.line((530,471,1195,471),DIM,2)
        text(d,530,584,"Stronger",22,MINT,True)
        text(d,840,584,"Weaker",22,CORAL,True)
        text(d,58,652,"Predicted change per unit coupling    /    actual synaptic strength remains unknown    /    no keys",20,DIM)
        yield im
    report=json.loads((folder/"summary.json").read_text())
    passed=[(k,v) for k,v in sorted(report.items()) if k.startswith("sucrose5_transmitted_prior_")
            and v["expected_sign"] and v["ordered"]]
    assert len(passed)==4
    for i in range(400):
        im,d=panel("Four of 18 group averages passed both checks",
                   "Feeding trials    /    prior firing baseline    /    expected sign and progressively later peaks")
        text(d,58,220,"Speed    Mix    Cell",20,DIM,True)
        text(d,365,220,"Mean curve peaks in ms",20,DIM,True)
        text(d,745,220,"Individual recordings",20,DIM,True)
        for n in range(10):
            text(d,745+n*46,263,f"{n+1:02}",18,DIM)
        for j,(name,row) in enumerate(passed):
            speed,mix,cell=name.split("_")[-3:]
            y=320+65*j
            text(d,58,y,f"{speed}       {mix}       {int(cell)+1}",23,WHITE)
            text(d,365,y,"   /   ".join(map(str,row["population_ms"])),23,BLUE)
            ok=np.array(row["individual_ordered"])&np.all(np.array(row["individual_mean"])>0,axis=1)
            assert ok.sum()==1
            for n,item in enumerate(ok):
                x=754+46*n
                d.ellipse((x-10,y+1,x+10,y+21),fill=MINT if item and i>=n*10+40 else EMPTY)
        if i>=140:
            text(d,58,587,"Only one recording passed in each row.",29,MINT,True)
        text(d,58,655,"Green dots passed both checks. The same ten recordings were reused in each condition.",20,DIM)
        yield im


def render(dest):
    if dest.exists():
        raise FileExistsError(dest)
    writer=ff.write_frames(str(dest),(1280,720),fps=25,codec="libx264",quality=8,macro_block_size=1)
    writer.send(None)
    try:
        for im in frames(OUT):
            writer.send(im.tobytes())
    finally:
        writer.close()
    reader=ff.read_frames(str(dest))
    info=next(reader)
    assert info["size"]==(1280,720) and info["fps"]==25 and sum(1 for _ in reader)==900
    print("900 frames decoded")


if __name__=="__main__":
    render(Path(sys.argv[1]))
