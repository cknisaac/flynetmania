"""Make the fixed-input visual timing comparison from the archived trial arrays."""
import json
import sys
from pathlib import Path
import imageio_ffmpeg as ff
import numpy as np
from PIL import Image
from vision.followup_replay import text, WHITE, MINT, CORAL, BLUE, DIM, EMPTY
from .visual_input import movie, load, OUT
from .visual_delay import inputs
from .playback import panel, line


def screen(im, bank, ids, t):
    im.paste(Image.fromarray(np.rint(255*bank[ids[t]]).astype("uint8")), (58,205))


def frames(folder):
    bank,ids=movie(800)
    load(folder,800)
    with np.load(folder/"800_818_middle.npz") as f:
        history=f["history"]
        before=f["before"]
        delta=f["delta"]
    with np.load(folder/"0_818_middle.npz") as f:
        effect=delta-f["delta"]
    report=json.loads((folder/"summary.json").read_text())["streams"]
    pulses=inputs()[100]
    slots=len(history[0])
    for i in range(350):
        t=2*i if i<200 else 400+28*(i-200)
        if i==349:
            t=len(pulses)-1
        w=history[t+1]
        change=w-history[0]
        im,d=panel("One moving note, 40 changing connections",
                   "Visual input to MBON05    /    800 px per second    /    projection 818    /    half strength")
        screen(im,bank,ids,t)
        text(d,530,213,"Dopamine stimulus",22,WHITE,True)
        text(d,810,213,"ON" if pulses[t] else "OFF",22,MINT if pulses[t] else DIM,True)
        d.rectangle((530,261,1210,281),EMPTY)
        for start in np.flatnonzero(np.diff(pulses)>0)+1:
            d.rectangle((530+start*1.7,261,530+(start+20)*1.7,281),BLUE)
        if t<400:
            d.line((530+t*1.7,251,530+t*1.7,290),WHITE,3)
        text(d,530,303,"0 s",17,DIM)
        text(d,1178,303,"2 s",17,DIM)
        text(d,530,362,"Synaptic strength relative to the starting point",22,WHITE,True)
        for k in range(slots):
            x=530+17*k
            y=494-round(change[k]*3500)
            d.rectangle((x,min(y,494),x+12,max(y,494)),MINT if change[k]>0 else CORAL)
        d.line((530,494,1210,494),DIM,2)
        text(d,530,594,f"{(change>0).sum()} stronger",22,MINT,True)
        text(d,837,594,f"{(change<0).sum()} weaker",22,CORAL,True)
        text(d,58,653,f"{(t+1)*.005:.2f} s    /    "+("quarter speed" if i<200 else "accelerated"),20,DIM)
        text(d,530,653,"Independent stimulation    /    no key or game reward",20,DIM)
        yield im
    after=before-delta[100]
    scale=max(before.max(),after.max())*1.05
    for i in range(250):
        t=min(i*2+1,399)
        im,d=panel("The same pixels now deliver a different signal",
                   "Replay with weights held at their starting and ending values    /    no further learning")
        screen(im,bank,ids,t)
        text(d,530,218,"Visual drive to MBON05",24,WHITE,True)
        for x,label,color,a in [(530,"Before",BLUE,before),(852,"After",CORAL,after)]:
            text(d,x,278,f"{label}    {a[t]:.4f}",22,color,True)
            line(d,(530,333,680,230),a[:t+1],scale,color,399)
        d.rectangle((530,333,1210,563),outline=EMPTY,width=2)
        d.line((530+680*t/399,333,530+680*t/399,563),WHITE,1)
        text(d,530,588,"0 s",19,DIM)
        text(d,1178,588,"2 s",19,DIM)
        text(d,58,653,f"{(t+1)*.005:.2f} s    /    quarter speed",20,DIM)
        text(d,530,653,"Model units    /    actual spike rates remain unknown",20,DIM)
        yield im
    selected=[80,100,120]
    curves=effect[selected]
    peaks=curves.argmax(1)
    assert (5*(peaks+1)).tolist()==report["800_818_middle"]["probes_ms"]
    total=len(report)
    passed=sum(r["ordered"] for r in report.values())
    tied=sum(len(set(r["probes_ms"]))==1 for r in report.values())
    for i in range(400):
        t=min(2*i+1,399)
        im,d=panel("Did the peak move with the dopamine pulse?",
                   "Reduction in visual drive after subtracting the stripe-only control    /    common scale")
        for j,(curve,p,color) in enumerate(zip(curves,peaks,[BLUE,MINT,CORAL])):
            y=212+117*j
            text(d,58,y+18,f"{900+j*100} ms",26,color,True)
            text(d,58,y+57,"pulse onset",18,DIM)
            d.line((270,y+78,960,y+78),EMPTY,2)
            line(d,(270,y,690,78),curve[:t+1],.106,color,399)
            if t>=p:
                a=270+round(690*p/399)
                d.line((a,y-4,a,y+94),WHITE,2)
                text(d,996,y+17,f"{(p+1)*5} ms peak",24,WHITE,True)
                text(d,996,y+57,f"{curve[p]:.5f} units",19,color)
        text(d,270,566,"0 s",17,DIM)
        text(d,935,566,"2 s",17,DIM)
        if i>=200:
            text(d,58,616,f"Across all {total} conditions, {tied} had the same peak time at all three onsets.",24,WHITE,True)
            text(d,58,665,f"{passed} of {total} showed a consistently later peak. This test measured input to one simulated neuron.",20,DIM)
        yield im


def render(folder,dest):
    if dest.exists():
        raise FileExistsError(dest)
    writer=ff.write_frames(str(dest),(1280,720),fps=25,codec="libx264",quality=8,macro_block_size=1)
    writer.send(None)
    try:
        for im in frames(folder):
            writer.send(im.tobytes())
    finally:
        writer.close()
    reader=ff.read_frames(str(dest))
    info=next(reader)
    assert info["size"]==(1280,720) and info["fps"]==25 and sum(1 for _ in reader)==1000
    print("1000 frames decoded")


if __name__=="__main__":
    render(OUT,Path(sys.argv[1]))
