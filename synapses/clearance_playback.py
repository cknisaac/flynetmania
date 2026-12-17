"""View a prehistory control and its matched continuous replay."""
import sys
import json
from pathlib import Path
import imageio_ffmpeg as ff
import numpy as np
from .clearance_study import OUT, sources, CLOCKS
from .visual_playback import screen, movie
from .playback import panel,line,text,MINT,BLUE,WHITE,DIM,CORAL


def frames(folder):
    g,_,_=sources()
    spikes=g["PPL103","shock",1][1]
    cfg=json.loads((folder/"study.json").read_text())
    summary=json.loads((folder/"summary.json").read_text())
    key="shock4_record_end_800_818_0"
    row=summary[key]
    rates=cfg["rate_hz"]
    with np.load(folder/"800_818_shock4.npz") as f:
        release=np.array([f[f"release_{i}"][:,0] for i in (1,2)])
        weights=np.array([f[f"path_{i}"][:,1] for i in (1,2)])
    bank,ids=movie(800)
    start=CLOCKS["shock4"][1]-1000
    for i in range(250):
        t=(i+1)*40
        im,d=panel("The same spikes, two starting states",
                   "Fly 01    /    recorded PPL103 spikes    /    modeled dopamine clearance in the mushroom body")
        text(d,58,202,"Each mark is a recorded spike",20,DIM)
        for s in spikes[spikes<t]:
            x=60+.115*s
            d.line((x,250,x,290),WHITE,1)
        for j,color in enumerate([MINT,BLUE]):
            text(d,58+j*520,331,f"Prior firing at {rates[j+1]:.3f} spikes/s",22,color,True)
            line(d,(60,392,1150,158),release[j,:t+1:10],release.max()*1.05,color,1000)
        d.line((60+t*.115,244,60+t*.115,554),DIM,2)
        text(d,58,572,"0 s",19,DIM)
        text(d,1165,572,"10 s",19,DIM)
        text(d,58,625,"The lines show modeled release per unit dose. The dose per spike is unknown.",21,WHITE)
        text(d,58,668,"Huang, Luo et al. 2024    /    Zenodo 10998457    /    CC BY 4.0    /    spike times and simulated responses",17,DIM)
        yield im
    limit=np.abs(weights[:,start:start+2001]).max()
    for i in range(250):
        t=min(2000,10*(i+1))
        im,d=panel("One note reaches 47 visual inputs",
                   "First two seconds of the screen at quarter speed    /    same fly    /    800 px per second")
        screen(im,bank,ids,t//5-1)
        text(d,530,211,"Predicted change per unit coupling",25,WHITE,True)
        for j,color in enumerate((MINT,BLUE)):
            y=380+j*176
            text(d,530,y-106,f"{rates[j+1]:.3f} spikes/s before recording",20,color)
            for k,v in enumerate(weights[j,start+t]):
                x=530+14*k
                v=y-round(v*66/limit)
                d.rectangle((x,min(v,y),x+10,max(v,y)),color)
            d.line((530,y,1190,y),DIM,1)
        text(d,58,650,"Bars above zero indicate strengthening. Both models start with the same weights.",21,DIM)
        yield im
    sample=[row["empty_times_ms"],*row["times_ms"]]
    attempted=len(summary)
    passed=sum(r["robust"] for r in summary.values())
    for i in range(300):
        im,d=panel("A timing shift disappeared with prior activity",
                   "Illustrative empty-history pass    /    mean of 12 recordings    /    punishment aligned to 4 s")
        text(d,60,222,"Prior firing",22,DIM)
        for k,t in enumerate(cfg["delays"]):
            text(d,470+244*k,222,f"{t} ms onset",21,DIM)
        for j,color in enumerate((CORAL,MINT,BLUE)):
            y=300+j*82
            text(d,60,y,"Empty history" if j==0 else f"{rates[j]:.3f} spikes/s",25,color,True)
            if i>=10+j*36:
                for k,t in enumerate(sample[j]):
                    text(d,470+244*k,y,f"{t} ms",26,WHITE,True)
        text(d,60,540,"Values show the timing of the largest reduction in input to MBON12 after the full recording.",20,DIM)
        if i>=115:
            text(d,60,610,f"{passed} of {attempted} comparisons passed both checks across the resting range.",26,WHITE,True)
            text(d,60,662,"The two checkpoints use the same recordings. No key press or game score was simulated.",19,DIM)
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
    meta=next(reader)
    assert meta["size"]==(1280,720) and meta["fps"]==25 and sum(1 for _ in reader)==800
    print("800 frames decoded")


if __name__=="__main__":
    render(Path(sys.argv[1]))
