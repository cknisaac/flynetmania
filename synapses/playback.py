"""Render recorded pairing and the subsequent fixed-input comparison."""
from pathlib import Path
import sys
import numpy as np
from PIL import Image, ImageDraw
import imageio_ffmpeg as ff
from vision.followup_replay import text, WHITE, MINT, CORAL, BLUE, DIM, EMPTY
from .pairing import setup, OUT


def panel(title,sub):
    im = Image.new("RGB",(1280,720),"#0b1420")
    d=ImageDraw.Draw(im)
    text(d,58,36,"RHYTHM SWARM     /     MUSHROOM BODY     /     SYNAPSE TEST",19,MINT,True)
    text(d,58,80,title,36,WHITE,True)
    text(d,58,143,sub,22,DIM)
    return im,d


def line(d,box,data,limit,color,span):
    x,y,w,h = box
    pts=[(x+round(i*w/span),y+h-round(v*h/limit)) for i,v in enumerate(data)]
    if len(pts)>1:
        d.line(pts,color,4)
    if pts:
        a,b = pts[-1]
        d.ellipse((a-4,b-4,a+4,b+4),fill=color)


def sweep(folder):
    _,mask,types=setup()
    j, = np.flatnonzero(types=="MBON05")
    k=np.flatnonzero(mask[j])[0]
    with np.load(folder/"samples.npz") as archive:
        for order,title in (("forward","Visual cell first"),("backward","Dopamine first")):
            name = f"continuous_2_middle_{order}_out{j}"
            drive = archive[name+"_stimulus"]
            efficacy=archive[name+"_weights"][:,j]
            for i in range(250):
                t=8*i
                im,d = panel(title,"Single-cell stimulation in the model     /     same starting strength in each trial")
                for offset,label,values,color in ((227,"Kenyon cell",drive[:,0],MINT),
                                                   (302,"Dopamine",drive[:,j+1],BLUE)):
                    text(d,58,offset,label,23,WHITE)
                    d.rectangle((290,offset-7,1190,offset+28),EMPTY)
                    on=np.flatnonzero(values[:t+1])
                    if len(on):
                        d.rectangle((290+on[0]*.45,offset-7,290+on[-1]*.45,offset+28),color)
                text(d,58,396,"Synaptic",22,DIM)
                text(d,58,425,"efficacy",22,DIM)
                text(d,58,475,f"{efficacy[t]:.4f}",31,WHITE,True)
                d.rectangle((290,391,1190,597),outline=EMPTY,width=2)
                d.line((290,494,1190,494),DIM,1)
                line(d,(290,391,900,206),efficacy[:t+1],.05,MINT,2000)
                d.line((290+t*.45,211,290+t*.45,600),WHITE,2)
                text(d,58,654,f"KC slot {k} to MBON05    /    continuous equations    /    model units",20,DIM)
                text(d,1050,654,f"{t*.005:.2f} seconds",19,DIM)
                yield im
    from behavior.lanes import movie
    bank,ids,_=movie(5201,"song")
    with np.load(folder/"visual.npz") as f:
        a=f["before"][:,j]
        b=f[f"continuous_2_middle_forward_out{j}"][:,j]
    scale = max(a.max(),b.max())
    for t in range(0,3200,8):
        im,d=panel("Same pixels, different input to MBON05",
                   "Fixed sensory replay after one forward pairing    /    no key or game reward")
        im.paste(Image.fromarray(np.rint(255*bank[ids[t]]).astype("uint8")),(58,205))
        text(d,540,220,"Input from the selected visual cells",24,WHITE,True)
        text(d,540,279,"Before",21,BLUE,True)
        text(d,740,279,"After",21,CORAL,True)
        d.rectangle((540,330,1210,560),outline=EMPTY,width=2)
        for data,color in ((a,BLUE),(b,CORAL)):
            values=data[max(0,t-400):t+1]
            line(d,(540,330,670,230),np.pad(values,(401-len(values),0)),scale,color,400)
        text(d,540,585,"Last 2 seconds    /    common scale",20,DIM)
        text(d,58,654,"One synaptic weight changed    /    evoked input in model units",20,DIM)
        text(d,1060,654,f"{t*.005:.2f} seconds",19,DIM)
        yield im


def render(folder,dest):
    if dest.exists():
        raise FileExistsError(dest)
    frames=ff.write_frames(str(dest),(1280,720),fps=25,codec="libx264",quality=8,macro_block_size=1)
    frames.send(None)
    try:
        for im in sweep(folder):
            frames.send(im.tobytes())
    finally:
        frames.close()
    reader=ff.read_frames(str(dest))
    info=next(reader)
    assert info["size"]==(1280,720) and info["fps"]==25 and sum(1 for _ in reader)==900
    print("900 frames decoded")


if __name__=="__main__":
    render(OUT,Path(sys.argv[1]))
