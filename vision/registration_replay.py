"""Replay held-out visual tests using only the recipe and published response arrays."""
import json
from pathlib import Path
import sys
import numpy as np
import imageio_ffmpeg as video
from PIL import Image, ImageDraw
from .followup_replay import text, MINT, CORAL, BLUE, WHITE, DIM, EMPTY
from .probes import cases, square, predict, TASKS


def render(folder):
    dest = folder/"fields.mp4"
    if dest.exists():
        raise FileExistsError(dest)
    rows = [c for c in cases() if c["task"]!="grid"]
    scores = json.loads((folder/"scores.json").read_text())
    loc = json.loads((folder/"localization.json").read_text())
    preds = {}
    with np.load(folder/"responses.npz") as data:
        for arm in ("native","disk"):
            for mix,stats in scores[arm].items():
                for task,x in zip(TASKS,np.split(data[arm+"_"+mix],3),strict=True):
                    pred = predict(x[:200],x[200:],"ridge")
                    np.testing.assert_allclose(stats[task],np.mean(pred==np.tile([0,1],100)))
                    preds[arm,mix,task] = pred
    frames = video.write_frames(str(dest),(1280,720),fps=25,codec="libx264",
                                quality=8,macro_block_size=1)
    frames.send(None)
    def base(title):
        im = Image.new("RGB",(1280,720),"#0b1420")
        d = ImageDraw.Draw(im)
        text(d,58,42,"RHYTHM SWARM     /     07   LEFT EYE",20,MINT,True)
        text(d,58,88,title,38,WHITE,True)
        return im,d
    try:
        for i,task in enumerate(TASKS):
            labels = (("Above","Below"),("Up","Down"),("Slower","Faster"))[i]
            for j in range(4):
                row = rows[400*i+200+j]
                im,d = base("What survives a change of visual fields?")
                text(d,58,162,f"Test {j+1}    /    {task.capitalize()}",24,DIM)
                text(d,560,162,"Readout at the end of the sweep",24,DIM)
                text(d,58,656,"Screen at ⅛ speed     /     FlyVis 000     /     mixture 818     /     pretraining",19,DIM)
                for k,arr in enumerate(square(**row["args"])):
                    im.paste(Image.fromarray(np.rint(arr*255).astype("uint8")),(58,208))
                    frames.send(im.tobytes())
                for n,(key,name) in enumerate((("disk","Disk"),("native","Native field"),("truth","Actual"))):
                    a = row["label"] if key=="truth" else preds[key,"818",task][j]
                    text(d,560,242+n*90,name,29,WHITE)
                    text(d,865,242+n*90,labels[a],29,MINT if a==row["label"] else CORAL,True)
                text(d,560,558,"Native field accuracy    ·    200 test sweeps",21,DIM)
                text(d,560,600,f"{scores['native']['818'][task]:.1%}",28,BLUE,True)
                for _ in range(34):
                    frames.send(im.tobytes())
        im,d = base("Where are the fields in the left eye?")
        rows = list(loc["anchors"].values())
        pts = np.array([[r["native"],r["prediction"]] for r in rows])
        pts[:,:,1] *= -1
        pts -= pts.min(axis=(0,1))
        pts = pts*(440/pts.max())+[85,170]
        for a,b in pts:
            d.line([tuple(a),tuple(b)],DIM,2)
            for (x,y),color in zip([a,b],[MINT,CORAL]):
                d.ellipse((x-5,y-5,x+5,y+5),color)
        text(d,600,180,"Measured field center",26,MINT,True)
        text(d,600,232,"Predicted from other neurons",26,CORAL,True)
        text(d,600,330,f"{len(rows)} held-out neurons",24,WHITE)
        text(d,600,400,f"Median error    {loc['median_error']:.2f} spacings",30,WHITE,True)
        text(d,600,460,"Target    1 spacing or less",24,DIM)
        text(d,58,656,"One animal     /     five folds     /     no timing or game feedback",19,DIM)
        for _ in range(150):
            frames.send(im.tobytes())
    finally:
        frames.close()
    reader = video.read_frames(str(dest))
    info = next(reader)
    assert info["fps"]==25 and info["size"]==(1280,720)
    assert sum(1 for _ in reader)==1050
    print("All probe scores matched and 1050 frames decoded")


if __name__=="__main__":
    render(Path(sys.argv[1]))
