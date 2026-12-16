"""Play any recorded episode as a faithful slow-motion MP4, without CUDA."""
from pathlib import Path
import sys

from PIL import Image, ImageDraw
import imageio_ffmpeg as video
import numpy as np

from .core import NAMES
from .records import load_movie
from vision.followup_replay import text, WHITE, DIM, MINT, CORAL, BLUE, EMPTY


def render(dest, clips, fps=25):
    """Clips are (event file, first display frame, exclusive end, title)."""
    writer = video.write_frames(str(dest), (1280,720), fps=fps, codec="libx264",
                                quality=8, macro_block_size=1)
    writer.send(None)
    total = 0
    try:
        for path, start, stop, title in clips:
            cfg, bank, ids, log = load_movie(path)
            stop = min(stop or len(ids), len(ids))
            if not 0 <= start < stop:
                raise ValueError((start,stop,len(ids)))
            task = cfg["task"]
            down, up, commands = (log[k] for k in ("down","up","commands"))
            judgments = log["judgments"]
            base = Image.new("RGB",(1280,720),"#0b1420")
            d = ImageDraw.Draw(base)
            stage = ("02   MOTOR CONTROL","03   REVERSAL","04–05   TIMING")[task]
            if "attenuate" in cfg:
                stage = "06   REPEATED PRESSES"
            if "ordered" in cfg:
                stage = "08   ORDER OF REINFORCEMENT"
            text(d,58,42,"RHYTHM SWARM     /     "+stage,20,MINT,True)
            text(d,58,84,title,38,WHITE,True)
            text(d,58,166,"Seen by the fly",22,DIM)
            text(d,560,166,"Virtual key",22,DIM)
            text(d,869,166,"Latest outcome",22,DIM)
            text(d,560,365,"Recent presses    /    2 seconds",21,DIM)
            text(d,58,658,f"200 Hz display    /    {200/fps:g}× slow motion    /    projection {cfg['sensor']['mix']}",19,DIM)
            pixels = {}
            for f in range(start,stop):
                key = ids[f]
                if key not in pixels:
                    pixels[key] = Image.fromarray(np.rint(bank[key]*255).astype('uint8'))
                im = base.copy()
                im.paste(pixels[key],(58,208))
                d = ImageDraw.Draw(im)
                t = (f+1)*5
                count = down.searchsorted(t,side="right")
                pressed = count>0 and t<up[count-1]
                queued = commands.searchsorted(t,side="right")>count
                status = "DOWN" if pressed else ("Pending" if queued else "UP")
                d.rounded_rectangle((560,210,813,316),14, MINT if pressed else EMPTY)
                text(d,592,243,status,33,"#0b1420" if pressed else WHITE,True)
                j = judgments[:,0].searchsorted(t,side="right")
                label, sub, color = "—","",DIM
                if j:
                    when, result, hit = judgments[j-1]
                    label = NAMES[result] if task==2 else ("Correct" if result==0 else "Incorrect")
                    color = CORAL if result==5 else MINT
                    if task==2:
                        sub = f"{hit-log['presentation'][j-1]:+d} ms" if hit>=0 else "Timed out"
                    else:
                        sub = "Pressed" if hit>=0 else "Waited"
                text(d,869,219,label,34,color,True)
                text(d,869,274,sub,21,DIM)
                d.line((560,446,1200,446),EMPTY,4)
                for moment in down[down.searchsorted(t-2000):count]:
                    pos = 1200-round((t-moment)*.32)
                    d.rounded_rectangle((pos-2,422,pos+2,467),2,MINT)
                text(d,560,510,f"{count} presses",25,WHITE,True)
                if task:
                    text(d,870,510,f"{j} outcomes",25,WHITE,True)
                    if j:
                        success = np.mean(judgments[max(0,j-50):j,1] <= (1 if task==2 else 0))
                        name = "Great or better" if task==2 else "Correct choices"
                        text(d,560,572,f"{name}   ·   last {min(j,50)}     {success:.0%}",22,BLUE)
                text(d,1000,658,f"Time   {t/1000:8.3f} s",19,DIM)
                writer.send(im.tobytes())
                total += 1
    finally:
        writer.close()
    reader = video.read_frames(str(dest))
    info = next(reader)
    n = sum(1 for _ in reader)
    assert n==total and info["size"]==(1280,720) and info["fps"]==fps
    print(dest, total, "verified frames")


if __name__=="__main__":
    path = Path(sys.argv[1])
    dest = Path(sys.argv[2])
    if dest.exists():
        raise FileExistsError(dest)
    render(dest,[(path,0,None,path.stem.replace("_","   "))])
