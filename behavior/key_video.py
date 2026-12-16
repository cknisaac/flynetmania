"""Documentary playback after capture. All overlays and music stay outside the policy."""
import subprocess
import tempfile
import wave
from pathlib import Path
import sys
import numpy as np
import imageio_ffmpeg as ff
from PIL import Image,ImageDraw

from vision.followup_replay import text,WHITE,MINT,BLUE,CORAL,DIM,EMPTY
from .keys import open_episode
from .lanes import events, KEYS
from .core import NAMES
from .screens import ROOT

RATE = 44100
BG = "#0b1420"
LABELS = "DFJK"


def score_music(dest,seed,phase,seconds):
    """Original pulse and arpeggio synchronized to the display for the viewer."""
    timeline,n = events(seed,phase)
    audio = np.zeros(round(RATE*seconds))
    def tone(start,freq,duration,amp,bend=0.):
        j = round(start*RATE)
        part = audio[j:j+round(duration*RATE)]
        t = np.arange(len(part))/RATE
        phase = 2*np.pi*(freq*t+bend*.018*(1-np.exp(-t/.018)))
        part += amp*np.sin(phase)*np.minimum(1,t*250)*np.exp(-4*t/duration)
    scale = [0,3,7,10]
    roots = [0,-5,-2,3,-5,0,3,-2]
    for frame,lanes in timeline:
        t = (frame+1)/200
        root = roots[((frame-160)//400)%8]
        for lane in lanes:
            hz = 329.63*2**((root+scale[lane])/12)
            tone(t,hz,.38,.17)
            tone(t,hz*2,.16,.035)
    for i,frame in enumerate(range(160,n-160,100)):
        t = (frame+1)/200
        tone(t,54,.27,.32,110)
        tone(t,82.41*2**(roots[(i//4)%8]/12),.49,.19)
        tone(t+.25,3000,.05,.035)
        if i%2:
            tone(t,190,.13,.10,60)
    with wave.open(str(dest),"wb") as f:
        f.setparams((1,2,RATE,len(audio),"NONE",""))
        f.writeframes((np.clip(audio,-1,1)*30000).astype("<i2").tobytes())


def pictures(out,seed,phase,arm,title,start=0,length=None,stride=4):
    bank,ids,logs = open_episode(out,seed,phase,arm)
    stop = min(start+length,len(ids)) if length else len(ids)
    base = Image.new("RGB",(1280,720),BG)
    d = ImageDraw.Draw(base)
    stage = "10   CONTINUOUS PLAY" if phase in ("practice","song") else "09   FOUR KEYS"
    text(d,54,40,"RHYTHM SWARM     /     "+stage,20,MINT,True)
    text(d,54,82,title,37,WHITE,True)
    text(d,54,157,"Shared screen",22,DIM)
    text(d,535,157,"Key",22,DIM)
    text(d,683,157,"Latest judgment",22,DIM)
    text(d,965,157,"Last two seconds",22,DIM)
    for lane,k in enumerate(KEYS):
        text(d,104+104*lane,615,LABELS[k],22,BLUE,True)
        y = 214+93*lane
        d.line((965,y+27,1215,y+27),EMPTY,4)
    mode = "Real time" if stride==4 else "4× slow motion"
    text(d,54,664,f"{mode}    /    200 Hz source    /    seed {seed}    /    switch labels outside view",19,DIM)
    cache = {}
    for f in range(start,stop,stride):
        im = base.copy()
        if ids[f] not in cache:
            if len(cache)>180:
                cache.clear()
            cache[ids[f]] = Image.fromarray(np.rint(255*bank[ids[f]]).astype("uint8"))
        im.paste(cache[ids[f]],(54,195))
        d = ImageDraw.Draw(im)
        t = (f+1)*5
        counts = np.zeros(3,int)
        for lane,k in enumerate(KEYS):
            y = 214+93*lane
            rec = logs[k]
            down = rec["down"]
            count = down.searchsorted(t,"right")
            counts[2] += count
            recent = count>0 and t-down[count-1]<80
            d.rounded_rectangle((536,y,638,y+57),10,MINT if recent else EMPTY)
            text(d,575,y+15,LABELS[k],27,BG if recent else WHITE,True)
            j = rec["judgments"][:,0].searchsorted(t,"right")
            if j:
                _,kind,hit = rec["judgments"][j-1]
                counts[0] += j
                counts[1] += np.count_nonzero(rec["judgments"][:j,1]<=1)
                text(d,683,y+5,NAMES[kind],23,CORAL if kind==5 else MINT,True)
                error = "Timed out" if hit<0 else f"{hit-rec['presentation'][j-1]:+d} ms"
                text(d,684,y+36,error,18,DIM)
            for moment in down[down.searchsorted(t-2000):count]:
                x = 1214-round((t-moment)*.125)
                d.line((x,y+12,x,y+42),MINT,4)
        text(d,536,590,f"{counts[1]} / {counts[0]} Great+     ·     {counts[2]} presses",23,WHITE,True)
        text(d,536,628,"Keys flash for 80 ms after each DOWN",17,DIM)
        text(d,1060,664,f"{t/1000:8.3f} s",19,DIM)
        yield im.tobytes()


def render(out,seed,mode,dest):
    if dest.exists():
        raise FileExistsError(dest)
    if mode=="keys":
        clips = [("singles_train","plastic","Starting with zero weights",0,800),
                 ("singles_train","plastic","Halfway through practice",320000,800),
                 ("singles","trained","New single notes",0,800),
                 ("chords","trained","First encounter with pairs",0,1200)]
    elif mode=="sequence":
        clips = [("practice","plastic","Learning a continuous sequence",0,1600),
                 ("practice","plastic","Later in the same run",48000,1600),
                 ("song","trained","Unseen score    /    32 bars",0,None)]
    else:
        phase,arm = mode.split("/")
        clips = [(phase,arm,phase.replace("_"," ").capitalize()+"    /    "+arm,0,None)]
    stride = 1 if mode=="keys" else 4
    with tempfile.TemporaryDirectory(dir=ROOT if ROOT.exists() else None) as tmp:
        tmp = Path(tmp)
        silent = tmp/"play.mp4"
        frames = ff.write_frames(str(silent),(1280,720),fps=50,codec="libx264",quality=7,macro_block_size=1)
        frames.send(None)
        count = 0
        try:
            for clip in clips:
                for image in pictures(out,seed,*clip,stride=stride):
                    frames.send(image)
                    count += 1
        finally:
            frames.close()
        cmd = [ff.get_ffmpeg_exe(),"-v","error","-n","-i",str(silent)]
        if mode=="sequence":
            score_music(tmp/"score.wav",seed,"song",count/50-16)
            cmd += ["-itsoffset","16","-i",str(tmp/"score.wav"),"-c:a","aac"]
        subprocess.run(cmd+["-c:v","copy","-movflags","+faststart",str(dest)],check=True)
    reader = ff.read_frames(str(dest))
    info = next(reader)
    assert info["fps"]==50 and info["size"]==(1280,720) and sum(1 for _ in reader)==count
    if mode=="sequence":
        audio = subprocess.check_output([ff.get_ffmpeg_exe(),"-v","error","-i",str(dest),
                 "-map","0:a:0","-f","s16le","-"])
        assert len(audio)>60*RATE*2 and np.frombuffer(audio,"<i2").max()>1000
    print(dest,count,"verified frames",flush=True)


if __name__=="__main__":
    render(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3],Path(sys.argv[4]))
