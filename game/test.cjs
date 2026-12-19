const test=require("node:test");
const assert=require("node:assert/strict");
const {Run,grade,parse,unpack,songTime}=require("./engine");
const note=(k,t,end=t)=>({k,t,end});

test("output timestamp aligns the note and press without double-counting latency",()=>{
  const ctx={currentTime:2.06,baseLatency:.01,outputLatency:.04,
    getOutputTimestamp:()=>({contextTime:2,performanceTime:1000})};
  assert.equal(songTime(ctx,1,0,1010),1010);
  assert.equal(songTime(ctx,1,0,1040,1000),1000);
  assert.equal(songTime(ctx,1,17,1040,1017),1000);
  assert.equal(songTime(ctx,1,-12,1040,988),1000);
});
test("missing, zero or stale output timestamps use estimated delay",()=>{
  const ctx={currentTime:2.05,baseLatency:.01,outputLatency:.04};
  for (const stamp of [undefined,{contextTime:0,performanceTime:0},
    {contextTime:1,performanceTime:200},{contextTime:1,performanceTime:980}]) {
    ctx.getOutputTimestamp=()=>stamp;
    assert.ok(Math.abs(songTime(ctx,1,0,1000,995,990)-995)<.001);
  }
  assert.equal(songTime({currentTime:2},1,0,1000),1000);
});

test("OD9 inclusive absolute limits for taps and releases",()=>{
  for(const scale of [1,1.5]) for(const sign of [-1,1]) {
    [15.5,37.5,70.5,100.5,124.5,161.5].forEach((ms,index)=>{
      const edge=ms*scale;
      assert.equal(grade(sign*(edge-.01),scale),index);
      assert.equal(grade(sign*edge,scale),index);
      assert.equal(grade(sign*(edge+.01),scale),index===5?-1:index+1);
    });
  }
});
test("early empty press, early miss, late expiry, ignored repeats",()=>{
  const r=new Run([note(0,1000),note(1,1000),note(2,1000),note(3,1000)]);
  r.input(0,true,838.49);
  r.input(1,true,838.5);
  r.input(0,true,1000);
  r.input(2,true,1124.5);
  assert.deepEqual(r.log.map(l=>l.grade),[5,4]);
  r.tick(1124.51);
  assert.deepEqual(r.counts,[0,0,0,0,1,3]);
});
test("dense jack, chord, simultaneous holds and release into tap",()=>{
  const r=new Run([note(0,0),note(1,0,500),note(2,0,500),note(3,0),note(0,70),note(2,500)]);
  for(let k=0;k<4;k++) r.input(k,true,0);
  r.input(0,false,40);
  r.input(0,true,70);
  r.input(1,false,500);
  r.input(2,false,500);
  r.input(2,true,500);
  assert.equal(r.best,8);
  assert.equal(r.score,1000000);
});
test("broken holds cap recovery, unpressed holds expire both ends",()=>{
  const r=new Run([note(0,0,800),note(1,0,800)]);
  r.input(0,true,0);
  r.input(0,false,100);
  assert.equal(r.combo,0);
  r.input(0,true,400);
  r.input(0,false,800);
  r.tick(986.75);
  assert.equal(r.log.length,3);
  r.tick(987);
  assert.deepEqual(r.counts,[1,0,0,0,1,2]);
});
const meta="[General]\nMode:3\nAudioFilename:a.ogg\n[Difficulty]\nCircleSize:4\n[HitObjects]\n";
test("flags, boundaries, timing order and invalid objects",()=>{
  const c=parse(meta+"512,192,600,5,0\n128,192,400,132,0,1000:0:0:0:0:\n");
  assert.deepEqual(c.notes,[note(1,400,1000),note(3,600)]);
  assert.equal(parse(meta.replace("Size:4","Size:7")),null);
  for(const bad of ["0,0,100,2,0","0,0,5.9,1,0","0,0,500,128,0,100:"]) assert.throws(()=>parse(meta+bad));
});
test("invalid archive rejected",async()=>{
  await assert.rejects(unpack(new Blob(["bad"])),/ZIP/);
});
test("local archive finds nested music and filters out other key counts",async()=>{
  // Minimal stored ZIP fixture. Audio decoding is checked separately in Chrome.
  const locals=[], directory=[];
  let offset=0;
  const entries={
    "set/a.osu":meta+"64,192,200,1,0",
    "set/b.osu":meta.replace("Size:4","Size:7")+"64,192,200,1,0",
    "set/A.OGG":"audio"
  };
  for (const [name,data] of Object.entries(entries)) {
    const h=Buffer.alloc(30),d=Buffer.alloc(46);
    h.writeUInt32LE(0x04034b50);
    h.writeUInt32LE(data.length,18);
    h.writeUInt32LE(data.length,22);
    h.writeUInt16LE(name.length,26);
    d.writeUInt32LE(0x02014b50);
    h.copy(d,6,4,30);
    d.writeUInt32LE(offset,42);
    locals.push(h,name,data);
    directory.push(d,name);
    offset+=h.length+name.length+data.length;
  }
  const end=Buffer.alloc(22);
  end.writeUInt32LE(0x06054b50);
  end.writeUInt16LE(3,8);
  end.writeUInt16LE(3,10);
  end.writeUInt32LE(new Blob(directory).size,12);
  end.writeUInt32LE(offset,16);
  const charts=await unpack(new Blob([...locals,...directory,end]));
  assert.equal(charts.length,1);
  assert.equal(new TextDecoder().decode(await charts[0].load()),"audio");
});
