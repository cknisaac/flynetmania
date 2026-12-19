"use strict";
const Four = (() => {
  // AudioContext.currentTime is the render cursor, ahead of the speakers.
  // DOM events and AudioTimestamp.performanceTime share a millisecond clock.
  function songTime(ctx, origin, offset, now, eventTime=now, resumedAt=0) {
    const stamp=ctx.getOutputTimestamp?.();
    const at=eventTime>0 && eventTime<=now ? Math.max(resumedAt,eventTime) : now;
    if (stamp?.contextTime>0 && stamp.performanceTime>resumedAt &&
        Math.abs(now-stamp.performanceTime)<250) {
      return (stamp.contextTime-origin)*1000 + (at-stamp.performanceTime) - offset;
    }
    const latency=(ctx.baseLatency||0)+(ctx.outputLatency||0);
    return (ctx.currentTime-origin-latency)*1000 + (at-now) - offset;
  }
  const names = ["Perfect","Great","Good","OK","Meh","Miss"];
  const limits = [15.5,37.5,70.5,100.5,124.5,161.5];
  const grade = (ms, scale=1) => limits.findIndex(w => Math.abs(ms) <= w*scale);
  class Run {
    constructor(notes) {
      this.rows = notes.map(n => ({...n, state:"waiting"}));
      this.lanes = Array.from({length:4}, (_,k)=>this.rows.filter(n=>n.k===k));
      this.index = [0,0,0,0];
      this.keys = new Set();
      this.log = [];
      this.counts = names.map(()=>0);
      this.total = notes.reduce((sum,n)=>sum+(n.end>n.t?2:1),0);
      this.combo = this.best = this.points = 0;
    }
    get accuracy() { return this.log.length ? this.points/(320*this.log.length) : 1 }
    get score() { return Math.round(1e6*this.points/(320*this.total)) }
    record(n,g,time,tail=false) {
      this.log.push({lane:n.k, grade:g, time, error:time-(tail?n.end:n.t), tail});
      this.counts[g]++;
      this.points += [320,300,200,100,50,0][g];
      this.combo = g===5 ? 0 : this.combo+1;
      this.best = Math.max(this.best,this.combo);
      if (!tail && n.end>n.t) n.state = g===5 ? "broken" : "held";
      else {
        n.state = "done";
        this.index[n.k]++;
      }
    }
    current(k) { return this.lanes[k][this.index[k]] }
    tick(time) {
      for (let k=0;k<4;k++) {
        let n;
        while ((n=this.current(k))) {
          const tail = n.state!=="waiting";
          const deadline = tail ? n.end+124.5*1.5 : n.t+124.5;
          if (time<=deadline) break;
          this.record(n,5,deadline,tail);
        }
      }
    }
    input(k,down,time) {
      this.tick(time);
      if (this.keys.has(k)===down) return;
      if (down) this.keys.add(k);
      else this.keys.delete(k);
      const n = this.current(k);
      if (!n) return;
      if (down && n.state==="waiting") {
        const g=grade(time-n.t);
        if (g>=0) this.record(n,g,time);
      } else if (down && n.state==="broken") {
        n.state="recovered";
      } else if (!down && (n.state==="held" || n.state==="recovered")) {
        const g=grade(time-n.end,1.5);
        if (g<0) {
          this.combo=0;
          n.state="broken";
        } else this.record(n,n.state==="recovered" ? Math.max(4,g) : g,time,true);
      }
    }
  }

  function parse(text) {
    const fields = new Map(), rows=[];
    let section;
    for (let line of text.split(/\r?\n/)) {
      line=line.trim();
      if (!line || line.startsWith("//")) continue;
      if (line.startsWith("[")) section=line;
      else if (section==="[HitObjects]") rows.push(line);
      else if (["[General]","[Metadata]","[Difficulty]"].includes(section)) {
        const i=line.indexOf(":");
        if (i>0) fields.set(line.slice(0,i).trim(),line.slice(i+1).trim());
      }
    }
    const get=k=>fields.get(k);
    if (+get("Mode")!==3 || +get("CircleSize")!==4) return null;
    if (!rows.length || rows.length>100000 || !get("AudioFilename")) throw Error("Missing music or invalid note count.");
    const notes=rows.map(line=>{
      const [x,,time,type,,extra]=line.split(",");
      const kind=Number(type)&139;
      const t=Number(time), end=kind===128 ? Number(extra?.split(":")[0]) : t;
      if (!x || !time || !Number.isFinite(+x) || ![1,128].includes(kind) ||
          !Number.isSafeInteger(t) || !Number.isSafeInteger(end) || t< -10000 || end>7200000 ||
          (kind===128 && end<=t)) throw Error("Invalid tap or hold in this chart.");
      return {k:Math.min(3,Math.max(0,Math.floor(+x/128))),t,end};
    }).sort((a,b)=>a.t-b.t);
    const last=Array(4).fill(-Infinity);
    for (const n of notes) {
      if (last[n.k]>n.t) throw Error("Overlapping notes in one lane.");
      last[n.k]=n.end;
    }
    return {title:get("TitleUnicode")||get("Title")||"Untitled",artist:get("ArtistUnicode")||get("Artist"),
      version:get("Version")||"4K",audio:get("AudioFilename").replace(/^"|"$/g,""),notes};
  }

  const normalize=s=>s.replaceAll("\\","/").replace(/^(\.\/)+/,"").normalize().toLowerCase();
  const decoder=new TextDecoder();
  // Resolve from the central directory so data descriptors work too. Never extract to disk.
  async function unpack(file) {
    if (file.size>256*1024*1024) throw Error("Archive exceeds 256 MiB.");
    const bytes=new Uint8Array(await file.arrayBuffer()), view=new DataView(bytes.buffer);
    const u16=i=>view.getUint16(i,true), u32=i=>view.getUint32(i,true);
    let e=bytes.length-22;
    while (e>=Math.max(0,bytes.length-65557) && !(u32(e)===0x06054b50 && e+22+u16(e+20)===bytes.length)) e--;
    if (e<Math.max(0,bytes.length-65557) || u16(e+10)>10000) throw Error("Invalid or oversized ZIP archive.");
    const entries=new Map();
    let pos=u32(e+16);
    for (let i=0;i<u16(e+10);i++) {
      if (u32(pos)!==0x02014b50) throw Error("Invalid ZIP directory.");
      const name=normalize(decoder.decode(bytes.subarray(pos+46,pos+46+u16(pos+28))));
      entries.set(name,{offset:u32(pos+42),method:u16(pos+10),packed:u32(pos+20),size:u32(pos+24),flags:u16(pos+8)});
      pos+=46+u16(pos+28)+u16(pos+30)+u16(pos+32);
    }
    async function read(entry,max) {
      const {offset:p,method,packed,size,flags}=entry;
      if (size>max || flags&1 || ![0,8].includes(method) || u32(p)!==0x04034b50)
        throw Error("Unsupported ZIP entry, compression or size.");
      const start=p+30+u16(p+26)+u16(p+28);
      if (start+packed>e) throw Error("Truncated ZIP entry.");
      const raw=bytes.subarray(start,start+packed);
      if (method===0 && packed===size) return raw.slice();
      if (method!==8) throw Error("Bad ZIP entry.");
      const reader=new Blob([raw]).stream().pipeThrough(new DecompressionStream("deflate-raw")).getReader();
      const out=new Uint8Array(size);
      let cursor=0;
      while (true) {
        const {value,done}=await reader.read();
        if (done) break;
        if (cursor+value.length>size) { await reader.cancel(); throw Error("Invalid compressed size."); }
        out.set(value,cursor);
        cursor+=value.length;
      }
      if (cursor!==size) throw Error("Incomplete archive.");
      return out;
    }
    const charts=[];
    let budget=24*1024*1024, failure="";
    for (const [name,entry] of entries) {
      if (!name.endsWith(".osu")) continue;
      budget-=entry.size;
      if (budget<0) throw Error("Chart set exceeds 24 MiB.");
      try {
        const chart=parse(decoder.decode(await read(entry,6*1024*1024)));
        if (!chart) continue;
        const path=normalize(chart.audio);
        const audio=entries.get(name.slice(0,name.lastIndexOf("/")+1)+path)||entries.get(path);
        if (!audio) throw Error("Missing audio file for "+chart.version);
        charts.push({...chart,load:()=>read(audio,96*1024*1024)});
      } catch (err) { failure=err.message }
    }
    if (!charts.length) throw Error(failure||"Choose a native 4K .osz with a song and at least one chart.");
    return charts;
  }
  return {names,grade,Run,parse,unpack,songTime};
})();
if (typeof module!=="undefined") module.exports=Four;
