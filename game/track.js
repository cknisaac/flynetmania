"use strict";
// Original 120 BPM loop. Schedule notes and render the soundtrack from the same grid.
function studio(hard) {
  const notes=[];
  const roots=[45,41,48,43];
  const route=[0,2,1,3,2,0,3,1];
  for (let bar=0;bar<12;bar++) {
    const start=1500+bar*2000;
    const add=(k,time,length=0)=>notes.push({k,t:start+time,end:start+time+length});
    const base=bar%4;
    if (bar%4===2) {
      add(base,0,1250);
      add((base+1)%4,500);
      add((base+3)%4,1000);
      add((base+2)%4,1500);
      if (hard) add((base+2)%4,0,750);
    } else {
      for(let i=0;i<8;i++){
        const k=(route[i]+bar)%4;
        if (hard || i%2===0) add((hard?k:(route[i/2]+bar)%4),i*250);
      }
      if (bar%4===3) add((base+2)%4,0,hard?0:375);
    }
  }
  return {title:"Low Tide",artist:"Undertow   /   120 BPM",version:hard?"Riptide":"Shallows",
    notes:notes.sort((a,b)=>a.t-b.t),roots};
}

function soundtrack(ctx,roots) {
  const rate=44100;
  const buffer=ctx.createBuffer(1,27*rate,rate);
  const out=buffer.getChannelData(0);
  let seed=1;
  function voice(start,duration,freq,volume,type) {
    const idx=Math.round(start*rate);
    for (let i=0;i<duration*rate;i++) {
      const t=i/rate, phase=2*Math.PI*freq*t;
      let wave=Math.sin(phase)+0.22*Math.sin(phase*2.005);
      if(type==="kick") wave=Math.sin(phase+18*(1-Math.exp(-40*t)));
      if(type==="noise") wave=(seed=seed*16807%2147483647)/1073741824-1;
      out[idx+i]+=volume*wave*Math.min(1,t*350)*Math.exp(-5*t/duration);
    }
  }
  const hz=m=>440*2**((m-69)/12);
  for(let b=0;b<13;b++){
    const root=roots[b%4], start=1.5+b*2;
    for(const n of [0,b%4===0?3:4,7,14]) voice(start,1.45,hz(root+n+12),.075);
    if (b===12) break;
    for(let i=0;i<8;i++) {
      const t=start+i*.25;
      if(i%2===0) {
        voice(t,.34,49,.39,"kick");
        voice(t+.035,.42,hz(root-12),.24);
      }
      if(i%4===2) voice(t,.17,0,.17,"noise");
      voice(t,.08,0,i%2?.075:.04,"noise");
      const pitch=hz(root+[12,19,24,26,31,24,19,26][i]);
      voice(t,.38,pitch,.108);
      voice(t+.375,.24,pitch,.035);
    }
  }
  return buffer;
}
