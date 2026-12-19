"use strict";
const $=id=>document.getElementById(id);
const keys=["KeyD","KeyF","KeyJ","KeyK"];
const colors=["#82efd1","#ffaf84","#ffaf84","#82efd1"];
const feedback=["#82efd1","#9ee2ff","#b7baff","#ffce87","#fd9c78","#ff6983"];
const field=$("field"), pen=field.getContext("2d");
let charts,chart,run,ctx,gain,music,buffer,origin,finish;
let mode="ready",shown=0,lastFlash=-Infinity,clock=0,resumedAt=0;
const pointers=new Map();

function state(next) {
  mode=next;
  $("status").textContent=({ready:"Ready",loading:"Loading",playing:"On air",paused:"Paused",results:"Results"})[mode].toUpperCase();
  $("play").textContent=({ready:"▶  Play track",loading:"Loading…",playing:"Ⅱ  Pause",paused:"▶  Resume",results:"↻  Play again"})[mode];
  $("play").disabled=mode==="loading";
  $("retry").hidden=!["paused","playing"].includes(mode);
  for(const id of ["chart","reset","importer","offset"]) $(id).disabled=["loading","playing"].includes(mode);
  $("comboLabel").textContent=mode==="results"?"BEST COMBO":"COMBO";
  $("tip").textContent=mode==="results" ? "Track complete • "+run.best+" best combo. Try again or choose another chart." :
    "Tap on the line. Hold long bars until the tail reaches it, then release.";
}
function select() {
  if(music) music.stop();
  music=buffer=null;
  chart=charts[+$("chart").value];
  $("title").textContent=chart.title;
  $("artist").textContent=chart.artist||"Unknown artist";
  $("source").textContent=chart.load?"LOCAL BEATMAP":"STUDIO TRACK";
  $("error").textContent="";
  run=new Four.Run(chart.notes);
  clock=chart.notes[0].t-200;
  finish=Math.max(1,chart.notes.reduce((max,n)=>Math.max(max,n.end),0)+1200);
  shown=0;
  lastFlash=-Infinity;
  state("ready");
  stats();
}
function library(set) {
  charts=set;
  $("chart").replaceChildren(...charts.map((c,i)=>new Option(c.version+" · "+c.notes.length+" notes",i)));
  select();
}
async function openFile(file) {
  if (!file || ["playing","loading"].includes(mode)) return;
  const prev=mode;
  state("loading");
  try { library(await Four.unpack(file)) }
  catch(e){ state(prev); $("error").textContent=e.message }
}
$("chart").onchange=select;
$("importer").onclick=()=>$("file").click();
$("file").onchange=e=>{ openFile(e.target.files[0]); e.target.value="" };
$("reset").onclick=()=>library([studio(false),studio(true)]);
window.ondragover=e=>e.preventDefault();
window.ondrop=e=>{e.preventDefault();openFile(e.dataTransfer.files[0])};
const offsetKey="undertow.manualOffsetMs";
try { $("offset").value=localStorage.getItem(offsetKey) || "0" } catch {}
for (const id of ["speed","offset","volume"]) {
  const slider=$(id);
  slider.oninput=()=>{
    $(id+"Out").textContent=slider.value+({speed:"×",offset:" ms",volume:"%"})[id];
    if (gain) gain.gain.value=+$("volume").value/100;
    if (id==="offset") {
      try { localStorage.setItem(offsetKey,slider.value) } catch {}
    }
  };
  slider.oninput();
}
function time(eventTime) {
  return Four.songTime(ctx,origin,Number($("offset").value),performance.now(),eventTime,resumedAt);
}
async function start() {
  if(mode==="loading") return;
  state("loading");
  $("error").textContent="";
  try {
    if (!ctx) {
      ctx=new AudioContext({latencyHint:"interactive"});
      gain=ctx.createGain();
      gain.connect(ctx.destination);
      $("volume").oninput();
    }
    if (music) music.stop();
    resumedAt=performance.now();
    await ctx.resume();
    if (!buffer) buffer=chart.load ? await ctx.decodeAudioData((await chart.load()).buffer) : soundtrack(ctx,chart.roots);
    finish=Math.max(finish,buffer.duration*1000-Number($("offset").value));
    music=ctx.createBufferSource();
    music.buffer=buffer;
    music.connect(gain);
    run=new Four.Run(chart.notes);
    shown=0;
    lastFlash=-Infinity;
    origin=ctx.currentTime+Math.max(.2,1.8-chart.notes[0].t/1000);
    music.start(origin);
    clock=time();
    state("playing");
    stats();
    document.activeElement.blur();
    if(document.hidden) pause();
  } catch (e) {
    state("ready");
    $("error").textContent="Cannot play this audio. "+e.message;
  }
}
function pause() {
  if(mode!=="playing") return;
  clock=time();
  state("paused");
  ctx.suspend();
}
function toggle() {
  if(mode==="playing") pause();
  else if(mode==="paused") {
    resumedAt=performance.now();
    ctx.resume();
    state("playing");
    document.activeElement.blur();
  } else start();
}
$("play").onclick=toggle;
$("retry").onclick=start;
window.onblur=pause;
document.onvisibilitychange=()=>{ if(document.hidden) pause() };

function press(k,down,eventTime) {
  if (mode==="paused" && !down && run.keys.has(k)) {
    run.input(k,false,clock);
    return;
  }
  if(mode!=="playing") return;
  run.input(k,down,time(eventTime));
  stats();
}
window.onkeydown=e=>{
  if (e.ctrlKey||e.altKey||e.metaKey || e.repeat) return;
  const k=keys.indexOf(e.code);
  if(k>=0) press(k,true,e.timeStamp);
  if(e.code==="Escape") pause();
  if(e.code==="KeyR" && mode!=="loading") start();
  if(e.code==="Space" && !["SELECT","BUTTON"].includes(e.target.tagName)) {
    e.preventDefault();
    toggle();
  }
};
window.onkeyup=e=>{const k=keys.indexOf(e.code);if(k>=0)press(k,false,e.timeStamp)};
keys.forEach((key,k)=>{
  const pad=document.createElement("button");
  pad.style.setProperty("--color",colors[k]);
  pad.textContent=key.slice(-1);
  pad.onpointerdown=e=>{
    e.preventDefault();
    pad.setPointerCapture(e.pointerId);
    pointers.set(e.pointerId,k);
    press(k,true,e.timeStamp);
  };
  pad.onpointerup=pad.onpointercancel=pad.onlostpointercapture=e=>{
    if(pointers.delete(e.pointerId)) press(k,false,e.timeStamp);
  };
  $("pads").append(pad);
});
Four.names.forEach((name,i)=>{
  const row=document.createElement("div");
  row.textContent=name;
  row.style.color=feedback[i];
  row.append(document.createElement("b"));
  $("grades").append(row);
});
function stats() {
  $("score").textContent=String(run.score).padStart(7,"0");
  $("accuracy").textContent=(run.accuracy*100).toFixed(2)+"%";
  $("combo").textContent=(mode==="results"?run.best:run.combo)+"×";
  run.counts.forEach((n,i)=>$("grades").children[i].lastChild.textContent=n);
  if (shown<run.log.length) {
    shown=run.log.length;
    lastFlash=performance.now();
  }
}
function draw(now) {
  if(mode==="playing") {
    clock=time();
    run.tick(clock);
    if (shown!==run.log.length) stats();
    if (clock>=finish) {
      music.stop();
      run.keys.clear();
      state("results");
      stats();
    }
  }
  const w=field.clientWidth,h=field.clientHeight,dpr=devicePixelRatio;
  if(field.width!==Math.round(w*dpr)||field.height!==Math.round(h*dpr)) {
    field.width=Math.round(w*dpr);
    field.height=Math.round(h*dpr);
    pen.setTransform(dpr,0,0,dpr,0,0);
  }
  const line=h*.87,col=w/4,travel=mode==="ready"?2450:1150/Number($("speed").value);
  const y=t=>line*(1-(t-clock)/travel);
  pen.clearRect(0,0,w,h);
  for(let k=0;k<4;k++){
    const x=k*col, color=colors[k], active=run.keys.has(k);
    $("pads").children[k].classList.toggle("active",active);
    pen.fillStyle=active?color+"26":color+"09";
    pen.fillRect(x+1,0,col-2,line);
    pen.fillStyle=color+"30";
    pen.fillRect(x+3,line-10,col-6,10);
    for(let j=run.index[k];j<run.lanes[k].length;j++){
      const n=run.lanes[k][j];
      if(n.t>clock+travel+50) break;
      const bottom=n.state==="waiting"?y(n.t):line,top=y(n.end);
      if(n.end>n.t) {
        pen.fillStyle=n.state==="broken"?"#80354f":color+(active?"aa":"55");
        pen.fillRect(x+9,top,col-18,bottom-top);
        pen.fillStyle=color;
        pen.fillRect(x+9,top-3,col-18,6);
      }
      pen.fillStyle=color;
      pen.beginPath();
      pen.roundRect(x+5,bottom-7,col-10,14,4);
      pen.fill();
    }
  }
  pen.fillStyle="#fff";
  pen.fillRect(0,line-2,w,2);
  const last=run.log.at(-1);
  let cue="",hint="",tint="#fff";
  if(mode==="paused") cue="Paused";
  else if(mode==="results") {cue="Complete";hint=$("accuracy").textContent+" ACCURACY"}
  else if(mode==="playing" && now-lastFlash<390 && last) {
    cue=Four.names[last.grade];
    tint=feedback[last.grade];
    if(last.grade<5) {
      const ms=Math.round(Math.abs(last.error));
      hint=ms===0 ? "0 ms" : (last.error<0?"-":"+")+ms+" ms";
    }
  } else if(mode==="playing" && chart.notes[0].t-clock>450) cue="Ready";
  if ($("cue").textContent!==cue) $("cue").textContent=cue;
  $("cue").style.color=tint;
  if ($("hint").textContent!==hint) $("hint").textContent=hint;
  $("progress").value=mode==="ready"?0:Math.max(0,clock/finish);
  requestAnimationFrame(draw);
}
$("reset").click();
requestAnimationFrame(draw);
