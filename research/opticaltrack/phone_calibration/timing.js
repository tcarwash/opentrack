'use strict';
const $=id=>document.getElementById(id);
let patterns=null,active=false,seq=0,next=0,ready=false,run=0;
const c=$('timingCanvas'),ctx=c.getContext('2d',{alpha:false});
function size(){
 const w=Math.floor(Math.min(innerWidth,innerHeight-48)*.91);
 c.style.width=c.style.height=Math.max(60,w)+'px';
}
function draw(i){
 const cells=patterns[i];ctx.fillStyle='white';ctx.fillRect(0,0,800,800);
 ctx.fillStyle='black';
 for(let y=0;y<6;y++)for(let x=0;x<6;x++)if(!cells[y][x])ctx.fillRect(100+x*100,100+y*100,100,100);
 $('timingStatus').textContent='Marker '+i+' / '+(patterns.length-1);
}
$('prepare').onclick=async()=>{
 try{
  const r=await fetch('/timing-markers.json');if(!r.ok)throw Error('Cannot load markers');
  patterns=await r.json();if(!Array.isArray(patterns)||patterns.length!==72)throw Error('Invalid marker sequence');
  $('timingSetup').hidden=true;$('stage').hidden=false;
  try{if($('stage').requestFullscreen)await $('stage').requestFullscreen()}catch(_){}
  size();seq=0;draw(0);ready=true;$('begin').disabled=false;$('timingStatus').textContent='Marker 0 • ready';
 }catch(e){alert(e.message)}
};
function step(now,token){
 if(!active||token!==run)return;
 if(now>=next){
  if(seq===patterns.length-1){active=false;$('timingStatus').textContent='Complete • finish desktop test';return}
  seq++;draw(seq);
  // Dwell is deliberately irregular; no dependence on phone/host clocks.
  next=now+440+((seq*137)%240);
 }
 requestAnimationFrame(t=>step(t,token));
}
$('begin').onclick=()=>{if(!ready||active)return;active=true;seq=0;draw(0);$('begin').disabled=true;next=performance.now()+600;const token=++run;requestAnimationFrame(t=>step(t,token))};
$('stop').onclick=async()=>{active=false;ready=false;run++;$('stage').hidden=true;$('timingSetup').hidden=false;if(document.fullscreenElement)try{await document.exitFullscreen()}catch(_){}};
window.addEventListener('resize',size);
document.addEventListener('visibilitychange',()=>{if(document.hidden&&active){active=false;run++;$('timingStatus').textContent='Interrupted — restart both tests'}});
