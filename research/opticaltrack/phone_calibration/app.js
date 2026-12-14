'use strict';
const $=id=>document.getElementById(id);
const TARGETS={sequence:{cols:5,rows:3,name:'Automatic sequence',file:'/target/sequence-0.png'},phone:{cols:5,rows:3,name:'Phone ChArUco',file:'/target/phone.png'},standard:{cols:7,rows:5,name:'Standard ChArUco',file:'/target/standard.png'},checker:{cols:10,rows:7,name:'Checkerboard',file:'/target/checker.png'},marker:{cols:1,rows:1,name:'ArUco 10',file:'/target/marker.png'}};
const sig=()=>[Math.min(screen.width,screen.height),Math.max(screen.width,screen.height),devicePixelRatio].join(':');
let scale=null,source=null,scaleSignature=null,locked=null,stageOn=false,restored=false,sessionId=null,variant=0,poseCount=0,polling=false;
function unzoomed(){return Math.abs((window.visualViewport?.scale??1)-1)<.01}
function load(){try{const s=JSON.parse(localStorage.getItem('opticaltrack.screen-scale.v1'));if(s&&s.signature===sig()&&Number.isFinite(s.mmPerPx)&&s.mmPerPx>=.05&&s.mmPerPx<=1.5){scale=s.mmPerPx;source=s.source;scaleSignature=s.signature;restored=true;$('width').value=85.6/scale}}catch(_){}}
function dimensions(){return {w:Math.floor(window.visualViewport?.width??innerWidth),h:Math.floor(window.visualViewport?.height??innerHeight)}}
function refresh(){
 if(scale&&scaleSignature!==sig()){scale=null;source=null;restored=false}
 const d=dimensions();$('display').textContent='Screen '+screen.width+' × '+screen.height+' CSS px · DPR '+devicePixelRatio+' · viewport '+d.w+' × '+d.h;
 $('width').max=Math.max(100,Math.min(900,d.w-56));let w=Number($('width').value);
 $('card').style.width=w+'px';$('card').style.height=w*53.98/85.60+'px';$('refPx').textContent=w.toFixed(1)+' CSS px';
 $('scaleStatus').textContent=scale?((restored?'Saved':'Measured')+' screen scale: '+scale.toFixed(5)+' mm/CSS px. Verify the reference if browser zoom changes.'):'Scale not measured. Target can still be displayed; measure its width manually.';
 $('show').disabled=!unzoomed();
}
function saveScale(mm,kind){
 if(!unzoomed()){alert('Reset browser zoom to 100% first.');return}
 const actual=$('card').getBoundingClientRect().width;const next=mm/actual;
 if(!Number.isFinite(next)||next<.05||next>1.5){alert('Check the measurement and units.');return}
 scale=next;source=kind;scaleSignature=sig();restored=false;try{localStorage.setItem('opticaltrack.screen-scale.v1',JSON.stringify({signature:sig(),mmPerPx:scale,source}));}catch(_){}refresh()
}
$('width').oninput=refresh;$('minus').onclick=()=>{$('width').value=Number($('width').value)-.5;refresh()};$('plus').onclick=()=>{$('width').value=Number($('width').value)+.5;refresh()};
$('cardSave').onclick=()=>saveScale(85.60,'card');$('rulerSave').onclick=()=>saveScale(Number($('measured').value)*Number($('unit').value),'ruler');
function notice(s){$('notice').textContent=s;$('notice').hidden=!s}
function valid(){if(!locked)return false;const d=dimensions();return unzoomed()&&sig()===locked.signature&&d.w>=locked.width+8&&d.h>=locked.height+8}
function check(){if(!stageOn){refresh();return}const ok=valid();$('pattern').style.visibility=ok?'visible':'hidden';$('send').disabled=!ok||!locked.mm||!['phone','standard','sequence'].includes(locked.target)||!!sessionId;notice(ok?'':'Screen size or zoom changed. Return to Setup and reopen target; do not use clipped or resized patterns.')}
$('show').onclick=async()=>{
 if(!unzoomed())return;const target=document.querySelector('input[name=target]:checked').value,t=TARGETS[target];
 $('setup').hidden=true;$('stage').hidden=false;stageOn=true;
 try{if(!document.fullscreenElement&&$('stage').requestFullscreen)await $('stage').requestFullscreen()}catch(_){}
 await new Promise(r=>setTimeout(r,180));const {w,h}=dimensions();
 // Integer CSS square size, preserve physical scale while target is visible.
 const square=Math.floor(Math.min((w-32)/t.cols,(h-32)/t.rows));
 if(square<8){$('back').click();return}
 sessionId=null;variant=0;poseCount=0;const width=square*t.cols,height=square*t.rows;locked={target,width,height,signature:sig(),mm:scale?width*scale:null,source};
 $('pattern').src=t.file;$('pattern').style.width=width+'px';$('pattern').style.height=height+'px';$('hud').hidden=false;
 $('metrics').textContent=t.name+' · '+(locked.mm?(locked.mm/25.4).toFixed(3)+' in wide · '+(locked.mm/t.cols).toFixed(2)+' mm/square':width+' CSS px · measure width');
 $('send').textContent='Send size to desktop';check();
};
$('back').onclick=async()=>{stageOn=false;sessionId=null;locked=null;$('stage').hidden=true;$('setup').hidden=false;if(document.fullscreenElement)try{await document.exitFullscreen()}catch(_){}refresh()};
$('hide').onclick=()=>$('hud').hidden=true;$('stage').onclick=e=>{if(e.target===$('pattern')||e.target===$('stage'))$('hud').hidden=!$('hud').hidden};
$('send').onclick=async()=>{
 if(!valid()||!locked.mm||sessionId)return;
 try{const r=await fetch('/api/target',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({target:locked.target,board_width_mm:locked.mm,css_width:locked.width,source:locked.source})});if(!r.ok)throw Error(await r.text());const ack=await r.json();sessionId=ack.session_id;$('send').textContent='Size sent ✓';$('hud').hidden=true;check();}catch(e){notice('Could not send: '+e.message)}
};
async function poll(){
 if(polling||!stageOn||!locked||locked.target!=='sequence'||!sessionId||!valid())return;
 polling=true;const id=sessionId;
 try{
  const r=await fetch('/api/progress?session='+encodeURIComponent(id));if(!r.ok)return;const d=await r.json();
  if(!stageOn||sessionId!==id||!locked||!valid()||d.status==='not-started')return;
  if(Number.isInteger(d.variant)&&d.variant>=0&&d.variant<3&&d.variant!==variant){
   variant=d.variant;$('pattern').src='/target/sequence-'+variant+'.png';
  }
  poseCount=d.poses;
  $('metrics').textContent='Pose '+poseCount+'/24 · pattern '+(variant+1)+' · '+(locked.mm/25.4).toFixed(3)+' in';
  if(d.status==='complete'){$('hud').hidden=false;$('metrics').textContent='Calibration complete · '+poseCount+' poses'}
 }catch(_){}finally{polling=false}
}
setInterval(poll,350);
window.addEventListener('resize',check);window.visualViewport?.addEventListener('resize',check);document.addEventListener('fullscreenchange',check);load();refresh();
