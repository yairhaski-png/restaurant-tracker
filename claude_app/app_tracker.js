/*APP-BEGIN*/
/* Table tracker running inside the page: reads the simulator cameras (boxes only, like a YOLO model) and does what the Python server does:
   finds tables by itself, debounces states, counts people, raises needs-waiter alerts, suggests merges. Then a checker compares it to the simulator's truth. */
const TR={cfg:{confirm:6,waitOrder:180,dirtyWait:120,staleWall:10,camWall:6,growX:.1,growY:.2,iou:.4,promoteN:5,promoteSec:8,ttl:60,noisy:false},
 vp:{},sel:null,last:{},slots:[],tables:[],slotSeq:0,tableSeq:0,trans:[],sugg:[],cams:{},feed:[],prevTruth:{},prevAlert:{},pending:{},prevNeeds:{},offSince:{},offSet:'',camChange:0,hist:[],frames:0,editing:null,sig:'',t0:0};
const trOcc=['FREE','WAITING_ORDER','DINING','DIRTY'];
const TLABA={FREE:'פנוי',WAITING_ORDER:'מחכים להזמנה',DINING:'אוכלים',DIRTY:'מלוכלך'};
const EXPA={EMPTY:'FREE',SEATING:'FREE',WAITING_ORDER:'WAITING_ORDER',TAKING_ORDER:'WAITING_ORDER',WAITING_FOOD:'DINING',EATING:'DINING',WANT_BILL:'DINING',PAYING:'DINING',LEAVING:'DINING',DIRTY:'DIRTY',CLEANING:'DIRTY'};
const bIou=(a,b)=>{const ix=Math.max(0,Math.min(a[2],b[2])-Math.max(a[0],b[0])),iy=Math.max(0,Math.min(a[3],b[3])-Math.max(a[1],b[1])),i=ix*iy,u=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-i;return u>0?i/u:0};
function trLog(tag,text){const d=new Date();TR.feed.unshift({tag,text,at:d.toLocaleTimeString('he-IL',{hour12:false})});if(TR.feed.length>60)TR.feed.pop()}
function trReset(){TR.slots=[];TR.tables=[];TR.slotSeq=0;TR.tableSeq=0;TR.trans=[];TR.sugg=[];TR.cams={};TR.last={};TR.prevTruth={};TR.prevAlert={};TR.pending={};TR.prevNeeds={};TR.frames=0;TR.t0=performance.now();TR.hist=[];trLog('sys','המערכת התחילה מאפס: היא תגלה את השולחנות מהמצלמות')}
const gauss=()=>{let u=0,v=0;while(!u)u=Math.random();v=Math.random();return Math.sqrt(-2*Math.log(u))*Math.cos(2*PI*v)};
function trNoise(boxes){const out=[];for(const b of boxes){if(b.cls>3){out.push(b);continue}
  if(Math.random()<.03)continue;const w=b.box[2]-b.box[0],h=b.box[3]-b.box[1];const nb=b.box.slice();
  nb[0]+=gauss()*.02*w;nb[2]+=gauss()*.02*w;nb[1]+=gauss()*.02*h;nb[3]+=gauss()*.02*h;
  let cls=b.cls,conf=rnd(.8,.97);if(Math.random()<.03){cls=ri(0,3);conf=rnd(.3,.6)}out.push({cls,box:nb,tid:b.tid,conf})}
 if(Math.random()<.03){const x=rnd(.05,.8),y=rnd(.05,.8);out.push({cls:ri(0,3),box:[x,y,x+rnd(.06,.18),y+rnd(.08,.2)],tid:null,conf:rnd(.6,.9)})}
 return out}
function trSample(){if(!S||!CFG.running)return;const t=S.t,now=performance.now();const pbs=personBoxes();
 for(const cam of cams){const id=cam.userData.id;if(SCN.off[id])continue;
  let boxes=labels(cam,640,480,pbs).map(l=>({cls:l.cls,box:[l.r[0]/640,l.r[1]/480,l.r[2]/640,l.r[3]/480],tid:l.table_id||null,conf:l.cls>3?rnd(.7,.95):rnd(.8,.97)}));
  if(TR.cfg.noisy)boxes=trNoise(boxes);trIngest(id,boxes,t,now)}}
function trIngest(cam,boxes,t,now){const c=TR.cams[cam]=TR.cams[cam]||{frames:0,last:0};c.frames++;c.last=now;TR.frames++;
 const tb=boxes.filter(b=>b.cls<=3&&b.conf>=.5),pp=boxes.filter(b=>b.cls>=4);
 const camSlots=TR.slots.filter(s=>s.cam===cam&&!s.ignored);
 for(const b of tb){let s=null,bi=TR.cfg.iou;for(const x of camSlots){const v=bIou(x.box,b.box);if(v>=bi){bi=v;s=x}}
  if(!s){s={cam,id:++TR.slotSeq,box:b.box.slice(),n:0,first:t,last:t,lastWall:now,table:null,ignored:false,votes:{},conf:null,confAt:0,pend:null,people:0};TR.slots.push(s);camSlots.push(s)}
  else for(let i=0;i<4;i++)s.box[i]=s.box[i]*.98+b.box[i]*.02;
  s.n++;s.last=t;s.lastWall=now;s.rawCls=b.cls;s.rawConf=b.conf;b.slot=s;if(b.tid)s.votes[b.tid]=(s.votes[b.tid]||0)+1;
  if(!s.table&&s.n>=TR.cfg.promoteN&&t-s.first>=TR.cfg.promoteSec){const T={id:'T'+(++TR.tableSeq),name:null,slots:[s],occ:'FREE',since:t,people:0,lastWaiter:0,prevOcc:null,lastWall:now};s.table=T;TR.tables.push(T);trLog('sys',`נמצא שולחן חדש ${T.id} (${cam})`)}
  if(s.table){const occ=trOcc[b.cls];
   if(s.conf===null){s.conf=occ;s.confAt=t}
   else if(occ===s.conf)s.pend=null;
   else if(!s.pend||s.pend.occ!==occ)s.pend={occ,at:t};
   else if(t-s.pend.at>=TR.cfg.confirm){TR.trans.push({slot:s,t,from:s.conf,to:occ});if(TR.trans.length>400)TR.trans.shift();s.conf=occ;s.confAt=t;s.pend=null}}}
 TR.slots=TR.slots.filter(s=>s.table||s.ignored||t-s.last<=TR.cfg.ttl||s.cam!==cam);
 // people and waiters: each person goes to the nearest table whose enlarged box contains their centre
 const live=camSlots.filter(s=>s.table&&s.lastWall===now);live.forEach(s=>{s.people=0;s.waiterNow=false});const links=[];
 for(const p of pp){const cx=(p.box[0]+p.box[2])/2,cy=(p.box[1]+p.box[3])/2;let best=null,bd=1e9;
  for(const s of live){const w=s.box[2]-s.box[0],h=s.box[3]-s.box[1];
   if(cx>=s.box[0]-w*TR.cfg.growX&&cx<=s.box[2]+w*TR.cfg.growX&&cy>=s.box[1]-h*TR.cfg.growY&&cy<=s.box[3]+h*TR.cfg.growY){const d=Math.hypot(cx-(s.box[0]+s.box[2])/2,cy-(s.box[1]+s.box[3])/2);if(d<bd){bd=d;best=s}}}
  if(best){if(p.cls===5&&p.conf>=.6){best.table.lastWaiter=t;best.waiterNow=true}else if(p.cls===4)best.people++;links.push({p:[cx,cy],s:best,cls:p.cls})}}
 TR.last[cam]={boxes,links,wall:now}}
function trDerive(){const t=S.t,now=performance.now();
 for(const T of TR.tables){const sl=T.slots.filter(s=>s.conf!==null);if(!sl.length)continue;
  const f=sl.reduce((a,b)=>b.lastWall>a.lastWall?b:a);T.occ=f.conf;T.since=Math.min(...sl.filter(s=>s.conf===f.conf).map(s=>s.confAt));
  T.people=Math.max(...T.slots.map(s=>now-s.lastWall<4000?s.people:0));T.lastWall=Math.max(...T.slots.map(s=>s.lastWall));T.cams=[...new Set(T.slots.map(s=>s.cam))];
  const base=Math.max(T.since,T.lastWaiter||0),dur=t-base;
  T.needs=(T.occ==='WAITING_ORDER'&&dur>=TR.cfg.waitOrder)||(T.occ==='DIRTY'&&dur>=TR.cfg.dirtyWait);T.waitSec=Math.max(0,Math.round(t-T.since));
  T.stale=now-T.lastWall>TR.cfg.staleWall*1000;
  if(T.prevOcc!==null&&T.prevOcc!==T.occ)trLog('sys',`${T.name||T.id}: ${TLABA[T.prevOcc]} ← ${TLABA[T.occ]}`);T.prevOcc=T.occ;
  if(T.needs&&!TR.prevNeeds[T.id])trLog('alert',`${T.name||T.id}: התראה "צריך מלצר"`);if(!T.needs&&TR.prevNeeds[T.id])trLog('sys',`${T.name||T.id}: התראת "צריך מלצר" ירדה`);TR.prevNeeds[T.id]=T.needs}}
function trSuggest(){const out=[];const tr=new Map();for(const T of TR.tables)tr.set(T,TR.trans.filter(x=>x.slot.table===T));
 const ts=TR.tables.slice();for(let i=0;i<ts.length;i++)for(let j=i+1;j<ts.length;j++){const A=ts[i],B=ts[j];if((A.cams||[]).some(c=>(B.cams||[]).includes(c)))continue;
  const a=tr.get(A),b=tr.get(B),tot=Math.min(a.length,b.length);if(tot<3)continue;let m=0;
  for(const x of a)if(b.some(y=>y.from===x.from&&y.to===x.to&&Math.abs(y.t-x.t)<=25))m++;
  if(m>=3&&m/tot>=.7)out.push({a:A.id,b:B.id,matches:m,ratio:m/tot})}
 const used=new Set();TR.sugg=out.sort((x,y)=>y.ratio-x.ratio).filter(s=>{if(used.has(s.a)||used.has(s.b))return false;used.add(s.a);used.add(s.b);return true})}
function trMerge(aId,bId){const A=TR.tables.find(t=>t.id===aId),B=TR.tables.find(t=>t.id===bId);if(!A||!B)return;B.slots.forEach(s=>{s.table=A;A.slots.push(s)});TR.tables=TR.tables.filter(t=>t!==B);TR.sugg=TR.sugg.filter(s=>s.a!==bId&&s.b!==bId&&s.a!==aId&&s.b!==aId);trLog('sys',`מוזגו ${bId} לתוך ${A.name||A.id}`)}
function trRows(){return TR.tables.map(T=>({T}))}
/* ---- checker: tracker vs simulator truth ---- */
const VSETTLE=30,VSLACK=20;
function vMap(){const map={};for(const T of TR.tables){const votes={};for(const s of T.slots)for(const k in s.votes)votes[k]=(votes[k]||0)+s.votes[k];const e=Object.entries(votes).sort((a,b)=>b[1]-a[1])[0];if(e)(map[e[0]]=map[e[0]]||[]).push(T)}return map}
function vJudge(t,rows,now){const exp=EXPA[t.detail_state];if(!rows.length)return['wait','המערכת עוד לא זיהתה את השולחן'];const prob=[],wait=[];let allCut=true;
 for(const T of rows){const cut=(T.cams||[]).length>0&&T.cams.every(c=>c in TR.offSince);if(!cut)allCut=false;
  if(cut){if(!T.stale){const since=Math.min(...T.cams.map(c=>TR.offSince[c]));(now-since<TR.cfg.staleWall*1000+8000?wait:prob).push("מצלמה כבויה, המערכת אמורה לסמן 'אין מידע'")}continue}
  if(T.stale&&now-TR.camChange>TR.cfg.staleWall*1000+8000)prob.push("המערכת מסמנת 'אין מידע' למרות שיש מצלמה פעילה");
  if(T.occ!==exp){(t.state_seconds<VSETTLE?wait:prob).push(`אמת: ${DETAIL[t.detail_state]} · המערכת: ${TLABA[T.occ]}`);continue}
  const s=t.state_seconds;let want=null;
  if(t.detail_state==='WAITING_ORDER'){const th=TR.cfg.waitOrder;want=s>=th+VSLACK?true:s<th-VSLACK?false:null}
  else if(t.detail_state==='DIRTY'){const th=TR.cfg.dirtyWait;want=s>=th+VSLACK?true:s<th-VSLACK?false:null}
  else if(t.detail_state==='TAKING_ORDER')want=null;else want=false;
  const visit=T.lastWaiter&&S.t-T.lastWaiter<150;
  if(want===true&&!T.needs&&!(t.has_waiter||visit))prob.push("חייבת להיות התראת 'צריך מלצר'");
  else if(want===false&&T.needs&&s>VSETTLE)prob.push("יש התראת 'צריך מלצר' שאין לה סיבה")}
 if(prob.length)return['bad',prob[0]];if(wait.length)return['wait',wait[0]];if(allCut)return['ok',"מצלמה כבויה: המערכת סימנה 'אין מידע'"];
 return['ok','תואם'+((t.detail_state==='WANT_BILL'||t.detail_state==='PAYING')?' (חשבון לא נראה במצלמה)':'')]}
function vStep(h,v,d,cls){return`<div class="vstep ${cls}"><div class="h">${h}</div><div class="v">${v}</div><div class="d">${d}</div></div>`}
function trRender(){if(!S)return;const now=performance.now();trDerive();trSuggest();
 const truth=S.tables.map(tableTruth),map=vMap();
 // camera on/off bookkeeping
 const off=Object.keys(SCN.off).filter(k=>SCN.off[k]);const key=off.join(',');
 if(key!==TR.offSet){for(const c of off)if(!(c in TR.offSince)){TR.offSince[c]=now;trLog('sim',`${c} נותקה (תרחיש)`)}for(const c of Object.keys(TR.offSince))if(!off.includes(c)){delete TR.offSince[c];trLog('sim',`${c} חזרה לפעול`)}TR.offSet=key;TR.camChange=now}
 // steps
 const bad=[];for(const cam of cams){const id=cam.userData.id,c=TR.cams[id];if(SCN.off[id]){if(c&&now-c.last<TR.cfg.camWall*1000+8000&&now-TR.offSince[id]>TR.cfg.camWall*1000+8000)bad.push(id+' (מנותקת אבל עדיין מקבלים ממנה)');continue}
  if(!c||now-c.last>TR.cfg.camWall*1000+(CFG.running?0:1e9)){if(CFG.running&&now-TR.t0>3000)bad.push(id+' (לא מגיע מידע)')}}
 const cut=off.slice();
 const s1=!CFG.running?vStep('1 · מצלמות','מושהה','הסימולציה מושהית','wait'):bad.length?vStep('1 · מצלמות','המידע לא מגיע',esc(bad.join(', ')),'bad'):vStep('1 · מצלמות','מזינות את המערכת ✓',cut.length?'מנותקות בכוונה: '+cut.join(', '):cams.map(c=>c.userData.id).join(', '),'ok');
 const found=truth.filter(t=>(map[t.table_id]||[]).length).length,total=truth.length;let dup=truth.filter(t=>(map[t.table_id]||[]).length>1).length;
 const extra=TR.tables.length-Object.values(map).flat().length;
 const s2=vStep('2 · שולחנות',`${found}/${total} זוהו`+(found===total?' ✓':''),(dup?`${dup} נראים משתי מצלמות (מופיעים פעמיים עד מיזוג)`:'כל שולחן פעם אחת')+(extra>0?` · ${extra} לא תואמים לשולחן אמיתי`:''),found===total?(extra>0?'wait':'ok'):'wait');
 let rows='',ok=0,wait=0,badN=0;const badIds=[];
 for(const t of truth){const tr=map[t.table_id]||[];const[st,text]=vJudge(t,tr,now);if(st==='ok')ok++;else if(st==='wait')wait++;else if(st==='bad'){badN++;badIds.push(t.table_id)}
  const p=tr[0];const flags=p?[p.needs?'צריך מלצר':'',p.stale?'אין מידע':''].filter(Boolean).join(', '):'';
  rows+=`<tr class="${st}"><td><b>${esc(t.table_id)}</b></td><td>${DETAIL[t.detail_state]}${t.alert?' ⚠':''}</td><td>${TLABA[EXPA[t.detail_state]]}</td><td>${p?TLABA[p.occ]:'—'}${tr.length>1?` <span class="note">(+${tr.length-1} כפול)</span>`:''}</td><td>${t.people_count} / ${p?p.people:'—'}</td><td>${flags||'—'}</td><td class="res">${st==='ok'?'✓':st==='bad'?'✗':'…'} <span class="note">${esc(text)}</span></td></tr>`;
  const prev=TR.prevTruth[t.table_id];if(prev!==undefined&&prev!==t.detail_state){trLog('sim',`${t.table_id}: ${DETAIL[prev]} ← ${DETAIL[t.detail_state]}`);if(EXPA[prev]!==EXPA[t.detail_state]&&tr.length)TR.pending[t.table_id]={exp:EXPA[t.detail_state],at:now}}
  if(t.alert&&!TR.prevAlert[t.table_id])trLog('sim',`${t.table_id}: התראה בסימולטור (${t.alert==='NEEDS_WAITER'?'צריך מלצר':'מלוכלך הרבה זמן'})`);
  TR.prevTruth[t.table_id]=t.detail_state;TR.prevAlert[t.table_id]=t.alert;
  const pe=TR.pending[t.table_id];if(pe&&tr.some(x=>x.occ===pe.exp)){const lat=(now-pe.at)/1000;trLog('sys',`${t.table_id}: המערכת זיהתה "${TLABA[pe.exp]}" ${lat<1.2?'מיד':'אחרי '+lat.toFixed(0)+' שנ׳'} ✓`);delete TR.pending[t.table_id]}}
 TR.hist.push({at:now,ok,n:ok+badN});TR.hist=TR.hist.filter(h=>now-h.at<60000);const hs=TR.hist.reduce((a,h)=>[a[0]+h.ok,a[1]+h.n],[0,0]);
 const s3=vStep('3 · התאמה לאמת',`${ok}/${total} תואמים`+(badN?` · ${badN} שגויים`:''),wait?`${wait} מתעדכנים`:'כל השולחנות שנבדקו תואמים',badN?'bad':wait?'wait':'ok');
 let v;if(bad.length)v=['bad','תקלה: המידע מהמצלמות לא מגיע'];else if(badN)v=['bad',`לא תואם ב-${badN} שולחנות: ${badIds.join(', ')}`];else if(found<total)v=['wait',`מגלה שולחנות… ${found}/${total}`];else if(wait)v=['wait',`מתעדכן… ${ok}/${total} תואמים`];else v=['ok',`עובד ✓ כל ${total} השולחנות תואמים לסימולטור`];
 $('#vsteps').innerHTML=s1+s2+s3;
 $('#vtbl').innerHTML=`<table><thead><tr><th>שולחן</th><th>אמת בסימולטור</th><th>המערכת אמורה להראות</th><th>המערכת מראה</th><th>אנשים (אמת / מערכת)</th><th>התראות במערכת</th><th>תוצאה</th></tr></thead><tbody>${rows}</tbody></table>`;
 const vc=$('#verdict');vc.className='vchip '+v[0];vc.textContent=v[1];$('#vacc').textContent=hs[1]?`דיוק בדקה האחרונה: ${Math.round(100*hs[0]/hs[1])}%`:'';
 $('#vfeed').innerHTML=TR.feed.map(f=>`<div><span class="tm">${f.at}</span><span class="tag ${f.tag}">${f.tag==='sim'?'אמת':f.tag==='alert'?'התראה':'מערכת'}</span>${esc(f.text)}</div>`).join('')||'<div class="note">עוד לא קרה כלום. לחצו על כפתור בלשונית "תרחישים".</div>';
 trHeaderChips();trSysPane(now)}
function trHeaderChips(){
 if(!S)return;const wc=$('#waitChip'),wv=$('#waitVal'),lc=$('#longestChip'),lv=$('#longestVal');
 if(!wc||!lc)return;
 const occ={FREE:0,WAITING_ORDER:0,DINING:0,DIRTY:0};const diners=[];
 for(const T of TR.tables){const st=T.occ||'FREE';if(st in occ)occ[st]++;if(st==='DINING'||st==='WAITING_ORDER'||st==='OCCUPIED'){diners.push({T,dur:Math.max(0,S.t-T.since)})}}
 const free=occ.FREE;
 wc.hidden=false;
 if(free>0){wc.className='opchip';wv.textContent='מיידי · '+free+' פנויים'}
 else{const d=diners.filter(x=>TR.tables.find(t=>t===x.T)&&x.T.occ==='DINING').map(x=>x.dur).sort((a,b)=>a-b);const med=d.length?d[Math.floor(d.length/2)]:0;const wait=Math.max(0,2700-med);wc.className='opchip '+(wait>1200?'bad':wait>600?'warn':'');wv.textContent=wait<60?'<1 דק׳':Math.round(wait/60)+' דק׳'}
 if(diners.length){diners.sort((a,b)=>b.dur-a.dur);const top=diners[0];lc.hidden=false;lc.className='opchip '+(top.dur>3600?'bad':top.dur>2400?'warn':'');lv.textContent=fmtD(top.dur)+' · '+(top.T.name||top.T.id)}
 else{lc.hidden=true}
}
function trSysPane(now){const el=$('#p-sys');if(!el||el.hidden)return;if(TR.editing)return;
 const cams_=cams.map(c=>{const id=c.userData.id,o=SCN.off[id],cc=TR.cams[id];const on=!o&&cc&&now-cc.last<TR.cfg.camWall*1000+500;return`<span class="chip"><i class="dot" style="background:${on?'var(--free)':'var(--alert)'}"></i>${id}: ${on?'פעילה':'אין מידע'}</span>`}).join(' ');
 const sig=JSON.stringify([TR.sel,TR.tables.map(T=>[T.id,T.name,T.occ,T.people,T.needs,T.stale,T.cams&&T.cams.join()]),TR.sugg,TR.cfg.noisy,cams_]);
 const sec=TR.tables.map(T=>[T.id,fmtD(Math.max(0,S.t-T.since))]);
 if(sig!==TR.sig){TR.sig=sig;
  el.innerHTML=`<h3>מצלמות</h3><div class="scn-row">${cams_}</div>
  <div class="field tmp"><span class="tmpb">זמני</span><label for="trNoisy">גלאי רועש (תיבות מזיזות, החמצות, תיבות רפאים, מחלקות שגויות, כמו YOLO אמיתי)</label><input id="trNoisy" type="checkbox" ${TR.cfg.noisy?'checked':''} style="width:22px;height:22px"></div>
  ${TR.sugg.length?`<h3>הצעות מיזוג</h3>${TR.sugg.map(s=>`<div class="card small">נראה ש-<b>${s.a}</b> ו-<b>${s.b}</b> הם אותו שולחן (${s.matches} שינויים זהים בו-זמנית) <button data-m="${s.a}|${s.b}">מזג</button></div>`).join('')}<button data-m="all">מזג את כולם</button>`:''}
  <h3>שולחנות שהמערכת מצאה (${TR.tables.length}) ואיך היא חושבת</h3>
  ${TR.tables.map(T=>`<div class="card small${T.needs?' tneed':''}${T.stale?' tstale':''}${TR.sel===T.id?' tsel':''}" data-id="${T.id}" style="cursor:pointer"><b>${esc(T.name||T.id)}</b> <button data-r="${T.id}" title="שנה שם">✎</button> · ${TLABA[T.occ]} · <span data-tt="${T.id}"></span> · ${T.people} אנשים · ${(T.cams||[]).join('+')}${T.needs?' <span class="badge b-need">צריך מלצר</span>':''}${T.stale?' <span class="badge b-dirty">אין מידע</span>':''}<div class="why mute small" data-why="${T.id}"></div></div>`).join('')||'<p class="mute small">עוד לא נמצאו שולחנות, מחכה לתיבות מהמצלמות…</p>'}
  <button id="trReset">התחל מאפס (גלה שולחנות מחדש)</button>
  <p class="tmpnote"><span class="tmpb">זמני</span> זמני ה\"אין מידע\" כאן קצרים (${TR.cfg.staleWall} שניות במקום 30) כדי שתראה אותם בדמו.</p><p class="mute small">זה הקוד של המערכת רץ בתוך הדף: מקבל מהמצלמות רק תיבות (שולחנות, לקוחות, צוות), מגלה שולחנות לבד, מחכה ${TR.cfg.confirm} שניות לפני שמאשר שינוי מצב, ומתריע על הזמנה שמחכה מעל ${TR.cfg.waitOrder} שניות. אין לו גישה לאמת של הסימולטור, רק לאימות.</p>`;
  $('#trNoisy').onchange=e=>{TR.cfg.noisy=e.target.checked;TR.sig=''};$('#trReset').onclick=()=>{trReset();TR.sig=''}}
 TR.tables.forEach(T=>{const e=document.querySelector(`[data-why="${T.id}"]`);if(e)e.innerHTML=trWhy(T).map(esc).join('<br>')});
 sec.forEach(([id,txt])=>{const e=document.querySelector(`[data-tt="${id}"]`);if(e)e.textContent=txt})}
function trPaneClick(e){const b=e.target.closest('button');if(!b){const cd=e.target.closest('.card[data-id]');if(cd){TR.sel=TR.sel===cd.dataset.id?null:cd.dataset.id;TR.sig=''}return}
 if(b.dataset.m){if(b.dataset.m==='all')TR.sugg.slice().forEach(s=>trMerge(s.a,s.b));else{const[a,c]=b.dataset.m.split('|');trMerge(a,c)}TR.sig='';return}
 if(b.dataset.r){const T=TR.tables.find(t=>t.id===b.dataset.r);if(!T)return;TR.editing=T.id;const card=b.closest('.card');card.innerHTML=`<input id="trName" value="${esc(T.name||T.id)}" style="width:60%"> <button id="trSave">שמור</button> <button id="trCancel">ביטול</button>`;
  const done=save=>{if(save){const v=$('#trName').value.trim();T.name=v&&v!==T.id?v.slice(0,30):null}TR.editing=null;TR.sig=''};$('#trSave').onclick=()=>done(true);$('#trCancel').onclick=()=>done(false);$('#trName').focus()}}
$('#p-sys').addEventListener('click',trPaneClick);
$('#vtoggle').onclick=()=>{const c=$('#vp').classList.toggle('collapsed');$('#vtoggle').textContent=c?'הצג אימות':'הסתר אימות'};

function trWhy(T){const L=[];const now=performance.now();
 for(const s of T.slots){const age=((now-s.lastWall)/1000).toFixed(0);L.push(`${s.cam}: ${s.rawCls===undefined?'עוד לא נראה':`הגלאי אמר "${TLABA[trOcc[s.rawCls]]}" (ביטחון ${s.rawConf.toFixed(2)})`}${now-s.lastWall>1500?` · לפני ${age} שנ׳`:''}`)}
 const pend=T.slots.find(s=>s.pend);L.push(`מצב מאושר: ${TLABA[T.occ]} כבר ${fmtD(Math.max(0,S.t-T.since))}`+(pend?` · שינוי ל"${TLABA[pend.pend.occ]}" מחכה לאישור (${Math.max(0,S.t-pend.pend.at).toFixed(0)}/${TR.cfg.confirm} שנ׳)`:''));
 L.push(`${T.people} אנשים בתוך התיבה המורחבת של השולחן`);
 L.push(T.lastWaiter?`מלצר אחרון ליד השולחן לפני ${fmtD(Math.max(0,S.t-T.lastWaiter))}`:'עוד לא נראה מלצר ליד השולחן');
 const base=Math.max(T.since,T.lastWaiter||0),dur=Math.round(S.t-base);
 if(T.occ==='WAITING_ORDER')L.push(`מחכה להזמנה ${dur} שנ׳ בלי מלצר, סף ההתראה ${TR.cfg.waitOrder} → ${T.needs?'⚠ מתריעה':'עדיין לא'}`);
 else if(T.occ==='DIRTY')L.push(`מלוכלך ${dur} שנ׳ בלי מלצר, סף ההתראה ${TR.cfg.dirtyWait} → ${T.needs?'⚠ מתריעה':'עדיין לא'}`);
 else L.push('במצב הזה אין התראת זמן');
 return L}
const CLSCOL=['#3fb27f','#f0802a','#4a8fe0','#c9a227'],CLSNAME=['table_empty','table_waiting_order','table_dining','table_dirty','customer','staff'];
function trDraw(v,top){const cam=cams[v.i];if(!cam)return;const id=cam.userData.id,L=TR.last[id],c=ovx,now=performance.now();
 TR.vp[id]={x:v.x,y:top,w:v.w,h:v.h};c.save();c.font='600 11px Heebo, system-ui, sans-serif';c.textBaseline='top';
 const big=v.w>650;
 if(SCN.off[id]||!L||now-L.wall>1800){c.fillStyle='rgba(0,0,0,.72)';c.fillRect(v.x,top,v.w,v.h);c.fillStyle='#e5484d';c.font='700 16px Heebo, system-ui, sans-serif';c.textAlign='center';c.fillText(SCN.off[id]?'אין תמונה: המצלמה מנותקת':'מחכה לתמונה מהמצלמה…',v.x+v.w/2,top+v.h/2-8);c.restore();return}
 const R=b=>[v.x+b[0]*v.w,top+b[1]*v.h,(b[2]-b[0])*v.w,(b[3]-b[1])*v.h];
 // 1. raw detections, as the model sent them
 for(const b of L.boxes){const[x,y,w,h]=R(b.box);const col=b.cls<=3?CLSCOL[b.cls]:b.cls===4?'#ffffff':'#ff4fd8';
  c.setLineDash([4,3]);c.lineWidth=1;c.strokeStyle=col;c.globalAlpha=b.cls>3?.75:.9;c.strokeRect(x,y,w,h);c.setLineDash([]);c.globalAlpha=1;
  if(b.cls<=3&&(big||b.conf<.7)){c.fillStyle=col;c.font='600 9px monospace';c.fillText(`${CLSNAME[b.cls].replace('table_','')} ${b.conf.toFixed(2)}`,x+2,y+h-11);c.font='600 11px Heebo, system-ui, sans-serif'}
  if(b.cls<=3&&!b.slot&&b.conf<.5){c.fillStyle='#999';c.fillText('נדחה: ביטחון נמוך',x+2,y+2)}}
 // 2. who stands at which table
 c.lineWidth=1.2;for(const k of L.links){const sb=R(k.s.box),p=[v.x+k.p[0]*v.w,top+k.p[1]*v.h];c.strokeStyle=k.cls===5?'rgba(255,79,216,.9)':'rgba(255,255,255,.55)';c.beginPath();c.moveTo(p[0],p[1]);c.lineTo(sb[0]+sb[2]/2,sb[1]+sb[3]/2);c.stroke();c.fillStyle=k.cls===5?'#ff4fd8':'#fff';c.beginPath();c.arc(p[0],p[1],3,0,TAU);c.fill()}
 // 3. the tracker's own tables
 for(const s of TR.slots){if(s.cam!==id||s.ignored)continue;const[x,y,w,h]=R(s.box);
  if(!s.table){c.setLineDash([2,3]);c.strokeStyle='#aab';c.lineWidth=1.2;c.strokeRect(x,y,w,h);c.setLineDash([]);if(now-s.lastWall<1500){c.fillStyle='#aab';c.fillText(`מועמד ${Math.min(s.n,TR.cfg.promoteN)}/${TR.cfg.promoteN}`,x+2,y-12)}continue}
  const T=s.table,col=T.stale?'#888':({FREE:'#3fb27f',WAITING_ORDER:'#f0802a',DINING:'#4a8fe0',DIRTY:'#c9a227'})[s.conf||T.occ];
  const gx=w*TR.cfg.growX,gy=h*TR.cfg.growY;c.setLineDash([1,4]);c.strokeStyle='rgba(255,255,255,.35)';c.lineWidth=1;c.strokeRect(x-gx,y-gy,w+2*gx,h+2*gy);c.setLineDash([]);
  c.lineWidth=T.needs?4:2.5;c.strokeStyle=T.needs?'#e5484d':col;c.strokeRect(x,y,w,h);
  const sel=TR.sel===T.id;
  const lines=[`${T.name||T.id} · ${TLABA[s.conf||T.occ]} · ${s.people}👤${s.waiterNow?' +מלצר':''}`];
  if(s.pend)lines.push(`← ${TLABA[s.pend.occ]} ${Math.max(0,S.t-s.pend.at).toFixed(0)}/${TR.cfg.confirm}ש׳`);
  if(sel)lines.push(`${fmtD(Math.max(0,S.t-T.since))} במצב הזה`);
  if(T.needs)lines.push('⚠ צריך מלצר');if(T.stale)lines.push('אין מידע עדכני');
  if(sel){c.lineWidth=2;c.strokeStyle='#fff';c.strokeRect(x-3,y-3,w+6,h+6)}
  const lh=12,tw=Math.max(...lines.map(l=>c.measureText(l).width))+8,th=lines.length*lh+4;let ly=y-th-2;if(ly<top+2)ly=y+h+2;
  c.fillStyle='rgba(8,10,14,.82)';c.fillRect(x,ly,tw,th);c.fillStyle=T.needs?'#ff7b7f':col;c.fillRect(x,ly,3,th);
  lines.forEach((l,i)=>{c.fillStyle=i===0?'#fff':(l.startsWith('⚠')?'#ff7b7f':l.startsWith('←')?'#ffd36b':'#cbd3dd');c.fillText(l,x+6,ly+2+i*lh)})}
 // how the selected table is being thought about
 const selT=TR.tables.find(t=>t.id===TR.sel);
 if(selT&&selT.slots.some(s=>s.cam===id)){const ls=['איך המערכת חושבת על '+(selT.name||selT.id)].concat(trWhy(selT));c.font='600 11px Heebo, system-ui, sans-serif';
  const tw=Math.min(v.w-16,Math.max(...ls.map(l=>c.measureText(l).width))+14),lh=14;c.fillStyle='rgba(8,10,14,.9)';c.fillRect(v.x+v.w-tw-8,top+8,tw,ls.length*lh+8);c.strokeStyle='#fff';c.lineWidth=1;c.strokeRect(v.x+v.w-tw-8,top+8,tw,ls.length*lh+8);
  ls.forEach((l,i)=>{c.fillStyle=i===0?'#fff':l.includes('⚠')?'#ff7b7f':'#cbd3dd';c.fillText(l,v.x+v.w-tw-1,top+12+i*lh)})}
 // legend
 c.fillStyle='rgba(8,10,14,.75)';const lg='מקווקו: מה שהגלאי שלח · מלא: מה שהמערכת מחליטה · נקודות: הרחבה לספירת אנשים · קו: מי שייך לאיזה שולחן · לחצו על שולחן כדי לראות איך המערכת חושבת עליו';c.font='600 10px Heebo, system-ui, sans-serif';c.fillRect(v.x+6,top+v.h-18,Math.min(v.w-12,c.measureText(lg).width+10),15);c.fillStyle='#cbd3dd';c.fillText(lg,v.x+11,top+v.h-16);
 c.restore()}

$('#view').addEventListener('click',e=>{if(!window.__trShow||VIEW==='free')return;const r=$('#view').getBoundingClientRect(),px=e.clientX-r.left,py=e.clientY-r.top;let hit=null,ha=1e9;
 for(const cam of cams){const id=cam.userData.id,vp=TR.vp[id];if(!vp||px<vp.x||px>vp.x+vp.w||py<vp.y||py>vp.y+vp.h)continue;const nx=(px-vp.x)/vp.w,ny=(py-vp.y)/vp.h;
  for(const s of TR.slots){if(s.cam!==id||!s.table)continue;const b=s.box;if(nx>=b[0]&&nx<=b[2]&&ny>=b[1]&&ny<=b[3]){const a=(b[2]-b[0])*(b[3]-b[1]);if(a<ha){ha=a;hit=s.table.id}}}}
 TR.sel=hit;TR.sig=''});
$('#trv').onclick=()=>{window.__trShow=!window.__trShow;$('#trv').classList.toggle('on',window.__trShow);$('#trv').setAttribute('aria-pressed',window.__trShow)};
window.__trShow=true;$('#trv').classList.add('on');$('#trv').setAttribute('aria-pressed','true');
window.__trReady=true;window.__TR=TR;trReset();
setInterval(trSample,300);setInterval(trRender,500);
/*APP-END*/
