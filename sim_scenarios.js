/*SCN-BEGIN*/
/* Scenario controls: lets a person trigger situations by hand. Inserted into the simulator by patch_simulator.py. */
function scnTable(id){return S.tables.find(t=>t.id===id)}
function scnRelease(t){const w=t.claim;if(w){if(w.task&&w.task.release)w.task.release();w.task=null;w.then=null;w.path=[];w.cb=null;w.P.tray.visible=false;t.claim=null}}
function scnDropWaiters(t){S.waiters.forEach(w=>{if(w.task&&w.task.o&&w.task.o.t===t){w.task.release&&w.task.release();w.task=null;w.then=null;w.path=[];w.cb=null;w.P.tray.visible=false}})}
function scnBack(g){g.members.forEach(m=>{if(m.hidden){m.hidden=false;m.P.root.visible=true;sitDown(m,m.seat)}m.wcAt=0})}
const SCN_LEAVABLE=['WAITING_ORDER','TAKING_ORDER','WAITING_FOOD','EATING','WANT_BILL','PAYING'];
const SCN_A={
 seat(t,n){if(t.state!=='EMPTY'||t.reserved)return false;n=clamp(n||SCN.n,1,t.seats.length);const d=doorIn();
  const g={id:++S.seq,members:[],table:null,state:'ARRIVING',arrivedAt:S.t};
  for(let i=0;i<n;i++){const p=spawnPerson('adult',d.x+rnd(-.3,.3),d.z+rnd(-.2,.2));p.group=g;g.members.push(p)}
  S.groups.push(g);
  if(!seatGroup(g,t)){g.members.forEach(despawn);S.groups=S.groups.filter(q=>q!==g);return false}
  t.ignore=SCN.ignoreNew;return true},
 call(t){t.ignore=false;t.callAt=S.t;hasMsg(`תרחיש: שולחן ${t.id} קורא למלצר`)},
 ign(t){t.ignore=!t.ignore;hasMsg(`תרחיש: המלצרים ${t.ignore?'יתעלמו משולחן':'יחזרו לטפל בשולחן'} ${t.id}`)},
 food(t){const o=t.order;if(o&&S.kitchen.includes(o))o.ready=S.t},
 bill(t){if(t.state!=='EATING'||!t.group)return;scnBack(t.group);t.eatEnd=0;setState(t,'WANT_BILL');t.callAt=S.t;t.ignore=SCN.ignoreNew;setProps(t,'leftover');hasMsg(`תרחיש: שולחן ${t.id} מבקש חשבון`)},
 leave(t){const g=t.group;if(!g||!SCN_LEAVABLE.includes(t.state))return;
  scnRelease(t);scnDropWaiters(t);
  if(t.order){t.order.dead=true;S.kitchen=S.kitchen.filter(o=>o!==t.order);S.readyQ=S.readyQ.filter(o=>o!==t.order)}
  scnBack(g);setState(t,'LEAVING');t.leaveAt=0;const d=doorIn();
  t.dirtySeats=g.seatIdx.map(i=>t.seats[i]);t.dirtyDish=t.order?t.order.items.map(i=>i.dish):null;
  g.members.forEach(m=>{if(m.jacket){m.seat.ch.remove(m.jacket);m.jacket=null}if(m.bag){if(Math.random()<.3)t.extra.push(m.bag);else m.seat.ch.remove(m.bag);m.bag=null}
   setTimeout0(m,rnd(0,6),()=>standUp(m,()=>goTo(m,d.x,d.z,()=>despawn(m))))});
  hasMsg(`תרחיש: הלקוחות בשולחן ${t.id} קמו ועזבו`)},
 dirty(t){if(t.state!=='EMPTY'||t.reserved)return;t.dirtySeats=t.seats.slice(0,Math.min(2,t.seats.length));t.dirtyDish=null;setState(t,'DIRTY');t.callAt=S.t+20;t.ignore=SCN.ignoreNew;setProps(t,'dirty');hasMsg(`תרחיש: שולחן ${t.id} התלכלך`)},
 clean(t){if(t.state!=='DIRTY'&&t.state!=='CLEANING')return;scnRelease(t);for(const b of t.extra)b.parent&&b.parent.remove(b);t.extra=[];setState(t,'EMPTY');t.reserved=false;t.group=null;t.order=null;t.dirtySeats=null;t.ignore=false;setProps(t,'clean');hasMsg(`תרחיש: שולחן ${t.id} נוקה`)}
};
const SCN_BTNS={
 EMPTY:[['seat','',1],['dirty','לכלך']],
 SEATING:[],
 WAITING_ORDER:[['call','קרא למלצר'],['ign',''],['leave','עזבו']],
 TAKING_ORDER:[['leave','עזבו']],
 WAITING_FOOD:[['food','האוכל מוכן'],['leave','עזבו']],
 EATING:[['bill','בקשו חשבון'],['leave','עזבו']],
 WANT_BILL:[['call','קרא למלצר'],['ign',''],['leave','עזבו']],
 PAYING:[['leave','עזבו עכשיו']],
 LEAVING:[],
 DIRTY:[['clean','נקה עכשיו'],['call','קרא למלצר'],['ign','']],
 CLEANING:[['clean','סיים ניקוי']]};
SCN.info=()=>({pause:SCN.pause,off:Object.keys(SCN.off).filter(k=>SCN.off[k]),ignored:S.tables.filter(t=>t.ignore).map(t=>t.id)});
function scnTop(){
 const el=$('#scnTop');if(!el)return;
 el.innerHTML=`<h3>מהירות</h3><div class="scn-row">${[1,15,30,60].map(v=>`<button data-sp="${v}" class="${CFG.speed===v?'on':''}">×${v}</button>`).join('')}</div>
 <h3>לפני שלוחצים</h3>
 <div class="field"><label for="scnN">גודל קבוצה</label><select id="scnN">${[1,2,3,4,5,6].map(v=>`<option ${v===SCN.n?'selected':''}>${v}</option>`).join('')}</select></div>
 <div class="field"><label for="scnIgn">המלצרים יתעלמו משולחן שאני יוצר או מקדם</label><input id="scnIgn" type="checkbox" ${SCN.ignoreNew?'checked':''} style="width:22px;height:22px"></div>
 <h3>כל המסעדה</h3>
 <div class="scn-row"><button data-g="rand">קבוצה אקראית מהדלת</button><button data-g="fill">מלא את המסעדה</button><button data-g="pause" class="${SCN.pause?'on':''}">${SCN.pause?'המלצרים בהפסקה (לחץ לחזרה)':'שלח את כל המלצרים להפסקה'}</button></div>
 <h3>מצלמות</h3>
 <div class="scn-row">${cams.map(c=>{const id=c.userData.id,off=SCN.off[id];return`<button data-c="${id}" class="${off?'on':''}">${id}: ${off?'מנותקת (לחץ לחיבור)':'פועלת (לחץ לניתוק)'}</button>`}).join('')}</div>
 <h3>שולחנות</h3>`;
 $('#scnN').onchange=e=>{SCN.n=+e.target.value;scnList(true)};$('#scnIgn').onchange=e=>{SCN.ignoreNew=e.target.checked}}
function scnList(force){
 const el=$('#scnList');if(!el)return;const tr=S.tables.map(tableTruth);
 const sig=JSON.stringify([tr.map(x=>[x.table_id,x.detail_state,x.alert,!!scnTable(x.table_id).ignore]),SCN.n]);
 if(force||sig!==SCN.sig){SCN.sig=sig;
  el.innerHTML=tr.map(x=>{const t=scnTable(x.table_id);const btns=(SCN_BTNS[x.detail_state]||[]).map(([a,l,p])=>{
    let label=l;if(a==='seat')label=`הושב ${clamp(SCN.n,1,t.seats.length)}`;if(a==='ign')label=t.ignore?'המלצרים מתעלמים ✓ (בטל)':'מלצר יתעלם';
    return`<button data-a="${a}" data-t="${esc(x.table_id)}" class="${p?'primary':''}${a==='ign'&&t.ignore?' on':''}">${label}</button>`}).join('');
   return`<div class="card scn-card"><div class="scn-head"><b>${esc(x.table_id)}</b> <i class="dot" style="background:${STCOL[x.status]}"></i>${DETAIL[x.detail_state]} <span class="mute small tm" data-tm="${esc(x.table_id)}"></span>${x.alert?` <span class="badge ${x.alert==='NEEDS_WAITER'?'b-need':'b-dirty'}">${x.alert==='NEEDS_WAITER'?'צריך מלצר':'מלוכלך הרבה זמן'}</span>`:''}<span class="mute small"> · ${t.seats.length} מקומות</span>${x.detail_state==='WANT_BILL'||x.detail_state==='PAYING'?'<div class="mute small">המצלמה לא מבדילה בין אוכלים לחשבון, אז המערכת תראה את זה כ"אוכלים"</div>':''}</div><div class="scn-row">${btns||'<span class="mute small">אין פעולה זמינה כרגע</span>'}</div></div>`}).join('')}
 tr.forEach(x=>{const s=document.querySelector(`[data-tm="${x.table_id}"]`);if(s)s.textContent=fmtD(x.state_seconds)})}
function scnClick(e){const b=e.target.closest('button');if(!b)return;
 if(b.dataset.sp){CFG.speed=+b.dataset.sp;$('#speed').value=b.dataset.sp;scnTop();return}
 if(b.dataset.c){SCN.off[b.dataset.c]=!SCN.off[b.dataset.c];hasMsg(`תרחיש: ${b.dataset.c} ${SCN.off[b.dataset.c]?'נותקה':'חזרה לפעול'}`);scnTop();return}
 if(b.dataset.g){const g=b.dataset.g;
  if(g==='rand')spawnGroup();
  else if(g==='fill')S.tables.forEach(t=>{if(t.state==='EMPTY'&&!t.reserved)SCN_A.seat(t,Math.min(t.seats.length,ri(2,4)))});
  else if(g==='pause'){SCN.pause=!SCN.pause;hasMsg(SCN.pause?'תרחיש: כל המלצרים יצאו להפסקה':'תרחיש: המלצרים חזרו לעבודה')}
  scnTop();scnList(true);return}
 if(b.dataset.a){const t=scnTable(b.dataset.t);if(t){SCN_A[b.dataset.a](t);scnList(true)}}}
$('#p-scn').addEventListener('click',scnClick);scnTop();scnList(true);
setInterval(()=>{if(S&&!$('#p-scn').hidden)scnList(false)},400);

/* temporary things: light orange + the word "temporary", so nobody mistakes a test tool for the product */
function markTemp(el,text){if(!el||el.dataset.tmp)return;el.dataset.tmp='1';el.classList.add('tmp');
 const b=document.createElement('span');b.className='tmpb';b.textContent=text||'זמני';el.insertAdjacentElement('afterend',b)}
markTemp($('#rest'));markTemp($('#play'));markTemp($('#speed').closest('label'));
{const tb=document.querySelector('button[data-t="scn"]');if(tb){tb.classList.add('tmp');tb.textContent='תרחישים · זמני'}}
window.__scnReady=true;
/*SCN-END*/
