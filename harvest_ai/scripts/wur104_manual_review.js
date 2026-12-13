/* Manual observations over the existing immutable viewer; never infer a verdict. */
(async()=>{
  'use strict';
  const T=globalThis.Wur104ManualTools,V=globalThis.Wur104Viewer,$=id=>document.getElementById(id);
  const scopes=['BBOX','ANNOTATION','IMAGE','SCENE_MEMBERSHIP'];
  let session=null,state={events:[],progress:{case_status:{},by_scope:{}}},book=null,current=null,context=null;
  let scope='BBOX',targetId='',baseline=null,generation=0,pending=null,saving=false,guardPass=false;
  let filterSnapshot={};
  const fields=['reviewer','visibility','bbox-fit','scene','review-status','notes','evidence'];
  const panel=document.createElement('section');panel.className='panel manual-panel';panel.id='manual-panel';
  panel.innerHTML=`<h2>Ghi quan sát thủ công · không phê duyệt GT/anatomy</h2>
    <p id="manual-mode"></p><p id="manual-case-status"></p>
    <div class="bar"><label>Reviewer identity <input id="manual-reviewer" maxlength="160" autocomplete="off"></label>
    <label>Scope <select id="manual-scope">${scopes.map(s=>`<option>${s}</option>`).join('')}</select></label>
    <label>Target cụ thể <select id="manual-target"><option value="">— Chọn rõ target —</option></select></label><button id="manual-focus">Focus chosen bbox</button></div><pre id="manual-target-detail"></pre>
    <div class="bar"><label id="manual-visibility-label">Cấu trúc nhìn thấy <select id="manual-visibility"><option value="">— Chọn quan sát —</option><option>VISIBLE</option><option>NOT_VISIBLE</option><option>UNKNOWN</option><option>UNCLEAR</option></select></label>
    <label id="manual-fit-label">BBox phù hợp ảnh <select id="manual-bbox-fit"><option value="">— Chọn quan sát —</option><option>FITS_IMAGE</option><option>DOES_NOT_FIT_IMAGE</option><option>AMBIGUOUS</option><option>UNKNOWN</option><option>UNCLEAR</option></select></label>
    <label id="manual-scene-label">Scene observation <select id="manual-scene"><option value="">— Chọn quan sát —</option><option>SAME_SCENE_SUSPECTED</option><option>DIFFERENT_SCENE_SUSPECTED</option><option>UNKNOWN</option><option>UNCLEAR</option></select></label>
    <label>Trạng thái quan sát <select id="manual-review-status"><option value="">— Chọn rõ —</option><option>REVIEWED</option><option>NEEDS_RECHECK</option></select></label></div>
    <div class="manual-text"><label>Notes<textarea id="manual-notes" maxlength="12000"></textarea></label><label>Evidence cụ thể đã xem<textarea id="manual-evidence" maxlength="12000"></textarea></label></div>
    <div class="bar"><label><input id="manual-point-A" type="checkbox"> Đã xem point A</label><label><input id="manual-point-B" type="checkbox"> Đã xem point B</label>
    <label><input id="manual-attest" type="checkbox"> Tôi đã tự xem RGB và các lớp đối chiếu cần thiết</label></div>
    <p id="manual-revision">New observation · supersedes: null</p>
    <div class="bar"><button id="manual-save">Save new event</button><button id="manual-refresh">Load history / refresh</button><button id="manual-export">Export committed events JSON</button><button id="manual-export-drafts">Export draft backup</button>
    <label>Import export JSON <input id="manual-import" type="file" accept="application/json,.json"></label></div>
    <p id="manual-message" role="status" aria-live="polite">Loading local review store…</p><p id="manual-draft-warning" role="alert"></p>
    <details><summary>Lịch sử event đã lưu · bản cũ không bị ghi đè</summary><select id="manual-history"></select> <button id="manual-revise">Revise selected current event</button><pre id="manual-history-detail"></pre></details>
    <p class="muted">REVIEWED chỉ ghi đã có quan sát trong scope/target này. Không đổi 491 case gốc thành APPROVED; không chứng nhận anatomical correctness, coverage hoặc scene independence. Notes draft lưu riêng trong trình duyệt, chưa phải event trên đĩa.</p>`;
  document.querySelector('main.panels').after(panel);
  const style=document.createElement('style');style.textContent='.manual-panel h2{font-size:18px}.manual-panel input[type=checkbox]{width:auto}.manual-text{display:grid;grid-template-columns:1fr 1fr;gap:12px}.manual-text textarea{box-sizing:border-box;width:100%;height:100px;font:inherit}.manual-panel select{max-width:100%}#manual-target{max-width:650px}#manual-message{white-space:pre-wrap;color:#ffdb75}.manual-progress{padding:10px;border:1px solid #607285;border-radius:6px}@media(max-width:700px){.manual-text{grid-template-columns:1fr}}';document.head.append(style);
  const bar=document.createElement('div');bar.className='bar manual-progress';bar.innerHTML='<label>Review status trong scope <select id="manual-filter"><option value="ALL">ALL</option><option>PENDING_REVIEW</option><option>REVIEWED</option><option>NEEDS_RECHECK</option><option>NOT_APPLICABLE</option></select></label><span id="manual-progress"></span><button id="manual-open-form">Ghi quan sát ↓</button>';$('counts').after(bar);
  $('manual-open-form').onclick=()=>panel.scrollIntoView({behavior:'smooth'});
  document.querySelector('.notice').textContent='Source queue vẫn PENDING_REVIEW. Quan sát thủ công được lưu riêng bên dưới, không phê duyệt GT/anatomy/coverage/scene. Candidate records không phải số vật thể. Peduncle = cuống chùm; Petiole = cuống lá. READY_FOR_CUT=false.';
  for(const p of document.querySelectorAll('details p'))if(p.textContent.startsWith('Trang chỉ đọc:'))p.textContent='Các lớp ảnh/prediction/GT vẫn chỉ đọc. Form manual lưu quan sát vào kho event riêng trên laptop; không thay source queue, nhãn hoặc model.';
  let supersedes=null;
  const message=text=>{$('manual-message').textContent=text;};
  const snapshotFilters=()=>Object.fromEntries(['type','tag','class','search','manual-filter','manual-scope'].map(id=>[id,$(id).value]));
  function restoreFilters(){for(const [id,value] of Object.entries(filterSnapshot))$(id).value=value;}
  function value(){return {reviewer:$('manual-reviewer').value,visibility:$('manual-visibility').value,bbox_fit:$('manual-bbox-fit').value,scene:$('manual-scene').value,
    review_status:$('manual-review-status').value,notes:$('manual-notes').value,evidence:$('manual-evidence').value,
    points:['A','B'].filter(p=>$('manual-point-'+p).checked),attested:$('manual-attest').checked,supersedes};}
  function blank(){return {reviewer:$('manual-reviewer').value,visibility:'',bbox_fit:'',scene:'',review_status:'',notes:'',evidence:'',points:[],attested:false,supersedes:null};}
  const dirty=()=>!!(current&&baseline&&T.hasChanges(value(),baseline));
  function stash(){if(!book||!current||!context||context.case_id!==current.case_id)return;book.put(current.case_id,scope,targetId,{...value(),pending});book.put(current.case_id,scope,'__selection__',{targetId});$('manual-draft-warning').textContent=(!book.persistent||book.conflicted)?book.warning:'';}
  function controls(){const locked=saving||!!pending;
    for(const name of [...fields,'point-A','point-B','attest'])$('manual-'+name).disabled=locked||!context;
    $('manual-scope').disabled=locked;$('manual-target').disabled=locked||!context;$('manual-import').disabled=locked;$('manual-filter').disabled=locked;
    $('manual-save').disabled=saving||!context;$('manual-revise').disabled=locked||!context||!state.events.some(e=>e.event_id===$('manual-history').value&&T.heads(state.events).some(h=>h.event_id===e.event_id));}
  function apply(data){for(const name of fields){const key=name==='bbox-fit'?'bbox_fit':name==='review-status'?'review_status':name;$('manual-'+name).value=data[key]||'';}
    for(const p of ['A','B'])$('manual-point-'+p).checked=(data.points||[]).includes(p);$('manual-attest').checked=false;supersedes=data.supersedes||null;
    $('manual-revision').textContent='supersedes: '+(supersedes||'null · New observation');}
  function allow(nextId,force=false){
    if(saving||pending){message('Save chưa được xác nhận. Dùng Save/Refresh để kiểm tra đúng event ID trước khi đổi case.');restoreFilters();return false;}
    if(!force&&nextId===current?.case_id)return true;
    if(guardPass)return true;
    if(dirty()){
      stash();if(!confirm('Case có thay đổi chưa lưu thành event. Draft đã được giữ riêng. Rời case/scope/filter và giữ draft?')){restoreFilters();return false;}
    }
    guardPass=true;queueMicrotask(()=>{guardPass=false;});return true;
  }
  function showTargets(restore=true){
    if(!current||!context){targetId='';baseline=null;apply(blank());$('manual-target').replaceChildren(new Option('No loaded case',''));targetDetail();controls();history();progress();return;}
    const options=context?.targets[scope]||[];$('manual-target').replaceChildren(new Option('— Chọn rõ target —',''),...options.map(t=>new Option(t.label,t.target_id)));
    const selected=restore&&book?.get(current.case_id,scope,'__selection__');targetId=selected&&options.some(t=>t.target_id===selected.targetId)?selected.targetId:'';
    $('manual-target').value=targetId;baseline=blank();const stored=book?.get(current.case_id,scope,targetId);apply(stored||baseline);pending=stored?.pending||null;
    $('manual-visibility-label').hidden=scope==='SCENE_MEMBERSHIP';$('manual-fit-label').hidden=!['BBOX','ANNOTATION'].includes(scope);$('manual-scene-label').hidden=scope!=='SCENE_MEMBERSHIP';
    targetDetail();history();progress();controls();
    message(pending?'Draft có event chưa xác nhận; Save sẽ kiểm tra/thử lại đúng ID.':stored?'Đã khôi phục draft riêng của case/scope/target. Chưa lưu thành event.':'Chọn target và tự nhập quan sát. Không có verdict mặc định.');
  }
  async function afterCase(next){
    filterSnapshot=snapshotFilters();
    if(next?.case_id===current?.case_id&&context){progress();return;}
    stash();const token=++generation;current=next;context=null;pending=null;baseline=null;targetId='';apply(blank());$('manual-target').replaceChildren(new Option('Loading context…',''));controls();
    if(!next){showTargets();return;}
    try{const incoming=await request('/api/context?case='+encodeURIComponent(next.case_id));if(token!==generation)return;
      context=incoming;showTargets();
    }catch(error){if(token===generation)message('BLOCKED: '+error.message);}
  }
  globalThis.Wur104ManualBridge={beforeCase:id=>allow(id),beforeFilter:()=>allow(null,true),afterCase,
    acceptCase:c=>{const status=$('manual-filter').value;return status==='ALL'||state.progress.case_status[scope]?.[c.case_id]===status;}};
  function progress(){const p=state.progress.by_scope[scope]||{};
    $('manual-progress').textContent=`${scope}: PENDING ${p.PENDING_REVIEW||0} · REVIEWED ${p.REVIEWED||0} · RECHECK ${p.NEEDS_RECHECK||0} · N/A ${p.NOT_APPLICABLE||0} · ${state.progress.event_count||0} events toàn store`;
    $('manual-case-status').textContent=current?`${current.case_id} · ${scope}: ${state.progress.case_status[scope]?.[current.case_id]||'PENDING_REVIEW'} · scope khác không được duyệt theo.`:'No case selected';}
  function history(){const records=state.events.filter(e=>e.case_id===current?.case_id);$('manual-history').replaceChildren(new Option('— Chọn event để mở lại —',''),...records.map(e=>new Option(`${e.reviewed_utc} · ${e.reviewer} · ${e.scope} · ${e.target.label} · ${e.review_status}`,e.event_id)));
    $('manual-history-detail').textContent='';$('manual-revise').disabled=true;}
  async function request(path,body,raw=false){const response=await fetch(path,{method:body===undefined?'GET':'POST',headers:body===undefined?{}:{'Content-Type':'application/json','X-WUR104-Token':session?.token||''},...(body===undefined?{}:{body:raw?body:JSON.stringify(body)})});
    const result=await response.json();if(!response.ok){const error=Error(result.error||'Local server rejected request');error.httpStatus=response.status;throw error;}return result;}
  async function refresh(){state=await request('/api/state');progress();history();}
  function makeEvent(){
    if(!context||!current)throw Error('No loaded case');
    if(!$('status').textContent.startsWith('RGB loaded')||![...document.querySelectorAll('main canvas')].every(c=>c.dataset.imageId===String(current.image_id)))throw Error('Wait for source RGB and matching image views to load');
    const data=value(),target=context.targets[scope].find(t=>t.target_id===targetId);
    if(!target)throw Error('Choose the exact scope/target');
    if(!data.reviewer.trim()||!data.notes.trim()||!data.evidence.trim()||!data.review_status||!data.attested||!data.points.length)throw Error('Nhập reviewer, notes, evidence, trạng thái; xác nhận đã xem source và point A/B.');
    if(scope!=='SCENE_MEMBERSHIP'&&!data.visibility||['BBOX','ANNOTATION'].includes(scope)&&!data.bbox_fit||scope==='SCENE_MEMBERSHIP'&&!data.scene)throw Error('Chọn rõ quan sát; UNKNOWN/UNCLEAR/AMBIGUOUS là hợp lệ.');
    if(target.kind==='PREDICTION'&&!data.points.includes(target.system.slice(-1)))throw Error('Target prediction point chưa được xác nhận đã xem');
    return {schema:'wur104_manual_observation_event_v1',event_id:crypto.randomUUID(),reviewer:data.reviewer.trim(),reviewed_utc:new Date().toISOString(),case_id:current.case_id,case_sha256:context.case_sha256,image_id:context.image_id,annotation_id:context.annotation_id,
      scope,target,binding:context.binding,decision:{visibility:scope==='SCENE_MEMBERSHIP'?null:data.visibility,bbox_fit:['BBOX','ANNOTATION'].includes(scope)?data.bbox_fit:null,scene_membership:scope==='SCENE_MEMBERSHIP'?data.scene:null},review_status:data.review_status,notes:data.notes,evidence:data.evidence,manual_inspection:true,observed_points:data.points,supersedes:data.supersedes,
      annotation_correctness:'UNKNOWN',anatomical_correctness:'UNKNOWN',scene_independence:'UNKNOWN',coverage_approval:false,READY_FOR_CUT:false};
  }
  function saved(event){pending=null;book.remove(event.case_id,event.scope,event.target.target_id);baseline=blank();apply(baseline);stash();history();progress();
    message(`SAVED event ${event.event_id}\n${event.scope} · ${event.review_status}. Event cũ giữ nguyên; original queue vẫn PENDING_REVIEW.`);}
  $('manual-save').onclick=async()=>{if(saving)return;try{
      if(!pending)pending=makeEvent();stash();saving=true;controls();
      const already=state.events.find(e=>e.event_id===pending.event_id);
      if(already){if(T.stable(already)!==T.stable(pending))throw Error('Immutable event ID conflict');const event=pending;saved(event);V.refresh();return;}
      try{await request('/api/events',pending);}catch(error){await refresh();const match=state.events.find(e=>e.event_id===pending.event_id);if(!match||T.stable(match)!==T.stable(pending)){if(error.httpStatus){pending=null;stash();}throw error;}}
      const event=pending;await refresh();saved(event);
    }catch(error){message('Not saved/confirmation pending: '+error.message+'\nDraft giữ nguyên. Refresh kiểm tra lịch sử trước khi thử lại.');}
    finally{saving=false;controls();if(!pending&&!dirty()){guardPass=true;V.refresh();queueMicrotask(()=>{guardPass=false;});}}};
  $('manual-refresh').onclick=async()=>{try{await refresh();if(pending){const match=state.events.find(e=>e.event_id===pending.event_id);if(match){if(T.stable(match)!==T.stable(pending))throw Error('Event ID conflict');saved(pending);}else message('Event ID chưa có trong committed history. Save thử lại cùng ID; draft chưa bị mất.');}else message('Đã mở lại lịch sử từ đĩa. Draft giữ riêng.');}catch(error){message('BLOCKED: '+error.message);}finally{controls();}};
  $('manual-scope').onchange=()=>{const chosen=$('manual-scope').value;if(!allow(null,true))return;stash();scope=chosen;targetId='';pending=null;showTargets();filterSnapshot=snapshotFilters();V.refresh();};
  function targetDetail(){const target=context?.targets[scope]?.find(t=>t.target_id===targetId);$('manual-target-detail').textContent=target?JSON.stringify(target,null,2):'Chưa chọn target. Source bbox dùng pixel ảnh đã xoay EXIF.';}
  $('manual-target').onchange=()=>{if(!current||!context)return;const chosen=$('manual-target').value;if(!allow(null,true)){$('manual-target').value=targetId;return;}stash();targetId=chosen;baseline=blank();const stored=book.get(current.case_id,scope,targetId);apply(stored||baseline);pending=stored?.pending||null;targetDetail();stash();controls();};
  $('manual-focus').onclick=()=>{const target=context?.targets[scope]?.find(t=>t.target_id===targetId),b=target?.bbox_xyxy_source_px;if(!b)return message('Chọn target có bbox cụ thể.');if(target.system){$('point').value=target.system.slice(-1);$('point').onchange();}const margin=Math.max(20,(b[2]-b[0])*.25,(b[3]-b[1])*.25);V.focusBounds([b[0]-margin,b[1]-margin,b[2]+margin,b[3]+margin]);};
  $('manual-filter').onchange=()=>V.refresh();
  for(const name of fields)$('manual-'+name).addEventListener('input',()=>{stash();message(book?.persistent?'Draft chưa lưu thành event.':book?.warning||'Draft in memory only');});
  for(const name of ['point-A','point-B','attest'])$('manual-'+name).onchange=stash;
  $('manual-history').onchange=()=>{const event=state.events.find(e=>e.event_id===$('manual-history').value);$('manual-history-detail').textContent=event?JSON.stringify(event,null,2):'';controls();};
  $('manual-revise').onclick=()=>{const event=state.events.find(e=>e.event_id===$('manual-history').value);if(!event||!allow(null,true))return;stash();scope=event.scope;$('manual-scope').value=scope;showTargets(false);targetId=event.target.target_id;$('manual-target').value=targetId;
    baseline=blank();apply({...baseline,visibility:event.decision.visibility,bbox_fit:event.decision.bbox_fit,scene:event.decision.scene_membership,review_status:event.review_status,notes:event.notes,evidence:event.evidence,supersedes:event.event_id});pending=null;stash();message('Revision draft: chọn/kiểm tra lại quan sát, reviewer và xác nhận đã xem. Save tạo event mới có supersedes.');};
  $('manual-export').onclick=async()=>{try{const data=await request('/api/export'),url=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'})),a=document.createElement('a');a.href=url;a.download=`wur104-manual-v1-${new Date().toISOString().replace(/[:.]/g,'-')}.json`;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);message('Export committed events từ đĩa; draft không được tính là review.');}catch(error){message(error.message);}};
  $('manual-export-drafts').onclick=()=>{if(!book)return;stash();const url=URL.createObjectURL(new Blob([JSON.stringify(book.exportAll(),null,2)],{type:'application/json'})),a=document.createElement('a');a.href=url;a.download='wur104-manual-DRAFT-BACKUP-'+Date.now()+'.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);message('Đã export draft và conflict copies; đây không phải review events và không được import vào real review store.');};
  $('manual-import').onchange=async event=>{const file=event.target.files[0];if(!file)return;try{if(file.size>16*1024*1024)throw Error('Import quá16MiB');if(!allow(null,true))return;await request('/api/import',await file.text(),true);await refresh();message('Import validated/append-only. Exact replay không tạo duplicate.');}catch(error){message('Import rejected: '+error.message);}finally{event.target.value='';}};
  window.addEventListener('beforeunload',event=>{stash();if(dirty()||pending){event.preventDefault();event.returnValue='';}});
  controls();
  try{session=await request('/api/session');book=new T.DraftBook(localStorage,session.queue_sha256);await refresh();
    $('manual-mode').textContent=session.synthetic_fixture?'SYNTHETIC FIXTURE ONLY · không phải review thật':'Real manual review store · chỉ người dùng tự ghi quan sát';
    filterSnapshot=snapshotFilters();await afterCase(V.current());
  }catch(error){message('BLOCKED: '+error.message);$('manual-save').disabled=true;}
})();
