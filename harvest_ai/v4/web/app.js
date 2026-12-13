/* Human-only observations. No inference, automatic verdict, camera or robot APIs. */
(() => {
  'use strict';
  const $=id=>document.getElementById(id), clone=x=>JSON.parse(JSON.stringify(x));
  const fields=['reviewer','bbox','identity','previous','identity-evidence','ripeness','morphology','fruit-evidence',
    'attachment-status','attachment-xy','attachment-evidence','pedicel-id','part-type','pedicel-visibility','segments',
    'pedicel-evidence','association','association-evidence','notes','evidence','review-status','prediction'];
  let session,state,current=null,episode=null,fruit=null,supersedes=null,dirty=false,busy=false,image=null;
  let view={s:1,x:0,y:0},drag=null,line=[],generation=0;
  const canvas=$('canvas'),ctx=canvas.getContext('2d');
  function status(text){$('status').textContent=text;}
  function storage(key,value){try{if(value===undefined)return JSON.parse(localStorage.getItem(key)||'null');localStorage.setItem(key,JSON.stringify(value));}catch{status('Draft storage không khả dụng. Giữ tab mở hoặc copy notes trước khi rời.');}return null;}
  const metaKey=()=>`totet-v4:${session.catalog_sha256}:episode`;
  const draftKey=()=>`totet-v4:${session.catalog_sha256}:${current?.frame_id}:${episode||'unselected'}`;
  function collect(){return {values:Object.fromEntries(fields.map(id=>[id,$(id).value])),
    difficulties:[...$('difficulties').selectedOptions].map(o=>o.value),supersedes,episode,fruit,line:clone(line)};}
  function draft(){if(current&&dirty)storage(draftKey(),collect());}
  function guard(){draft();return !dirty||confirm('Có thay đổi chưa lưu. Draft được giữ riêng; chuyển màn hình?');}
  function changed(){dirty=true;draft();draw();}
  function safeJSON(id,fallback){try{return JSON.parse($(id).value);}catch{return fallback;}}
  async function api(path,body){const options=body===undefined?{}:{method:'POST',headers:{'Content-Type':'application/json','X-V4-Token':session.token},body:JSON.stringify(body)};
    const response=await fetch(path,options),data=await response.json();if(!response.ok)throw Error(data.error||response.status);return data;}
  function visible(){return session.catalog.frames.filter(f=>$('filter').value==='ALL'||state.progress.frame_status[f.frame_id]===$('filter').value);}
  function options(id,items,blank=''){const n=$(id);n.replaceChildren();if(blank!==null)n.add(new Option(blank,''));for(const [text,value] of items)n.add(new Option(text,value));}
  function renderFrameList(){options('frame',visible().map(f=>[`${f.frame_id} · ${state.progress.frame_status[f.frame_id]}`,f.frame_id]),null);if(current)$('frame').value=current.frame_id;}
  function episodeText(){ $('fruit-id').value=fruit||'';$('fruit-id').readOnly=!!episode;$('episode').textContent=episode?`Review episode ${episode} · locked ${fruit}`:'Chưa chọn target/episode';storage(metaKey(),{episode,fruit});}
  function previousOptions(){options('previous',state.events.filter(e=>e.review_episode_id===episode&&e.fruit_id===fruit&&e.frame_id!==current?.frame_id).map(e=>[`${e.frame_id} · ${e.event_id}`,e.event_id]),'View đầu — chưa có predecessor');}
  function blank(){ HTMLFormElement.prototype.reset.call($('form')); for(const id of fields)$(id).value='';$('attachment-xy').value='null';$('segments').value='[]';
    $('attest').checked=false;$('previous').disabled=false;supersedes=null;line=[];dirty=false;previousOptions();}
  function restore(value){for(const id of fields)$(id).value=value.values[id]??'';
    for(const option of $('difficulties').options)option.selected=value.difficulties.includes(option.value);
    supersedes=value.supersedes;line=value.line||[];$('attest').checked=false;$('single-fruit').checked=false;dirty=true;$('previous').disabled=!!supersedes;draw();
    status('Đã phục hồi draft chưa commit; cần tự xem RGB và tick lại.');}
  function refreshHistory(){const events=state.events.filter(e=>e.frame_id===current?.frame_id);
    options('history',events.map(e=>[`${e.fruit_id} · ${e.association} · ${e.event_id}`,e.event_id]),'Chọn event để đọc');
    $('history-detail').textContent='';$('progress').textContent=JSON.stringify(state.progress,null,2);}
  async function loadFrame(id){
    if(!id){current=null;image=null;blank();draw();status('Không có frame thuộc filter.');return;}
    const ticket=++generation;busy=true;
    try{current=session.catalog.frames.find(f=>f.frame_id===id);if(!current)throw Error('Unknown frame');$('frame').value=id;
      blank();options('prediction',current.predictions.map(p=>[`${p.prediction_id} · ${p.class_name} · ${p.confidence} (prediction only)`,p.prediction_id]),'ROI thủ công');
      $('provenance').textContent=JSON.stringify(current,null,2);$('predictions').textContent=JSON.stringify(current.predictions,null,2);refreshHistory();
      const loaded=new Image();loaded.src='/api/image?frame='+encodeURIComponent(id);await loaded.decode();if(ticket!==generation)return;
      image=loaded;fit();$('image-status').textContent=`RGB loaded ${image.naturalWidth}×${image.naturalHeight} · frame ${id}`;
      status('Chọn tường minh identity, maturity, morphology và association. Chưa lưu verdict.');
      const saved=storage(draftKey());if(saved&&saved.episode===episode&&saved.fruit===fruit)restore(saved);
    }finally{busy=false;}
  }
  async function refresh(){state=await api('/api/state');renderFrameList();refreshHistory();}
  function fit(){if(!image)return;view.s=Math.min(canvas.width/image.naturalWidth,canvas.height/image.naturalHeight)*.95;view.x=(canvas.width-image.naturalWidth*view.s)/2;view.y=(canvas.height-image.naturalHeight*view.s)/2;draw();}
  function draw(){ctx.clearRect(0,0,canvas.width,canvas.height);if(!image)return;ctx.save();ctx.translate(view.x,view.y);ctx.scale(view.s,view.s);ctx.drawImage(image,0,0);ctx.lineWidth=2/view.s;
    const point=p=>Array.isArray(p)&&p.length===2&&p.every(Number.isFinite);
    function path(points,color,closed=false){if(!Array.isArray(points)||!points.length||!points.every(point))return;ctx.strokeStyle=color;ctx.beginPath();points.forEach((p,i)=>i?ctx.lineTo(...p):ctx.moveTo(...p));if(closed)ctx.closePath();ctx.stroke();}
    const b=safeJSON('bbox',null);if(Array.isArray(b)&&b.length===4&&b.every(Number.isFinite)){ctx.strokeStyle='#ffe566';ctx.strokeRect(b[0],b[1],b[2]-b[0],b[3]-b[1]);}
    const a=safeJSON('attachment-xy',null);if(point(a)){ctx.strokeStyle='#66e5ff';ctx.beginPath();ctx.arc(a[0],a[1],4/view.s,0,Math.PI*2);ctx.stroke();}
    const segments=safeJSON('segments',[]);if(Array.isArray(segments))for(const segment of segments)if(Array.isArray(segment))path(segment,'#85ffad');
    path(line,'#ff9ce4');ctx.restore();}
  function screen(event){const r=canvas.getBoundingClientRect();return [(event.clientX-r.left)*canvas.width/r.width,(event.clientY-r.top)*canvas.height/r.height];}
  function pixel(event){const p=screen(event);return [Math.round((p[0]-view.x)/view.s),Math.round((p[1]-view.y)/view.s)];}
  function zoom(factor,p=[canvas.width/2,canvas.height/2]){const next=Math.max(.05,Math.min(100,view.s*factor));view.x=p[0]-(p[0]-view.x)*next/view.s;view.y=p[1]-(p[1]-view.y)*next/view.s;view.s=next;draw();}
  canvas.addEventListener('wheel',e=>{e.preventDefault();zoom(e.deltaY<0?1.2:1/1.2,screen(e));},{passive:false});
  canvas.addEventListener('pointerdown',e=>{if(!image||busy)return;canvas.setPointerCapture(e.pointerId);const p=pixel(e),s=screen(e);drag={p,s,origin:{...view},mode:$('mode').value};
    if(drag.mode==='attachment'){$('attachment-xy').value=JSON.stringify(p);changed();}
    if(drag.mode==='pedicel'){line.push(p);changed();}});
  canvas.addEventListener('pointermove',e=>{if(!drag)return;const p=screen(e);if(drag.mode==='pan'){view.x=drag.origin.x+p[0]-drag.s[0];view.y=drag.origin.y+p[1]-drag.s[1];draw();}});
  canvas.addEventListener('pointerup',e=>{if(drag?.mode==='fruit'){const p=pixel(e);$('bbox').value=JSON.stringify([Math.min(p[0],drag.p[0]),Math.min(p[1],drag.p[1]),Math.max(p[0],drag.p[0]),Math.max(p[1],drag.p[1])]);changed();}drag=null;});
  $('segment').onclick=()=>{if(line.length<2){status('Cần ít nhất hai điểm nhìn thấy; không nối qua vùng che.');return;}
    const segments=safeJSON('segments',[]);segments.push(line);line=[];$('segments').value=JSON.stringify(segments);changed();};
  $('clear').onclick=()=>{$('bbox').value='';$('attachment-xy').value='null';$('segments').value='[]';line=[];changed();};
  $('fit').onclick=fit;$('zoom-in').onclick=()=>zoom(1.3);$('zoom-out').onclick=()=>zoom(1/1.3);
  $('form').addEventListener('input',changed);$('form').addEventListener('change',changed);
  $('prediction').onchange=()=>{const p=current.predictions.find(p=>p.prediction_id===$('prediction').value);if(p)$('bbox').value=JSON.stringify(p.bbox);changed();};
  $('new-episode').onclick=()=>{if(!guard())return;const chosen=episode?prompt('Fruit ID cho episode mới (cần evidence vật lý):',fruit):$('fruit-id').value.trim();
    if(!chosen||!/^[A-Za-z0-9][A-Za-z0-9_.:-]{0,159}$/.test(chosen)){status('Cần fruit ID tường minh.');return;}
    fruit=chosen;episode=crypto.randomUUID();episodeText();blank();draw();status('Đã khóa fruit ID khai báo cho episode mới. Chưa xác minh identity vật lý.');};
  $('reset').onclick=()=>{if(guard()){blank();draw();}};
  async function navigate(id){if(busy)return;if(!guard()){$('frame').value=current?.frame_id||'';return;}await loadFrame(id);}
  $('frame').onchange=()=>navigate($('frame').value).catch(e=>status(e.message));
  for(const [id,delta] of [['prev',-1],['next',1]])$(id).onclick=()=>{const list=visible(),i=list.findIndex(f=>f.frame_id===current?.frame_id);if(list[i+delta])navigate(list[i+delta].frame_id).catch(e=>status(e.message));};
  let oldFilter='ALL';$('filter').onchange=async()=>{if(!guard()){$('filter').value=oldFilter;return;}oldFilter=$('filter').value;renderFrameList();const list=visible();await loadFrame(list.find(f=>f.frame_id===current?.frame_id)?.frame_id||list[0]?.frame_id);};
  function toEvent(){if(!episode||!fruit)throw Error('Bắt đầu episode và chọn đúng một fruit ID trước.');if(line.length)throw Error('Kết thúc đoạn cuống trước khi Save.');
    return {schema:'totet.v4.pair_observation_v1',event_id:crypto.randomUUID(),reviewed_utc:new Date().toISOString(),reviewer:$('reviewer').value,
      review_episode_id:episode,catalog_sha256:session.catalog_sha256,protocol_sha256:session.catalog.protocol_sha256,
      frame_id:current.frame_id,source_sha256:current.source.sha256,fruit_id:fruit,pedicel_id:$('pedicel-id').value||null,
      prediction_id:$('prediction').value||null,fruit_bbox:JSON.parse($('bbox').value),identity:$('identity').value,previous_event_id:$('previous').value||null,
      identity_evidence:$('identity-evidence').value,ripeness:$('ripeness').value,morphology:$('morphology').value,fruit_evidence:$('fruit-evidence').value,
      attachment:{status:$('attachment-status').value,xy:JSON.parse($('attachment-xy').value),evidence:$('attachment-evidence').value},
      pedicel:{part_type:$('part-type').value,visibility:$('pedicel-visibility').value,segments:JSON.parse($('segments').value),evidence:$('pedicel-evidence').value},
      association:$('association').value,association_evidence:$('association-evidence').value,difficulties:[...$('difficulties').selectedOptions].map(o=>o.value),
      notes:$('notes').value,evidence:$('evidence').value,manual_inspection:$('attest').checked,single_fruit_attestation:$('single-fruit').checked,review_status:$('review-status').value,supersedes,
      annotation_status:'PROTOCOL_PENDING',gt_status:'UNVERIFIED',execution_authorized:false,READY_FOR_CUT:false};}
  $('form').onsubmit=async e=>{e.preventDefault();if(busy)return;busy=true;$('save').disabled=true;
    try{const value=toEvent();await api('/api/events',value);dirty=false;storage(draftKey(),null);supersedes=value.event_id;
      await refresh();const list=visible();if(!list.some(f=>f.frame_id===current.frame_id))await loadFrame(list[0]?.frame_id);
      status('Observation đã commit. Protocol pending; chưa VERIFIED association, GT hoặc coverage.');
    }catch(error){status(error.message);}finally{busy=false;$('save').disabled=false;}};
  $('history').onchange=()=>{$('history-detail').textContent=JSON.stringify(state.events.find(e=>e.event_id===$('history').value)||null,null,2);};
  $('correction').onclick=()=>{if(!guard())return;const e=state.heads.find(e=>e.event_id===$('history').value);if(!e){status('Chọn current head để correction.');return;}
    episode=e.review_episode_id;fruit=e.fruit_id;episodeText();blank();
    const map={reviewer:e.reviewer,bbox:JSON.stringify(e.fruit_bbox),identity:e.identity,previous:e.previous_event_id||'',
      'identity-evidence':e.identity_evidence,ripeness:e.ripeness,morphology:e.morphology,'fruit-evidence':e.fruit_evidence,
      'attachment-status':e.attachment.status,'attachment-xy':JSON.stringify(e.attachment.xy),'attachment-evidence':e.attachment.evidence,
      'pedicel-id':e.pedicel_id||'','part-type':e.pedicel.part_type,'pedicel-visibility':e.pedicel.visibility,segments:JSON.stringify(e.pedicel.segments),
      'pedicel-evidence':e.pedicel.evidence,association:e.association,'association-evidence':e.association_evidence,notes:e.notes,evidence:e.evidence,
      'review-status':e.review_status,prediction:e.prediction_id||''};
    restore({values:map,difficulties:e.difficulties,supersedes:e.event_id});draft();draw();};
  function download(name,value){const url=URL.createObjectURL(new Blob([JSON.stringify(value,null,2)],{type:'application/json'}));const a=document.createElement('a');a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}
  $('export').onclick=async()=>{try{download('totet-v4-observations.json',await api('/api/export'));}catch(e){status(e.message);}};
  $('import').onchange=async()=>{const file=$('import').files[0];if(!file||!guard())return;if(file.size>4*1024*1024){status('Import vượt 4MiB; chia history theo parent trước child.');return;}
    try{const result=await api('/api/import',JSON.parse(await file.text()));await refresh();
      const list=visible();if(!list.some(f=>f.frame_id===current?.frame_id))await loadFrame(list[0]?.frame_id);
      status(JSON.stringify(result));}catch(e){status(e.message);}};
  $('replay').onclick=async()=>{if(!guard())return;try{if(!episode)throw Error('Chọn review episode trước.');$('trace').textContent=JSON.stringify(await api('/api/replay?episode='+encodeURIComponent(episode)),null,2);}catch(e){status(e.message);}};
  addEventListener('beforeunload',e=>{draft();if(dirty){e.preventDefault();e.returnValue='';}});
  async function start(){session=await api('/api/session');if(session.synthetic_fixture)$('banner').textContent='SYNTHETIC TEST ONLY — không phải ảnh pilot/GT/thực nghiệm camera. '+$('banner').textContent;
    const meta=storage(metaKey());if(meta){episode=meta.episode;fruit=meta.fruit;}episodeText();state=await api('/api/state');renderFrameList();await loadFrame(visible()[0]?.frame_id);}
  start().catch(e=>status('BLOCKED: '+e.message));
})();
