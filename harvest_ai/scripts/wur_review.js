/* Optional WUR mode for the existing canonical annotation reviewer. No server writes. */
(() => {
  if(new URLSearchParams(location.search).get('geometry')==='1')return;
  const el = id => document.getElementById(id);
  const tools=globalThis.WurReviewTools;
  const panel = document.createElement('div');
  panel.className = 'panel';
  panel.style.marginBottom = '1rem';
  panel.innerHTML = `<h2>WUR structural review</h2>
    <label>Queue URL <input id="wurUrl" size="82" value="/harvest_ai/datasets/normalized/wur_structural/review_queue.json"></label>
    <button id="wurLoad">Load WUR queue</button>
    <br><label>Priority sidecar <input id="wurPriorityUrl" size="82" value="/harvest_ai/reviews/wur_priority_v1/priority.json"></label>
    <label>Import previous decisions <input id="wurImport" type="file" accept=".json"></label>
    <div id="wurActions" hidden>
      <label>Task <select id="wurTask"><option value="all">All</option><option>detect</option><option>peduncle_pose</option><option>petiole_pose</option><option>quarantine</option></select></label>
      <label>Panel <select id="wurPanel"><option value="all">All suggestions</option></select></label>
      <label>Group <select id="wurGroup"><option value="all">All groups</option></select></label>
      <label>Decision <select id="wurDecisionFilter"><option value="all">All</option><option>UNKNOWN</option><option>REVIEWED</option><option>REJECTED</option></select></label>
      <label>Sort <select id="wurSort"><option value="priority">Priority</option><option value="source">Source order</option></select></label><br>
      <button id="wurPrevious">Previous</button> <button id="wurNext">Next</button>
      <select id="wurSample" style="max-width:65%"></select><br>
      <label><input id="wurOriginal" type="checkbox"> Show original source image</label>
      <label><input id="wurCompare" type="checkbox" checked> Paired comparison</label>
      <label>Comparison <select id="wurCompareKind"><option value="auto">Auto</option><option value="roi">Source / ROI</option><option value="pair">pHash peer</option></select></label>
      <span id="wurClasses"></span><br>
      <label>Status <select id="wurStatus"><option>UNKNOWN</option><option>REVIEWED</option><option>REJECTED</option></select></label>
      <label>Reviewer <input id="wurReviewer"></label><br>
      <label><input id="wurCoverage" type="checkbox"> Annotation coverage is complete for this task in this image/ROI</label><br>
      <label><input id="wurGeometry" type="checkbox"> Boxes, category, keypoint order/visibility and any clipping were checked</label><br>
      <label>Evidence/notes <input id="wurNotes" size="85"></label><br>
      <label>Reason <select id="wurReason"><option value="">Choose if rejecting</option></select></label>
      <label>Affected annotation IDs (optional) <input id="wurAffected" placeholder="e.g. 1712, 1713"></label><br>
      <button id="wurSave">Save this decision</button> <button id="wurExport">Export decisions JSON</button>
      <div><label>pHash pair <select id="wurPair"></select></label>
      <label>Pair verdict <select id="wurPairVerdict"><option>UNSURE</option><option>SAME_SCENE_OR_DUPLICATE</option><option>DIFFERENT_CONTENT</option></select></label>
      <button id="wurSavePair" disabled>Save pair verdict (both sources viewed)</button></div>
      <p class="note">Keys outside input fields: arrows move; R/X select approve/reject; S saves, Shift+S saves then next; E exports. None of these keys fills coverage checks.</p>
      <details id="wurBulkPanel"><summary>Batch thumbnail grid and explicit decisions</summary><div style="border-top:1px solid #ddd;padding-top:.7rem"><button id="wurGridPrevious">Previous page</button> <button id="wurGridNext">Next page</button>
      <button id="wurSelectPage">Select page</button> <button id="wurClearSelected">Clear selection</button> <span id="wurSelectedCount"></span>
      <div id="wurGrid" style="display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:.5rem;margin:.5rem 0"></div>
      <label>Batch status <select id="wurBatchStatus"><option>REJECTED</option><option>UNKNOWN</option><option>REVIEWED</option></select></label>
      <label><input id="wurBatchAttest" type="checkbox"> I inspected every selected sample; for REVIEWED I attest complete coverage and correct annotations for each.</label>
      <button id="wurApplyBatch">Apply explicit batch decision</button></div></details>
      <p class="note">REVIEWED requires both checks and a reviewer. Quarantine items cannot become training samples here. The scene split is provisional and needs separate evidence before training. Browser decisions are saved locally and must be exported.</p>
    </div>`;
  document.querySelector('section').before(panel);
  const comparisonPanel=document.createElement('div');comparisonPanel.innerHTML='<p id="wurComparisonCaption" class="note"></p><canvas id="wurCompareCanvas" hidden></canvas>';
  comparisonPanel.hidden=true;
  const jsonDetails=document.createElement('details'),jsonSummary=document.createElement('summary');jsonSummary.textContent='Annotation JSON and provenance';jsonDetails.open=true;
  const editorLabel=document.querySelector('label[for="editor"]');editorLabel.before(comparisonPanel);editorLabel.before(jsonDetails);
  jsonDetails.appendChild(jsonSummary);jsonDetails.appendChild(editorLabel);jsonDetails.appendChild(el('editor'));
  let queue = null, index = 0, filtered = [], decisions = new Map(), displayed = null, imageLoaded = false;
  let priority=null,byid=new Map(),pairs=new Map(),pairDecisions=new Map(),selected=new Set(),visited=new Map(),gridPage=0;
  let compared=null,comparisonLoaded=false,comparisonType=null,comparisonSample=null;
  const colors = ['#efad25', '#bd66e2', '#1eacd3', '#ed5680'];
  const names = ['tomato', 'main_stem', 'peduncle (cluster stalk)', 'petiole (leaf stalk)'];
  el('wurClasses').innerHTML = names.map((n,i)=>`<label style="color:${colors[i]}"><input data-wur-class="${i}" type="checkbox" checked> ${n}</label>`).join(' ');
  for(const [value,label] of Object.entries(tools.reasons)){const option=document.createElement('option');option.value=value;option.textContent=label;el('wurReason').appendChild(option);}
  const message = value => el('status').textContent = value;
  const storageKey = () => 'wur-review-' + queue.derivative_manifest_sha256;
  function persist() { localStorage.setItem(storageKey(), JSON.stringify([...decisions.values()]));localStorage.setItem(storageKey()+'-pairs',JSON.stringify([...pairDecisions.values()])); }
  async function activate(data) {
    if (data.schema !== 'wur_review_queue_v1' || !Array.isArray(data.samples)) throw Error('Not a WUR review queue');
    if(queue&&queue.derivative_manifest_sha256!==data.derivative_manifest_sha256){visited.clear();selected.clear();}
    queue = data;
    priority=null;
    try{
      const response=await fetch(el('wurPriorityUrl').value);
      if(response.ok){const value=await response.json();if(value.schema==='wur_review_priority_v1'&&value.derivative_manifest_sha256===queue.derivative_manifest_sha256){priority=value;const known=new Set(queue.samples.map(s=>s.sample_id));queue.samples.push(...(priority.extra_samples||[]).filter(s=>!known.has(s.sample_id)));}}
    }catch(error){console.info('Priority sidecar unavailable; base queue remains usable.',error.message);}
    byid=new Map(queue.samples.map(s=>[s.sample_id,s]));pairs=new Map((priority?.pairs||[]).map(p=>[p.pair_id,p]));
    decisions = new Map(JSON.parse(localStorage.getItem(storageKey()) || '[]').map(d=>[d.sample_id,d]));
    pairDecisions=new Map(JSON.parse(localStorage.getItem(storageKey()+'-pairs')||'[]').map(d=>[d.pair_id,d]));
    function options(element,values){const first=document.createElement('option');first.value='all';first.textContent='All';element.replaceChildren(first,...values.map(v=>{const o=document.createElement('option');o.value=v;o.textContent=v;return o;}));element.value='all';}
    options(el('wurPanel'),Object.keys(priority?.panels||{}));options(el('wurGroup'),[...new Set(queue.samples.map(s=>priority?.entries?.[s.sample_id]?.group_id||s.group_id||'quarantine'))].sort());
    const requestedPanel=new URLSearchParams(location.search).get('panel');if(priority?.panels?.[requestedPanel])el('wurPanel').value=requestedPanel;
    el('wurActions').hidden = false;
    el('editor').readOnly = true;
    jsonDetails.open=false;
    document.querySelector('label[for="editor"]').textContent='WUR sample provenance and annotations (read only)';
    el('download').textContent='Export WUR decisions';
    el('validate').textContent='WUR validation guidance';
    const requestedTask=new URLSearchParams(location.search).get('task');
    if(['detect','peduncle_pose','petiole_pose','quarantine'].includes(requestedTask))el('wurTask').value=requestedTask;
    document.querySelector('header p').textContent = 'WUR structural review: inspect original source boxes and six-point skeletons, then export sample decisions. Tomato maturity and individual-fruit pedicels are not labelled by this source.';
    const legend=document.querySelector('section > .panel:first-child > p.note');
    const validationNote=document.querySelector('section > .panel:last-child > p.note');
    if(legend)legend.textContent='Colors: tomato yellow, main stem purple, cluster peduncle cyan, leaf petiole pink. Point names and skeletons follow each source category.';
    if(validationNote)validationNote.textContent='Validate this derivative with python harvest_ai/scripts/validate_wur.py. Export decisions, then run wur_review_stats.py; scene review is separate and training remains gated.';
    el('imageFile').closest('label').hidden = true;
    el('jsonFile').closest('label').hidden = true;
    el('render').onclick = draw;
    el('validate').onclick = () => message('WUR format validation is recorded in validation_report.json. Confirm coverage and annotation quality manually; use validate_wur.py after export.');
    el('download').onclick = exportDecisions;
    filter(new URLSearchParams(location.search).get('sample'));
  }
  function filter(requestedId=null) {
    filtered=tools.filterSamples(queue.samples,{task:el('wurTask').value,panel:el('wurPanel').value||'all',group:el('wurGroup').value||'all',
      status:el('wurDecisionFilter').value||'all',sort:el('wurSort').value||'priority'},priority,decisions);
    index=Math.max(0,filtered.findIndex(s=>s.sample_id===requestedId));gridPage=Math.floor(index/12);
    el('wurSample').replaceChildren(...filtered.map((s,i)=>{const o=document.createElement('option');o.value=i;o.textContent=`${s.sample_id} | image ${s.source_image_id} | ${(s.source_annotation_ids||[]).length} annotation(s)`;return o;}));
    show();
  }
  function show() {
    const sample = filtered[index];
    if (!sample){displayed=null;imageLoaded=false;el('wurSave').disabled=true;el('canvas').getContext('2d').clearRect(0,0,el('canvas').width,el('canvas').height);el('wurCompareCanvas').hidden=true;renderGrid();return message('No samples match these filters.');}
    el('wurSample').value = index;
    const decision = decisions.get(sample.sample_id) || {status:'UNKNOWN'};
    el('wurStatus').value = decision.status;
    el('wurReviewer').value = decision.reviewer || el('wurReviewer').value;
    el('wurCoverage').checked = decision.coverage_complete === true;
    el('wurGeometry').checked = decision.annotations_verified === true;
    el('wurNotes').value = decision.notes || '';
    el('wurReason').value=decision.reason_code||'';el('wurAffected').value=(decision.affected_annotation_ids||[]).join(', ');
    el('editor').value = JSON.stringify(sample,null,2);
    imageLoaded=false;el('wurSave').disabled=true;
    const oldCanvas=el('canvas');oldCanvas.getContext('2d').clearRect(0,0,oldCanvas.width,oldCanvas.height);
    displayed = new Image();const loading=displayed;
    displayed.onload = () => {if(displayed!==loading)return;imageLoaded=true;markViewed(sample,el('wurOriginal').checked||!sample.crop_xyxy_px?'source':'crop');el('wurSave').disabled=false;draw();updatePairGate();renderGrid();};
    displayed.onerror = () => {if(displayed!==loading)return;imageLoaded=false;el('wurSave').disabled=false;message('Image cannot load. This sample cannot be REVIEWED. Start serve_wur_review.py and open the reviewer over http://127.0.0.1.');};
    displayed.src = encodeURI(el('wurOriginal').checked ? sample.source_image_url : sample.image_url);
    const pairOptions=(priority?.entries?.[sample.sample_id]?.pair_ids||[]).map(id=>{const o=document.createElement('option');o.value=id;o.textContent=id+' · Hamming '+pairs.get(id).phash_distance;return o;});
    el('wurPair').replaceChildren(...pairOptions);el('wurPair').value=pairOptions[0]?.value||'';
    const previousPair=pairDecisions.get(el('wurPair').value);el('wurPairVerdict').value=previousPair?.verdict||'UNSURE';
    loadComparison();gridPage=Math.floor(index/12);renderGrid();
  }
  function paint(canvas,photo,anns,roi=null,origin=[0,0]) {
    const ctx=canvas.getContext('2d');
    const zoom=Math.max(1,Math.min(4,600/photo.naturalWidth));
    canvas.width=Math.round(photo.naturalWidth*zoom);canvas.height=Math.round(photo.naturalHeight*zoom);
    ctx.scale(zoom,zoom);
    ctx.drawImage(photo,0,0);
    const scale=Math.max(1,photo.naturalWidth/900)/zoom;ctx.lineWidth=2*scale;ctx.font=`${13*scale}px sans-serif`;
    const textPosition=(text,x,y)=>[Math.max(0,Math.min(x,photo.naturalWidth-ctx.measureText(text).width-2*scale)),Math.max(14*scale,Math.min(y,photo.naturalHeight-2*scale))];
    for(const ann of anns||[]) {
      const toggle=document.querySelector(`[data-wur-class="${ann.class_id}"]`);if(toggle && !toggle.checked) continue;
      const color=colors[ann.class_id] || '#eee';ctx.strokeStyle=color;ctx.fillStyle=color;
      if(ann.bbox_repair){const [sx,sy,sw,sh]=ann.source_bbox;ctx.setLineDash([5*scale,3*scale]);ctx.strokeStyle='#ff5f32';ctx.strokeRect(sx-origin[0],sy-origin[1],sw,sh);ctx.setLineDash([]);ctx.strokeStyle=color;}
      const [x,y,w,h]=ann.bbox;ctx.strokeRect(x,y,w,h);
      const boxLabel=`${ann.class_name} #${ann.id}`,boxPosition=textPosition(boxLabel,x,Math.max(15*scale,y));
      ctx.strokeStyle='#111';ctx.lineWidth=3*scale;ctx.strokeText(boxLabel,...boxPosition);
      ctx.fillText(boxLabel,...boxPosition);ctx.lineWidth=2*scale;ctx.strokeStyle=color;
      const points=ann.keypoints||[];
      for(const [a,b] of ann.skeleton||[]) {
        const i=(a-1)*3,j=(b-1)*3;
        if(points[i+2] && points[j+2]) {ctx.beginPath();ctx.moveTo(points[i],points[i+1]);ctx.lineTo(points[j],points[j+1]);ctx.stroke();}
      }
      for(let i=0;i<points.length;i+=3) {
        const [px,py,v]=points.slice(i,i+3);if(!v)continue;
        ctx.beginPath();ctx.arc(px,py,4*scale,0,2*Math.PI);
        if(v===2)ctx.fill();else ctx.stroke();
        const label=`${i/3+1}:${ann.keypoint_names[i/3]} v${v}`;
        const position=textPosition(label,px+5*scale,py+13*scale);
        ctx.strokeStyle='#111';ctx.lineWidth=3*scale;ctx.strokeText(label,...position);ctx.fillText(label,...position);ctx.strokeStyle=color;ctx.lineWidth=2*scale;
      }
    }
    if(roi){ctx.strokeStyle='#ffeb33';ctx.lineWidth=3*scale;ctx.strokeRect(roi[0],roi[1],roi[2]-roi[0],roi[3]-roi[1]);}
  }
  function draw() {
    const sample=filtered[index]; if(!displayed || !displayed.complete || !displayed.naturalWidth || !sample) return;
    const original=el('wurOriginal').checked;
    paint(el('canvas'),displayed,original?(sample.source_annotations||sample.annotations):sample.annotations,
      original?sample.crop_xyxy_px:null,original||!sample.crop_xyxy_px?[0,0]:sample.crop_xyxy_px.slice(0,2));
    drawComparison();
    const meta=priority?.entries?.[sample.sample_id];
    message(`${index+1}/${filtered.length} · ${sample.sample_id}\nWUR source file: ${sample.source_filename||sample.file_name} · image ID: ${sample.source_image_id}\nSource annotation IDs: ${(sample.source_annotation_ids||[]).join(', ')}\nGroup: ${sample.group_id||'quarantine'} · split: ${sample.split||'none'} · scene independence: UNKNOWN\nSuggestion score: ${meta?.score||0} · ${(meta?.tags||[]).join(', ')}\n${(meta?.reasons||[]).join('\n')}\n${(sample.errors||[]).join('\n')}\nSaved sample decisions: ${decisions.size}; pair verdicts: ${pairDecisions.size}. Scores do not confirm errors or coverage.`);
  }
  function markViewed(sample,view){if(!visited.has(sample.sample_id))visited.set(sample.sample_id,new Set());visited.get(sample.sample_id).add(view);}
  function updatePairGate(){const sample=filtered[index];el('wurSavePair').disabled=!(sample&&pairs.has(el('wurPair').value)&&imageLoaded&&comparisonLoaded&&comparisonType==='peer'&&(!sample.crop_xyxy_px||el('wurOriginal').checked));}
  function loadComparison(){
    compared=null;comparisonLoaded=false;comparisonSample=null;comparisonType=null;comparisonPanel.hidden=true;el('wurCompareCanvas').hidden=true;updatePairGate();
    const sample=filtered[index];if(!sample||!el('wurCompare').checked)return;
    const kind=el('wurCompareKind').value||'auto',pair=pairs.get(el('wurPair').value);
    if((kind==='roi'||kind==='auto')&&sample.crop_xyxy_px){comparisonType=el('wurOriginal').checked?'crop':'source';comparisonSample=sample;}
    else if((kind==='pair'||kind==='auto')&&pair){comparisonType='peer';comparisonSample=byid.get(tools.peerSampleId(pair,sample));}
    if(!comparisonSample)return;
    compared=new Image();const loading=compared;
    compared.onload=()=>{if(compared!==loading)return;comparisonLoaded=true;if(comparisonType==='source'||comparisonType==='crop')markViewed(sample,comparisonType);drawComparison();updatePairGate();renderGrid();};
    compared.onerror=()=>{if(compared!==loading)return;comparisonLoaded=false;comparisonPanel.hidden=false;el('wurCompareCanvas').hidden=true;el('wurComparisonCaption').textContent='Comparison failed to load; approval/pair verdict remains restricted.';updatePairGate();};
    compared.src=encodeURI(comparisonType==='crop'?comparisonSample.image_url:comparisonSample.source_image_url);
  }
  function drawComparison(){
    const sample=filtered[index];if(!sample||!comparisonLoaded||!compared?.complete)return;
    const canvas=el('wurCompareCanvas');comparisonPanel.hidden=false;canvas.hidden=false;
    const sourceIds=new Set(sample.source_annotation_ids||[]);
    const anns=comparisonType==='crop'?sample.annotations:comparisonType==='source'?(sample.source_annotations||[]).filter(a=>sourceIds.has(a.id)):[];
    paint(canvas,compared,anns,comparisonType==='source'?sample.crop_xyxy_px:null,
      comparisonType==='crop'?sample.crop_xyxy_px.slice(0,2):[0,0]);
    const points=priority?.entries?.[sample.sample_id]?.features?.pose_correspondence?.points||[];
    el('wurComparisonCaption').textContent=comparisonType==='peer'?`pHash peer: image ${comparisonSample.source_image_id} · ${comparisonSample.source_filename||comparisonSample.file_name}. Candidate only; DIFFERENT_CONTENT does not prove independent scenes.`:
      `${comparisonType==='source'?'Source image with ROI in yellow':'ROI'} · ${sample.pose_task||sample.task} · `+points.map(p=>`${p.index}:${p.name} v${p.visibility}${p.edge_fraction!==null&&p.edge_fraction<=.06?' EDGE':''}`).join(' | ');
  }
  function renderGrid(){
    const grid=el('wurGrid');grid.replaceChildren();const page=filtered.slice(gridPage*12,gridPage*12+12);
    for(const sample of page){
      const card=document.createElement('div');card.style.border='1px solid #ddd';card.style.padding='.35rem';
      const checkbox=document.createElement('input');checkbox.type='checkbox';checkbox.checked=selected.has(sample.sample_id);
      checkbox.onchange=()=>{if(checkbox.checked)selected.add(sample.sample_id);else selected.delete(sample.sample_id);el('wurSelectedCount').textContent=`${selected.size} selected`;};
      const label=document.createElement('span');label.textContent=sample.sample_id+' · '+(decisions.get(sample.sample_id)?.status||'UNKNOWN');
      const image=document.createElement('img');image.src=encodeURI(sample.image_url);image.loading='lazy';image.style.width='100%';image.style.height='100px';image.style.objectFit='contain';image.style.cursor='pointer';
      image.onclick=()=>{index=filtered.findIndex(s=>s.sample_id===sample.sample_id);show();};
      const state=document.createElement('small');state.textContent=' Viewed: '+[...(visited.get(sample.sample_id)||[])].join('+');
      card.appendChild(checkbox);card.appendChild(label);card.appendChild(image);card.appendChild(state);grid.appendChild(card);
    }
    el('wurSelectedCount').textContent=`${selected.size} selected · page ${gridPage+1}/${Math.max(1,Math.ceil(filtered.length/12))}`;
  }
  function save() {
    try{
      const sample=filtered[index];if(!sample)throw Error('no current sample');
      const status=el('wurStatus').value;if(status==='REVIEWED'&&!imageLoaded)throw Error('current image is not loaded');
      const affected=el('wurAffected').value.split(',').map(v=>v.trim()).filter(Boolean).map(Number);
      const records=tools.makeDecisions([sample.sample_id],status,byid,visited,{reviewer:el('wurReviewer').value,
        coverage:el('wurCoverage').checked,annotations:el('wurGeometry').checked,reason:el('wurReason').value,
        notes:el('wurNotes').value,affected});
      decisions.set(sample.sample_id,records[0]);persist();draw();renderGrid();return true;
    }catch(error){message(error.message);return false;}
  }
  function applyBatch(){
    try{
      const status=el('wurBatchStatus').value;
      const records=tools.makeDecisions([...selected],status,byid,visited,{reviewer:el('wurReviewer').value,batch:true,
        attestation:el('wurBatchAttest').checked,coverage:status==='REVIEWED'&&el('wurBatchAttest').checked,
        annotations:status==='REVIEWED'&&el('wurBatchAttest').checked,reason:el('wurReason').value,notes:el('wurNotes').value});
      records.forEach(d=>decisions.set(d.sample_id,d));selected.clear();el('wurBatchAttest').checked=false;persist();filter();
    }catch(error){message(error.message);}
  }
  function savePair(){
    try{
      const pair=pairs.get(el('wurPair').value);if(!pair)throw Error('no current pHash pair');
      const sample=filtered[index];const record=tools.makePairDecision(pair,el('wurPairVerdict').value,{reviewer:el('wurReviewer').value,
        seenA:imageLoaded&&(!sample.crop_xyxy_px||el('wurOriginal').checked),seenB:comparisonLoaded&&comparisonType==='peer',
        viewedImageIds:[sample.source_image_id,comparisonSample?.source_image_id],notes:el('wurNotes').value});
      pairDecisions.set(pair.pair_id,record);persist();draw();
    }catch(error){message(error.message);}
  }
  function exportDecisions() {
    if(!queue)return;
    const value={schema:'wur_review_decisions_v1',derivative_manifest_sha256:queue.derivative_manifest_sha256,
      priority_bundle_id:priority?.priority_bundle_id||null,review_tool_version:'priority-v1',decisions:[...decisions.values()],pair_decisions:[...pairDecisions.values()]};
    const link=document.createElement('a');link.href=URL.createObjectURL(new Blob([JSON.stringify(value,null,2)+'\n'],{type:'application/json'}));link.download='wur_review_decisions.json';link.click();URL.revokeObjectURL(link.href);
  }
  el('wurLoad').onclick=async()=>{try{const response=await fetch(el('wurUrl').value);if(!response.ok)throw Error(`HTTP ${response.status}`);await activate(await response.json());}catch(e){message(e.message);}};
  for(const name of ['wurTask','wurPanel','wurGroup','wurDecisionFilter','wurSort'])el(name).onchange=()=>filter();
  el('wurSample').onchange=()=>{index=Number(el('wurSample').value);show();};
  el('wurOriginal').onchange=show;
  el('wurCompare').onchange=loadComparison;el('wurCompareKind').onchange=loadComparison;
  el('wurPair').onchange=()=>{el('wurPairVerdict').value=pairDecisions.get(el('wurPair').value)?.verdict||'UNSURE';loadComparison();};
  el('wurPrevious').onclick=()=>{index=Math.max(0,index-1);show();};
  el('wurNext').onclick=()=>{index=Math.min(filtered.length-1,index+1);show();};
  el('wurSave').onclick=save;el('wurExport').onclick=exportDecisions;
  el('wurApplyBatch').onclick=applyBatch;el('wurSavePair').onclick=savePair;
  el('wurGridPrevious').onclick=()=>{gridPage=Math.max(0,gridPage-1);renderGrid();};
  el('wurGridNext').onclick=()=>{gridPage=Math.min(Math.max(0,Math.ceil(filtered.length/12)-1),gridPage+1);renderGrid();};
  el('wurSelectPage').onclick=()=>{filtered.slice(gridPage*12,gridPage*12+12).forEach(s=>selected.add(s.sample_id));renderGrid();};
  el('wurClearSelected').onclick=()=>{selected.clear();renderGrid();};
  document.querySelectorAll('[data-wur-class]').forEach(c=>c.onchange=draw);
  el('wurImport').onchange=async event=>{try{
    if(!queue)throw Error('Load the queue first');const value=JSON.parse(await event.target.files[0].text());
    if(value.schema!=='wur_review_decisions_v1'||value.derivative_manifest_sha256!==queue.derivative_manifest_sha256)throw Error('Review manifest fingerprint differs');
    const merged=tools.mergeReviewImport(value,decisions,pairDecisions,byid,pairs);
    decisions=merged.decisions;pairDecisions=merged.pairDecisions;persist();show();
  }catch(e){message(e.message);}};
  document.addEventListener('keydown',event=>{
    if(!queue||['INPUT','SELECT','TEXTAREA'].includes(event.target?.tagName))return;
    if(event.key==='ArrowRight')el('wurNext').onclick();else if(event.key==='ArrowLeft')el('wurPrevious').onclick();
    else if(event.key.toLowerCase()==='r')el('wurStatus').value='REVIEWED';else if(event.key.toLowerCase()==='x')el('wurStatus').value='REJECTED';
    else if(event.key.toLowerCase()==='s'){if(save()&&event.shiftKey)el('wurNext').onclick();}else if(event.key.toLowerCase()==='e')exportDecisions();
  });
  if(new URLSearchParams(location.search).has('wur')) el('wurLoad').click();
})();
