/* Saved-only WUR104 mode; navigation math reused from the annotation reviewer. */
(() => {
  'use strict';
  const T = globalThis.WurGeometryReviewTools;
  const q = JSON.parse(document.getElementById('queue-data').textContent);
  const el = id => document.getElementById(id);
  const colors = {2:'#1eacd3',3:'#ed5680'};
  const canvases = ['rgb','gt','fp32','hef'].map(el);
  let visible = [], current = null, image = null, view = null, generation = 0;
  const pretty = value => JSON.stringify(value, null, 2);
  const number = value => value === null || value === undefined ? 'null' : Number(value).toFixed(6);
  const bounds = c => c.GT_bbox_xywh ? [c.GT_bbox_xywh[0], c.GT_bbox_xywh[1], c.GT_bbox_xywh[0]+c.GT_bbox_xywh[2], c.GT_bbox_xywh[1]+c.GT_bbox_xywh[3]] : c.focus_bbox_xyxy;
  const label = c => `#${c.priority_rank} · image${c.image_id} / ${c.annotation_id === null ? 'ann NONE' : 'ann'+c.annotation_id} · ${c.class_name} · ${c.transition_B || c.case_type}${c.coverage_candidate ? ' · '+c.coverage_candidate.system : ''}`;
  const box = ann => [ann.bbox[0], ann.bbox[1], ann.bbox[0]+ann.bbox[2], ann.bbox[1]+ann.bbox[3]];
  const size = () => [canvases[0].clientWidth, canvases[0].clientHeight];
  function table(id, headers, rows) {
    const head = document.createElement('tr');
    for (const title of headers) {const th=document.createElement('th');th.textContent=title;head.append(th);}
    el(id).replaceChildren(head);
    for (const row of rows) {const tr=document.createElement('tr');for (const value of row) {const td=document.createElement('td');td.textContent=value;tr.append(td);}el(id).append(tr);}
  }
  function draw() {
    const point = el('point').value;
    for (const canvas of canvases) {
      const w=canvas.clientWidth,h=canvas.clientHeight,dpr=devicePixelRatio||1;
      canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr);
      const ctx=canvas.getContext('2d');ctx.setTransform(dpr,0,0,dpr,0,0);ctx.fillStyle='#080e15';ctx.fillRect(0,0,w,h);
      if (!current || !image || !view) continue;
      const meta=q.images[current.image_id],s=view.scale;
      ctx.save();ctx.translate(view.tx,view.ty);ctx.scale(s,s);ctx.drawImage(image,0,0);
      const rect=(b,color,width=2,dashed=false,text='')=>{ctx.strokeStyle=color;ctx.lineWidth=width/s;ctx.setLineDash(dashed?[5/s,4/s]:[]);ctx.strokeRect(b[0],b[1],b[2]-b[0],b[3]-b[1]);ctx.setLineDash([]);
        if(text){ctx.font=`${12/s}px system-ui`;ctx.lineWidth=3/s;ctx.strokeStyle='#080e15';const y=Math.max(14/s,b[1]-4/s);ctx.strokeText(text,b[0],y);ctx.fillStyle=color;ctx.fillText(text,b[0],y);}};
      if (canvas.id !== 'rgb') {
        const neighbors=el('neighbors').checked;
        if(canvas.id==='gt'||el('gt-context').checked)for(const ann of meta.gt){const target=ann.id===current.annotation_id;
          if(neighbors||target)rect(box(ann),target?'#ffdb75':'#fff',target?3:1.5,canvas.id!=='gt',`ann${ann.id} ${ann.class_name}`);}
        if(canvas.id==='fp32'||canvas.id==='hef') {
          const system=(canvas.id==='fp32'?'FP32_PT_':'HEF_')+point;
          const target=current.points?.[point]?.[canvas.id==='fp32'?'FP32':'HEF'];
          for(const pred of meta.predictions[system]) {
            const selected=current.coverage_candidate ? current.coverage_candidate.system===system&&current.coverage_candidate.prediction_index===pred.prediction_index : target?.matched_prediction_index===pred.prediction_index;
            const nearest=target?.best_same_class?.prediction_index===pred.prediction_index;
            if(neighbors||selected||nearest)rect(pred.bbox_xyxy_source_px,selected?'#ffdb75':colors[pred.class_id],selected?3:2,false,`P${pred.prediction_index} ${pred.class_name} ${pred.confidence.toFixed(3)}${nearest&&!selected?' nearest':''}`);
          }
        }
      }
      ctx.restore();canvas.dataset.imageId=String(current.image_id);canvas.dataset.scale=String(s);canvas.dataset.tx=String(view.tx);canvas.dataset.ty=String(view.ty);
    }
  }
  function fit(focus=false) {
    if (!image||!current) return;
    const meta=q.images[current.image_id];let b=[0,0,meta.width,meta.height];const target=bounds(current);
    if(focus&&target){const margin=Math.max(25,(target[2]-target[0])*.3,(target[3]-target[1])*.3);b=[Math.max(0,target[0]-margin),Math.max(0,target[1]-margin),Math.min(meta.width,target[2]+margin),Math.min(meta.height,target[3]+margin)];}
    view=T.fit(b,...size());draw();
  }
  function evidence() {
    const point=el('point').value,ev=current.points?.[point];
    const rows=[];
    if(ev) for(const role of ['FP32','HEF']) {
      const r=ev[role],p=r.matched_prediction,b=r.best_same_class;
      rows.push([r.system,p ? 'GT ASSIGNED (saved)' : 'NO saved GT assignment',p?.prediction_index??'null',number(p?.confidence),number(r.saved_matched_IoU),b?.prediction_index??'null',number(b?.confidence),number(b?.iou_to_target)]);
    }
    table('evidence',['System','GT assignment','Matched P','Confidence','Matched IoU','Nearest same-class P','Confidence','IoU to target'],rows);
    el('observation').textContent=ev ? `${ev.saved_transition} · ${ev.saved_failure_observation}. Nearest box is a geometric observation; it does not change the saved assignment.` : current.coverage_candidate ? `Unmatched candidate record from ${current.coverage_candidate.system}; same-class GT=${current.coverage_candidate.same_class_gt_count}, max IoU=${number(current.coverage_candidate.max_iou)}. Annotation ID, if present, is nearest reference only. Showing point ${point}. Physical visibility UNKNOWN.` : 'No published structural GT on this image. Inspect all RGB areas; predictions do not establish a real structure or annotation error.';
    el('fp32-title').textContent=`FP32 PT · ${point} · saved structural predictions`;
    el('hef-title').textContent=`HEF · ${point} · saved structural predictions`;
    const meta=q.images[current.image_id],predictionRows=[];
    for(const system of ['FP32_PT_'+point,'HEF_'+point])for(const p of meta.predictions[system])predictionRows.push([system,p.prediction_index,p.class_name,number(p.confidence),pretty(p.bbox_xyxy_source_px),p.saved_assignment,p.published_annotation_reference_id??'null',number(p.saved_IoU)]);
    table('predictions',['System','P','Class','Confidence','Source bbox xyxy','Saved assignment','Published annotation reference','Saved IoU'],predictionRows);
    el('detail').textContent=pretty(current);
  }
  async function show(caseId) {
    current=q.cases.find(c=>c.case_id===caseId);if(!current)return;
    const token=++generation;image=null;view=null;draw();
    if(current.coverage_candidate)el('point').value=current.coverage_candidate.system.slice(-1);
    el('case-select').value=caseId;
    const index=visible.indexOf(current);el('prev').disabled=index<=0;el('next').disabled=index<0||index>=visible.length-1;
    el('identity').textContent=label(current)+' · PENDING_REVIEW';
    el('tags').replaceChildren(...current.tags.map(tag=>{const span=document.createElement('span');span.className='tag';span.textContent=tag;return span;}));
    evidence();el('status').textContent='Loading full-resolution RGB…';
    const meta=q.images[current.image_id];
    try {
      const loaded=await new Promise((resolve,reject)=>{const im=new Image();im.onload=()=>resolve(im);im.onerror=()=>reject(Error('Source RGB unavailable'));im.src=meta.rgb_url;});
      if(token!==generation)return;
      if(loaded.naturalWidth!==meta.width||loaded.naturalHeight!==meta.height)throw Error('RGB dimensions differ from frozen source');
      image=loaded;fit(true);el('status').textContent=`RGB loaded ${meta.width}×${meta.height}. ${visible.length} filtered records. Read-only · no decisions saved.`;
      // Fragment links work with file:// and need no server or fetch.
      history.replaceState(null,'','#'+new URLSearchParams({case:current.case_id,point:el('point').value}));
    } catch(error) {if(token===generation)el('status').textContent='BLOCKED: '+error.message;}
  }
  function filter(preferred) {
    const search=el('search').value.toLowerCase().trim();
    visible=q.cases.filter(c=>(!el('type').value||c.case_type===el('type').value)&&(!el('tag').value||c.tags.includes(el('tag').value))&&(!el('class').value||c.class_name===el('class').value)&&(!search||(c.case_id+' '+label(c)).toLowerCase().includes(search)));
    el('case-select').replaceChildren(...visible.map(c=>{const o=document.createElement('option');o.value=c.case_id;o.textContent=label(c);return o;}));
    if(visible.length)show(visible.some(c=>c.case_id===preferred)?preferred:visible[0].case_id);
    else {generation++;current=null;image=null;view=null;draw();el('prev').disabled=el('next').disabled=true;el('identity').textContent='Không có case phù hợp';el('status').textContent='0 filtered records';el('tags').replaceChildren();el('evidence').replaceChildren();el('detail').textContent='';el('observation').textContent='';el('predictions').replaceChildren();}
  }
  function jump(id){el('type').value='';el('tag').value='';el('class').value='';el('search').value='';filter(id);}
  for(const [text,id] of [['image632','image:image632:no-structural-gt'],['image124 / ann21911','gt:image124:ann21911'],['image261 / ann21679','gt:image261:ann21679'],['image680 / ann21804','gt:image680:ann21804']]){const button=document.createElement('button');button.textContent=text;button.onclick=()=>jump(id);el('priorities').append(button);}
  for(const tag of [...new Set(q.cases.flatMap(c=>c.tags))].sort()){const option=document.createElement('option');option.textContent=tag;el('tag').append(option);}
  for(const id of ['type','tag','class'])el(id).onchange=()=>filter(current?.case_id);
  el('search').oninput=()=>filter(current?.case_id);
  el('case-select').onchange=()=>show(el('case-select').value);
  el('prev').onclick=()=>{const i=visible.indexOf(current);if(i>0)show(visible[i-1].case_id);};
  el('next').onclick=()=>{const i=visible.indexOf(current);if(i>=0&&i<visible.length-1)show(visible[i+1].case_id);};
  el('fit').onclick=()=>fit();el('focus').onclick=()=>fit(true);
  el('point').onchange=()=>{if(current){evidence();draw();history.replaceState(null,'','#'+new URLSearchParams({case:current.case_id,point:el('point').value}));}};
  for(const id of ['neighbors','gt-context'])el(id).onchange=draw;
  for(const canvas of canvases){let dragging=null;
    canvas.addEventListener('wheel',event=>{event.preventDefault();if(!view)return;const r=canvas.getBoundingClientRect();view=T.zoomAt(view,Math.exp(-event.deltaY*.0015),event.clientX-r.left,event.clientY-r.top);draw();},{passive:false});
    canvas.onpointerdown=event=>{if(!view)return;dragging=[event.clientX,event.clientY];canvas.setPointerCapture(event.pointerId);};
    canvas.onpointermove=event=>{if(!dragging||!view)return;view=T.pan(view,event.clientX-dragging[0],event.clientY-dragging[1]);dragging=[event.clientX,event.clientY];draw();};
    canvas.onpointerup=canvas.onpointercancel=()=>{dragging=null;};
  }
  window.addEventListener('resize',()=>fit(true));
  document.addEventListener('keydown',event=>{if(['INPUT','SELECT','TEXTAREA'].includes(event.target.tagName))return;if(event.key==='ArrowRight')el('next').click();if(event.key==='ArrowLeft')el('prev').click();});
  const s=q.summary;el('counts').textContent=`104 ảnh · 280 structural GT (B: 158 both miss / 33 FP32-only / 1 HEF-only / 88 both match) · 15 ảnh không có structural GT · 196 candidate records · ${s.case_count} review records. Các scope/tag chồng lấn, không cộng thành vật thể.`;
  el('provenance').textContent=pretty(q.provenance);
  for(const meta of Object.values(q.images)){const button=document.createElement('button'),thumb=document.createElement('img');thumb.src=`thumbnails/image${meta.image_id}.jpg`;thumb.loading='lazy';thumb.alt=`image${meta.image_id} published structural GT`;button.append(thumb,document.createTextNode(`image${meta.image_id} · ${meta.gt.length} structural GT`));button.onclick=()=>jump(q.cases.find(c=>c.image_id===meta.image_id).case_id);el('contact-sheet').append(button);}
  const params=new URLSearchParams(location.hash.slice(1));if(['A','B'].includes(params.get('point')))el('point').value=params.get('point');filter(params.get('case'));
})();
