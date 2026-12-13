/* Focused mode inside the existing reviewer. No labels or sample statuses are edited. */
(()=>{
  const query=new URLSearchParams(location.search);if(query.get('geometry')!=='1')return;
  const T=globalThis.WurGeometryReviewTools;
  document.body.classList.add('geometryFocus');
  const style=document.createElement('style');style.textContent=`
    body.geometryFocus{max-width:none;margin:12px;background:#111a24;color:#edf1f6;font-size:14px}
    .geometryFocus>header,.geometryFocus>section{display:none}
    #geometry-review a{color:#91d4ff}#geometry-review button,#geometry-review select,#geometry-review input{font:inherit;padding:5px;margin:3px}
    #geometry-review button{cursor:pointer}#geometry-review button:disabled{cursor:default;opacity:.5}
    #geometry-review h1{font-size:20px;margin:3px 0}#geometry-review h2{font-size:15px;margin:0}
    .geoBar{display:flex;align-items:center;gap:8px;flex-wrap:wrap}.geoPanels{display:grid;grid-template-columns:repeat(3,minmax(230px,1fr));gap:9px;margin:8px 0}
    .geoPane,.geoForm,.geoStats{border:1px solid #516274;border-radius:6px;padding:8px;background:#192533}
    .geoPane canvas{width:100%;height:clamp(210px,29vh,310px);background:#080e15;display:block;touch-action:none;max-width:none;cursor:grab}
    .geoPane canvas:active{cursor:grabbing}.geoPane p{font:12px monospace;min-height:30px;margin:4px 0;overflow-wrap:anywhere}
    .geoForm{display:grid;grid-template-columns:180px 180px minmax(210px,1fr) minmax(210px,1fr);gap:10px;margin:8px 0}
    #geometry-review textarea{box-sizing:border-box;height:58px;min-height:58px;width:100%;font:13px system-ui}
    #geometry-review label{display:block}#geometry-review .geoCheck{display:inline-flex;gap:5px;align-items:center}
    .geoStats table{width:100%;border-collapse:collapse;font-size:13px}.geoStats th,.geoStats td{padding:4px 9px;border-bottom:1px solid #394a5b;text-align:left}
    #geo-status{white-space:pre-wrap;overflow-wrap:anywhere;padding:6px;border-left:3px solid #65b2e5}
    #geo-case{max-width:65vw}#geo-history{font-size:12px;margin:5px 0}.geoWarning{color:#ffd38a}.geoMuted{color:#b5c3d3}
    @media(max-width:850px){.geoPanels{grid-template-columns:1fr}.geoForm{grid-template-columns:1fr 1fr}.geoPane canvas{height:290px}}
  `;document.head.append(style);
  const root=document.createElement('main');root.id='geometry-review';root.innerHTML=`
    <div class="geoBar"><h1>FOCUSED GEOMETRY REVIEW</h1><a href="annotation_review.html?wur=1">Standard reviewer</a><span class="geoWarning">Annotation/keypoint only · coverage UNCHANGED · READY_FOR_CUT=false</span></div>
    <div class="geoBar"><button id="geo-prev">← Previous</button><select id="geo-case" aria-label="Geometry case"></select><button id="geo-next">Next →</button><strong id="geo-identity"></strong></div>
    <div class="geoBar"><label>Target <select id="geo-point"></select></label><label>Source prediction <select id="geo-kind"><option value="e2e">Predicted ROI — end-to-end</option><option value="oracle">GT ROI oracle — control only</option></select></label>
    <label class="geoCheck"><input id="geo-neighbors" type="checkbox">Show neighboring instances</label><label class="geoCheck"><input id="geo-all-points" type="checkbox">All six points + skeleton</label><button id="geo-focus">Zoom to target point</button></div>
    <div class="geoPanels"><div class="geoPane" id="geo-source"><h2>Source image · GT + selected prediction</h2></div><div class="geoPane" id="geo-gt"><h2>GT ROI · GT + oracle prediction (control)</h2></div><div class="geoPane" id="geo-pred"><h2>Predicted ROI · GT + end-to-end prediction</h2></div></div>
    <div class="geoStats"><div><span style="color:#55ec99">● GT (circle)</span> · <span style="color:#ff80ed">× E2E prediction</span> · <span style="color:#77caff">× Oracle prediction</span> · <span style="color:#ffdb75">Residual line</span> · visibility is GT v, not model confidence</div><table><thead><tr><th>Point / index (1-based)</th><th>GT source (x,y)</th><th>GT visibility</th><th>E2E source (x,y) / confidence / error px</th><th>Oracle control (x,y) / confidence / error px</th></tr></thead><tbody id="geo-coordinates"></tbody></table><div id="geo-context" class="geoMuted"></div></div>
    <div class="geoForm"><label>Reviewer<input id="geo-reviewer" autocomplete="name" placeholder="Your identity"></label><label>Explicit verdict<select id="geo-verdict"><option value="">Choose…</option>${T.verdicts.map(v=>`<option>${v}</option>`).join('')}</select></label><label>Notes (required)<textarea id="geo-notes" placeholder="What is correct, incorrect, ambiguous or unclear?"></textarea></label><label>Evidence (required)<textarea id="geo-evidence" placeholder="Visible physical feature, view/zoom, ambiguity or evidence file reference"></textarea></label></div>
    <div class="geoBar"><label class="geoCheck"><input id="geo-attest" type="checkbox">I inspected the source and available GT ROI for this exact target.</label><button id="geo-save" disabled>Save versioned decision</button><button id="geo-export">Export decisions JSON</button><label>Import decisions <input id="geo-import" type="file" accept=".json,application/json"></label></div>
    <div id="geo-status" role="status">Loading frozen geometry evidence…</div><div id="geo-history"></div>
  `;document.body.append(root);
  const el=id=>document.getElementById('geo-'+id),status=message=>{el('status').textContent=message;};
  let manifest,cases,current,point,kind,index=0,records=[],storageKey,generation=0,loaded=false,pending=false;
  const drafts=new Map(),panes=[],uuid=()=>crypto.randomUUID(),iso=()=>new Date().toISOString();
  const number=n=>Number.isFinite(n)?n.toFixed(3):'UNKNOWN',xy=p=>p?p.map(number).join(', '):'N/A',fmt=i=>`${xy(i.prediction)} / ${Number.isFinite(i.confidence)?i.confidence.toPrecision(5):'UNKNOWN'} / ${number(i.error_px)}`;
  const target=()=>current?.case_id+'|'+point;
  function remember(){if(!current)return;drafts.set(target(),{verdict:el('verdict').value,notes:el('notes').value,evidence:el('evidence').value});}
  function restore(){const d=drafts.get(target())||{};el('verdict').value=d.verdict||'';el('notes').value=d.notes||'';el('evidence').value=d.evidence||'';el('attest').checked=false;}
  function history(){const matches=records.filter(r=>r.target.source_image_id===current.source_image_id&&r.target.source_annotation_id===current.source_annotation_id&&(point==='annotation'?r.target.scope==='annotation':r.target.keypoint_name===point));
    el('history').textContent=`${records.length} explicit geometry events in this browser. Current target: `+(matches.length?matches.map(r=>`${r.verdict} — ${r.reviewer} — ${r.reviewed_utc}`).join(' | '):'No human decision saved.');}
  function table(){if(!current)return;el('coordinates').replaceChildren();const names=point==='annotation'||el('all-points').checked?current.keypoint_names:[point];
    for(const name of names){const a=T.pointInfo(current,name,'e2e'),b=T.pointInfo(current,name,'oracle'),row=document.createElement('tr');
      for(const text of [`${name} / ${a.index+1}`,xy(a.gt),a.visibility===0?'0 — unlabelled':a.visibility===1?'1 — labelled, occluded':a.visibility===2?'2 — visible':'UNKNOWN',fmt(a),fmt(b)]){const td=document.createElement('td');td.textContent=text;row.append(td);}el('coordinates').append(row);}
    const region=current.predicted_region;el('context').textContent=`Validation only · ${current.audit_category} · ${current.source.source_filename} · `+(region?`E2E ROI ${region.roi_id||''}, status ${region.status}, association ${region.association_status||'see frozen evidence'}.`:'NO matched predicted ROI: Detect miss. Oracle is not an end-to-end result.')+' GT v0 has no evaluable coordinate/error; displayed predictions receive no correctness credit.';
  }
  class Pane{
    constructor(id,role){this.role=role;this.host=el(id);this.canvas=document.createElement('canvas');this.canvas.setAttribute('aria-label',role+' geometry viewport');this.host.append(this.canvas);
      this.info=document.createElement('p');this.host.append(this.info);const bar=document.createElement('div');this.host.append(bar);
      for(const [label,action] of [['−',()=>this.zoom(.8)],['+',()=>this.zoom(1.25)],['Fit view',()=>this.fit()],['Point zoom',()=>this.focus()]]){const b=document.createElement('button');b.textContent=label;b.onclick=action;bar.append(b);}
      this.canvas.addEventListener('wheel',e=>{e.preventDefault();const r=this.canvas.getBoundingClientRect();this.zoom(Math.exp(-e.deltaY*.002),e.clientX-r.left,e.clientY-r.top);},{passive:false});
      this.canvas.addEventListener('pointerdown',e=>{this.drag=[e.clientX,e.clientY];this.canvas.setPointerCapture(e.pointerId);});
      this.canvas.addEventListener('pointermove',e=>{if(!this.drag||!this.view)return;this.view=T.pan(this.view,e.clientX-this.drag[0],e.clientY-this.drag[1]);this.drag=[e.clientX,e.clientY];this.draw();});
      for(const event of ['pointerup','pointercancel'])this.canvas.addEventListener(event,()=>{this.drag=null;});
      new ResizeObserver(()=>{if(this.image)this.draw();}).observe(this.canvas);
    }
    size(){return [this.canvas.clientWidth||400,this.canvas.clientHeight||310];}
    fit(){const [w,h]=this.size();this.view=T.fit(this.bounds||[0,0,1,1],w,h);this.draw();}
    focus(){if(!this.image)return;const info=T.pointInfo(current,point,this.role==='gt'?'oracle':this.role==='pred'?'e2e':kind),p=info.gt||info.prediction;
      if(!p){this.fit();return;}const [w,h]=this.size();this.view=T.fit([p[0]-42,p[1]-42,p[0]+42,p[1]+42],w,h);this.draw();}
    zoom(factor,x,y){if(!this.view)return;const [w,h]=this.size();this.view=T.zoomAt(this.view,factor,x??w/2,y??h/2);this.draw();}
    draw(){const canvas=this.canvas,ctx=canvas.getContext('2d'),[w,h]=this.size(),dpr=devicePixelRatio||1;canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr);ctx.setTransform(dpr,0,0,dpr,0,0);ctx.fillStyle='#080e15';ctx.fillRect(0,0,w,h);
      if(!this.image||!this.view){ctx.fillStyle='#ffd38a';ctx.font='14px system-ui';ctx.fillText(this.message||'Loading…',12,40);return;}
      const v=this.view,s=v.scale,origin=this.origin||[0,0],bounds=this.bounds;
      ctx.save();ctx.translate(v.tx,v.ty);ctx.scale(s,s);ctx.beginPath();ctx.rect(bounds[0],bounds[1],bounds[2]-bounds[0],bounds[3]-bounds[1]);ctx.clip();ctx.drawImage(this.image,origin[0],origin[1]);
      const rect=(b,color,width=1.5,dash=[])=>{ctx.strokeStyle=color;ctx.lineWidth=width/s;ctx.setLineDash(dash.map(x=>x/s));ctx.strokeRect(b[0],b[1],b[2]-b[0],b[3]-b[1]);ctx.setLineDash([]);};
      const anns=T.annotations(current,el('neighbors').checked),ann=current.gt_annotation;
      for(const a of anns){const [x,y,bw,bh]=a.bbox;rect([x,y,x+bw,y+bh],a===ann?'#55ec99':'#a6b1be',a===ann?2:1,a===ann?[]:[5,4]);}
      this.canvas.dataset.annotationCount=String(anns.length);
      const predictionKind=this.role==='gt'?'oracle':this.role==='pred'?'e2e':kind,region=predictionKind==='oracle'?current.oracle_region:current.predicted_region;
      if(region){rect(region.bbox_xyxy_source_px,'#ffa9ef',1.3,[5,4]);if(region.transform)rect(region.transform.crop_xyxy_px,'#ffdb75',1,[2,4]);}
      const indices=point==='annotation'||el('all-points').checked?current.keypoint_names.map((_,i)=>i):[current.keypoint_names.indexOf(point)];
      const infos=current.keypoint_names.map(name=>T.pointInfo(current,name,predictionKind));
      if(point==='annotation'||el('all-points').checked){for(const [a,b] of current.skeleton){for(const key of ['gt','prediction']){const p=infos[a-1][key],q=infos[b-1][key];if(p&&q){ctx.strokeStyle=key==='gt'?'#55ec99':predictionKind==='oracle'?'#77caff':'#ff80ed';ctx.lineWidth=1.5/s;ctx.beginPath();ctx.moveTo(...p);ctx.lineTo(...q);ctx.stroke();}}}}
      for(const i of indices){const info=infos[i],gt=info.gt,pred=info.prediction,color=predictionKind==='oracle'?'#77caff':'#ff80ed';
        if(gt&&pred){ctx.strokeStyle='#ffdb75';ctx.lineWidth=1/s;ctx.beginPath();ctx.moveTo(...gt);ctx.lineTo(...pred);ctx.stroke();}
        if(gt){ctx.strokeStyle='#55ec99';ctx.fillStyle='#102519';ctx.lineWidth=2.5/s;ctx.beginPath();ctx.arc(...gt,5/s,0,Math.PI*2);ctx.fill();ctx.stroke();}
        if(pred){ctx.strokeStyle=color;ctx.lineWidth=2.5/s;ctx.beginPath();ctx.moveTo(pred[0]-5/s,pred[1]-5/s);ctx.lineTo(pred[0]+5/s,pred[1]+5/s);ctx.moveTo(pred[0]+5/s,pred[1]-5/s);ctx.lineTo(pred[0]-5/s,pred[1]+5/s);ctx.stroke();}
        const p=gt||pred;if(p){ctx.font=`${12/s}px system-ui`;ctx.lineWidth=3/s;ctx.strokeStyle='#080e15';ctx.strokeText(info.name,p[0]+7/s,p[1]-7/s);ctx.fillStyle='#fff';ctx.fillText(info.name,p[0]+7/s,p[1]-7/s);}}
      ctx.restore();this.info.textContent=`${this.label} · source bounds [${bounds.join(', ')}] · zoom ${s.toFixed(2)}× · wheel to zoom, drag to pan`;
      canvas.dataset.scale=String(s);canvas.dataset.tx=String(v.tx);canvas.dataset.ty=String(v.ty);
    }
  }
  panes.push(new Pane('source','source'),new Pane('gt','gt'),new Pane('pred','pred'));
  const loadImage=url=>new Promise((resolve,reject)=>{const image=new Image();image.onload=()=>resolve(image);image.onerror=()=>reject(Error('Image load failed: '+url));image.src=url;});
  // Separate name from window.history to avoid colliding with target history rendering.
  function link(){const q=new URLSearchParams({wur:'1',geometry:'1',...(query.get('priority')==='1'?{priority:'1'}:{}),case:current.case_id,image_id:String(current.source_image_id),annotation_id:String(current.source_annotation_id??'none'),task:current.task,keypoint:point});window.history.replaceState(null,'',location.pathname+'?'+q);}
  async function show(nextIndex,keypoint){remember();index=nextIndex;current=cases[index];point=keypoint||current.default_keypoint;kind=current.default_prediction_kind;generation++;const token=generation;loaded=false;el('save').disabled=true;
    el('case').value=current.case_id;el('identity').textContent=`image${current.source_image_id} / ann${current.source_annotation_id??'NONE'} / ${current.task} (${index+1}/${cases.length})`;
    el('point').replaceChildren();for(const name of [...current.keypoint_names,'annotation']){const opt=document.createElement('option');opt.value=name;opt.textContent=name==='annotation'?'Whole target annotation (not image)':name;el('point').append(opt);}el('point').value=point;el('kind').value=kind;el('neighbors').checked=false;
    el('prev').disabled=index===0;el('next').disabled=index===cases.length-1;restore();table();history();link();status('Loading source and native ROI evidence…');
    for(const p of panes){p.image=null;p.message='Loading…';p.draw();}
    try{const [source,gt]=await Promise.all([loadImage(current.source.url),current.gt_roi?loadImage(current.gt_roi.url):Promise.resolve(null)]);if(token!==generation)return;
      if(source.naturalWidth!==current.source.width||source.naturalHeight!==current.source.height)throw Error('Source image dimensions differ from frozen evidence');
      const crop=current.gt_roi?.crop_xyxy_px;if(gt&&(gt.naturalWidth!==crop[2]-crop[0]||gt.naturalHeight!==crop[3]-crop[1]))throw Error('GT ROI dimensions differ from crop transform');
      const sourcePane=panes[0];Object.assign(sourcePane,{image:source,origin:[0,0],bounds:[0,0,current.source.width,current.source.height],label:'SOURCE RGB'});sourcePane.fit();
      if(current.gt_annotation){const [x,y,w,h]=current.gt_annotation.bbox;sourcePane.view=T.fit([Math.max(0,x-50),Math.max(0,y-50),Math.min(current.source.width,x+w+50),Math.min(current.source.height,y+h+50)],...sourcePane.size());sourcePane.draw();}
      if(gt){Object.assign(panes[1],{image:gt,origin:crop.slice(0,2),bounds:crop,label:'NATIVE GT ROI · ORACLE ONLY'});panes[1].fit();}else{panes[1].message='No prepared GT ROI for this annotation';panes[1].draw();}
      const predCrop=current.predicted_region?.transform?.crop_xyxy_px;if(predCrop){Object.assign(panes[2],{image:source,origin:[0,0],bounds:predCrop,label:'PREDICTED CROP · E2E'});panes[2].fit();}else{panes[2].message='NO predicted ROI — Detect miss';panes[2].info.textContent='UNKNOWN: Pose had no matched E2E ROI. GT ROI is not substituted.';panes[2].draw();}
      loaded=true;el('save').disabled=current.source_annotation_id===null||pending;status(current.source_annotation_id===null?'Prediction has no matched GT annotation: inspect only; GT verdict disabled.':'Evidence loaded. Choose a verdict, add notes/evidence and explicitly attest before saving. No image/coverage status will change.');
    }catch(error){if(token===generation){status('BLOCKED: '+error.message);loaded=false;el('save').disabled=true;}}
  }
  el('prev').onclick=()=>{if(index>0)show(index-1);};el('next').onclick=()=>{if(cases&&index<cases.length-1)show(index+1);};el('case').onchange=()=>{if(cases)show(cases.findIndex(c=>c.case_id===el('case').value));};
  el('point').onchange=()=>{if(!current)return;remember();point=el('point').value;restore();table();panes.forEach(p=>p.draw());history();link();};
  el('kind').onchange=()=>{kind=el('kind').value;el('attest').checked=false;panes[0].draw();};
  el('neighbors').onchange=()=>panes.forEach(p=>p.draw());el('all-points').onchange=()=>{table();panes.forEach(p=>p.draw());};el('focus').onclick=()=>panes.forEach(p=>p.focus());
  function persist(){localStorage.setItem(storageKey,JSON.stringify(T.envelope(records,manifest,uuid(),iso())));}
  function download(value){const a=document.createElement('a'),url=URL.createObjectURL(new Blob([JSON.stringify(value,null,2)+'\n'],{type:'application/json'}));a.href=url;a.download=`wur-geometry-reviews-v1-${value.export_id}.json`;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}
  el('save').onclick=async()=>{if(!loaded||pending)return;try{const record=T.makeDecision(current,point,kind,{review_id:uuid(),reviewed_utc:iso(),verdict:el('verdict').value,reviewer:el('reviewer').value,notes:el('notes').value,evidence:el('evidence').value,attested:el('attest').checked,observed_views:['source',...(current.gt_roi?['gt_roi']:[]),...(current.predicted_region?.transform?['predicted_roi']:[])],viewports:Object.fromEntries(panes.filter(p=>p.image).map(p=>[p.role,{...p.view}]))},manifest);
      const payload=T.envelope([record],manifest,uuid(),iso());pending=true;el('save').disabled=true;
      const response=await fetch('/api/wur-geometry-reviews',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
      if(!response.headers.get('Content-Type')?.includes('application/json'))throw Error('This server has no geometry-save API. Open the updated reviewer server (port 8787), or export decisions after saving there.');
      const receipt=await response.json();if(!response.ok)throw Error(receipt.error||'Server rejected review');
      records=T.merge(records,payload,manifest);let localWarning='';try{persist();}catch(error){localWarning='\nBrowser storage unavailable; use Export decisions JSON. Disk save above succeeded.';}history();el('attest').checked=false;status(`SAVED separate versioned file: ${receipt.path}\nSHA256 ${receipt.sha256}\nNo source labels, sample approval or coverage changed.${localWarning}`);
    }catch(error){status('Not saved: '+error.message);}finally{pending=false;el('save').disabled=!loaded||current.source_annotation_id===null;}};
  el('export').onclick=()=>{try{if(!records.length)throw Error('No explicit geometry decisions to export');download(T.envelope(records,manifest,uuid(),iso()));status('Exported geometry decisions only. Sample review and coverage remain UNCHANGED.');}catch(error){status(error.message);}};
  el('import').onchange=async e=>{const file=e.target.files[0];if(!file)return;try{const merged=T.merge(records,JSON.parse(await file.text()),manifest);records=merged;persist();history();status(`Imported validated geometry event history (${records.length} events). No sample/coverage approval.`);}catch(error){status('Import rejected: '+error.message);}finally{e.target.value='';}};
  fetch('../reviews/wur_geometry_focus_v1/manifest.json').then(r=>{if(!r.ok)throw Error('Focused metadata unavailable');return r.json();}).then(value=>{
    manifest=value;const resolved=T.resolve(manifest,query);cases=resolved.cases;storageKey='wur-geometry-v1-'+manifest.bundle_fingerprint;
    const saved=localStorage.getItem(storageKey);if(saved)records=T.merge([],JSON.parse(saved),manifest);
    for(const c of cases){const opt=document.createElement('option');opt.value=c.case_id;opt.textContent=`image${c.source_image_id} / ann${c.source_annotation_id??'NONE'} · ${c.task} · ${c.audit_category}`;el('case').append(opt);}return show(resolved.index,resolved.keypoint);
  }).catch(error=>status('BLOCKED: '+error.message));
})();
