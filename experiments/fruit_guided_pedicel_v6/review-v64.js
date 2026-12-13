/* Extensions for the existing offline review workbench. */
let fragments = new Set(), promptTool = "", corner = null, promptBox64 = null;
let pointPrompts = [], suggestions64 = [], promptSerial = 0, cutStart=null;
const say64 = s => $("v64status").textContent = s;
function clearPrompt64() {
  promptSerial++;
  promptBox64=null; promptTool=""; corner=null; pointPrompts=[]; suggestions64=[];
  $("hint").replaceChildren();
}
function resetRefinement() {
  fragments.clear(); clearPrompt64(); cutStart=null; $("fragmentGroup").replaceChildren(); say64("");
  $("blind64").disabled=independentIDs.has(item()?.id);
  $("blind64").checked=$("blind64").disabled || ["img-00321","img-00363"].includes(item()?.id);
}
function fragmentCheckbox(obj) {
  const input=create("input"); input.type="checkbox"; input.checked=fragments.has(obj.id);
  input.setAttribute("aria-label","Mảnh "+obj.id);
  input.onchange=()=>input.checked ? fragments.add(obj.id) : fragments.delete(obj.id);
  return input;
}
function instanceEdit(split, splitParts=null) {
  if (!requireReviewer() || pending.length || traceDrag) return;
  const row=item(), before=snapshot(row);
  const members=row.objects.filter(o=>fragments.has(o.id));
  const target=row.objects.find(o=>o.id===selected);
  let removed, added;
  const makeID=()=>"i-"+crypto.randomUUID();
  if (split) {
    if (!target || (!splitParts && !target.parts)) return say64("Chọn một instance nhiều mảnh trong danh sách.");
    removed=[target];
    added=(splitParts || target.parts).map((points,i)=>({id:makeID(),label:target.label,points,
      parent_id:target.id,source_part_id:target.part_ids?.[i],provenance:"HUMAN_EDITED"}));
  } else {
    if (members.length<2 || new Set(members.map(o=>o.label)).size!==1) return say64("Chọn ít nhất hai mảnh cùng lớp.");
    removed=members;
    added=[{id:makeID(),label:members[0].label,parts:members.flatMap(outlines),
      part_ids:members.flatMap(o=>o.part_ids || outlines(o).map(()=>o.id)),provenance:"HUMAN_EDITED"}];
  }
  const ids=new Set(removed.map(o=>o.id)), touches=l=>["fruit","calyx","pedicel"].some(k=>ids.has(l[k]));
  const links=row.links.filter(touches);
  row.links=row.links.filter(l=>!touches(l));
  if (links.length) (row.superseded_links ||= []).push(...structuredClone(links));
  // A single relation can be remapped for explicit re-confirmation.
  if (!split && links.length===1) {
    const draft={...links[0],status:"PENDING"};
    for (const k of ["fruit","calyx","pedicel"]) if (ids.has(draft[k])) draft[k]=added[0].id;
    delete draft.verified_by; delete draft.verified_at; delete draft.proposal;
    row.links.push(draft);
  }
  row.objects=row.objects.filter(o=>!ids.has(o.id)).concat(added);
  (row.instance_history ||= []).push({action:split?"SPLIT":"MERGE", reviewer:row.reviewer,at:new Date().toISOString(),
    old_objects:structuredClone(removed),new_ids:added.map(o=>o.id),old_links:structuredClone(links)});
  fragments.clear(); $("fragmentGroup").replaceChildren(); selected=added[0].id;
  changed(before,split?"SPLIT_INSTANCE":"MERGE_INSTANCE",["reviewed","polygons_reviewed","links_verified"]);
  refreshRow(); say64("Đã lưu các mảnh và lịch sử liên kết. Kiểm tra liên kết của instance mới.");
}
function appendAnatomy(line,row,link) {
  const details=create("details"); details.append(create("summary","Giải phẫu 2D · "+(link.association_status || link.status || "Chưa xác nhận")));
  const fields=[
    ["attachment_visibility","Tiếp giáp",{unknown:"Chưa rõ",visible:"Thấy rõ",occluded:"Bị che"}],
    ["pedicel_completeness","Cuống",{unknown:"Chưa rõ",complete:"Thấy trọn",partial:"Thấy một phần",out_of_frame:"Vượt biên",occluded:"Che tại chỗ nối",competing:"Nhiều ứng viên",not_visible:"Không thấy",visible_unannotated:"Thấy nhưng thiếu nhãn"}],
    ["skeleton_validity","Skeleton",{UNVERIFIED:"Chưa kiểm",partial:"Một phần",valid_2d:"Đã kiểm 2D",invalid:"Sai"}]
  ];
  for (const [key,caption,values] of fields) {
    const label=create("label",caption+" "), select=create("select"); options(select,Object.entries(values));
    select.value=link[key] || Object.keys(values)[0]; label.append(select); details.append(label);
    select.onchange=()=>{
      if (!requireReviewer()) return refreshRow();
      const before=snapshot(row); replaceLink(row,link,{...link,[key]:select.value,cut_geometry_validity:"UNVERIFIED"});
      changed(before,"REVIEW_"+key.toUpperCase(),["reviewed","links_verified"]); refreshRow();
    };
  }
  details.append(create("small","Hình học điểm cắt · Chưa xác minh"));
  const confirm=create("button","Xác nhận liên kết này");
  confirm.onclick=()=>{
    if (!requireReviewer()) return;
    if (!link.visibility || link.visibility==="ambiguous" || (link.visibility==="visible" && (!link.calyx || !link.pedicel)))
      return say64("Chọn trạng thái và các phần nhìn thấy trước.");
    const before=snapshot(row);
    replaceLink(row,link,markLink({...link,association_status:link.visibility==="visible"?"CONFIRMED_2D":"NO_CONFIRMED_PEDICEL",
      cut_geometry_validity:"UNVERIFIED"}));
    changed(before,"CONFIRM_ASSOCIATION_2D",["reviewed","links_verified"]);refreshRow();
  };
  const reject=create("button","Bỏ gán liên kết này");
  reject.onclick=()=>{if (!requireReviewer())return;const before=snapshot(row);replaceLink(row,link,null);
    changed(before,"REJECT_CURRENT_LINK",["reviewed","links_verified"]);refreshRow();};
  details.append(confirm,reject);line.append(details);
}
function capturePrompt(x,y) {
  if (promptTool==="split") {
    const row=item(), obj=row.objects.find(o=>o.id===selected);
    if (!obj?.points) {promptTool="";return true;}
    const dist=obj.points.map(([u,v])=>Math.hypot(x-u,y-v));
    const near=Math.min(...dist);
    if (near>15*canvas.width/canvas.clientWidth) {say64("Bấm gần một đỉnh của polygon.");return true;}
    const idx=dist.indexOf(near);
    if (cutStart===null) {cutStart=idx;say64("Chọn đỉnh thứ hai.");return true;}
    const before=JSON.stringify(row),indices=[cutStart,idx];cutStart=null;promptTool="";
    getJSON("/v64-check/"+row.id,{method:"POST",headers:{"Content-Type":"application/json"},
      body:JSON.stringify({...row,object_id:obj.id,split_vertices:indices})}).then(result=>{
        if (row===item() && obj.id===selected && JSON.stringify(row)===before) instanceEdit(true,result.parts);
      }).catch(e=>say64(e.message));
    return true;
  }
  if (!promptTool || blindReview()) return false;
  const p=[Math.min(canvas.width-1,Math.round(x)),Math.min(canvas.height-1,Math.round(y))];
  promptSerial++; suggestions64=suggestions64.filter(v=>v.method!=="sam2.1_t");
  if (promptTool==="box") {
    if (!corner) corner=p;
    else {
      promptBox64=[Math.min(corner[0],p[0]),Math.min(corner[1],p[1]),Math.max(corner[0],p[0])+1,Math.max(corner[1],p[1])+1];
      corner=null;promptTool="";
    }
  } else pointPrompts.push({p,label:promptTool==="positive"?1:0});
  draw();return true;
}
function drawRefinement(layer,ratio) {
  if (blindReview()) return;
  ctx.save();
  for (const record of suggestions64.filter(p=>p.method===layer)) {
    ctx.beginPath();
    for (const ring of [...record.polygons,...record.holes]) {
      ring.forEach(([x,y],i)=>i?ctx.lineTo(x,y):ctx.moveTo(x,y));ctx.closePath();
    }
    ctx.fillStyle="#b480fa55";ctx.strokeStyle="#dbabff";ctx.lineWidth=ratio*2;ctx.fill("evenodd");ctx.stroke();
  }
  if (promptBox64) {
    const [x,y,u,v]=promptBox64;ctx.strokeStyle="#77dbff";ctx.lineWidth=2*ratio;ctx.strokeRect(x,y,u-x,v-y);
  }
  for (const point of [...pointPrompts,...(corner?[{p:corner,label:1}]:[])]) {
    ctx.beginPath();ctx.fillStyle=point.label?"#4cfc74":"#ff5460";ctx.arc(...point.p,4*ratio,0,2*Math.PI);ctx.fill();
  }
  ctx.restore();
}
async function runAssist(mode) {
  if (!bitmap || blindReview() || !promptBox64) return say64("Chọn vùng trên ảnh development trước.");
  const row=item(), serial=++promptSerial;
  say64("Đang suy luận trên vùng đã chọn…"); promptTool="";
  try {
    const reply=await getJSON("/v64-assist/"+row.id,{method:"POST",headers:{"Content-Type":"application/json"},
      body:JSON.stringify({mode,image_sha256:row.image_sha256,box:promptBox64,points:pointPrompts.map(o=>o.p),labels:pointPrompts.map(o=>o.label)})});
    if (serial!==promptSerial || row!==item() || reply.id!==row.id || reply.image_sha256!==row.image_sha256) return;
    if (mode==="models") {
      suggestions64=reply.proposals;
      options($("hint"),suggestions64.map((p,i)=>[String(i),p.method+" · "+names[p.class_name]+" · "+p.source_id]));
      $("maskLayer").value="a_full";
    } else {
      suggestions64=suggestions64.filter(p=>p.method!=="sam2.1_t").concat(reply.proposals);$("maskLayer").value="sam2.1_t";
    }
    say64(reply.proposals.length+" đề xuất hình học. Chọn lớp theo ảnh gốc.");draw();
  } catch(e) { if (serial===promptSerial) say64(e.message); }
}
if (v64) {
  document.title=$("v64entry").textContent="Duyệt nhãn TOTET V6.4";
  document.querySelector("h1").textContent=document.title; $("v64entry").hidden=true; $("v64panel").hidden=false;
  for (const [v,t] of [["fragment","Quả chia mảnh"],["crossing","Cuống giao nhau"]]) $("filter").add(new Option(t,v));
  for (const [v,t] of [["rgb","Ảnh gốc"],["a_full","A Full"],["a_roi","A ROI"],["sam2.1_t","SAM theo prompt"]]) $("maskLayer").add(new Option(t,v));
  $("blind64").onchange=()=>{clearPrompt64();$("maskLayer").value="edited";renderReviewDetails();draw();};
  $("coverageCheck").onchange=()=>{
    const row=item();
    if (!requireReviewer() || !geometryOK(row)) { $("coverageCheck").checked=Boolean(row.coverage_rechecked_by);return say64("Chấp nhận các polygon đã đối chiếu trước."); }
    const before=snapshot(row);row.coverage_rechecked_by=$("coverageCheck").checked?row.reviewer:null;
    changed(before,"RECHECK_LABEL_COVERAGE",["reviewed"]);refreshRow();
  };
  $("divideRing").onclick=()=>{
    if (!requireReviewer() || !item().objects.find(o=>o.id===selected)?.points) return say64("Chọn polygon đơn trước.");
    $("maskLayer").value="edited";$("tool").value="vertex";promptTool="split";cutStart=null;draw();say64("Bấm hai đỉnh trên biên để tách instance.");
  };
  $("findFragments").onclick=async()=>{
    if (!bitmap || blindReview()) return say64("Chỉ gợi ý trên ảnh development.");
    const row=item(), shapes=JSON.stringify(geometry(row));
    try {
      const result=await getJSON("/v64-assist/"+row.id,{method:"POST",headers:{"Content-Type":"application/json"},
        body:JSON.stringify({mode:"fragments",image_sha256:row.image_sha256,objects:geometry(row)})});
      if (row!==item() || JSON.stringify(geometry(row))!==shapes) return;
      options($("fragmentGroup"),result.groups.map(ids=>[JSON.stringify(ids),ids.join(" + ")]));
      if (result.groups.length) $("fragmentGroup").onchange();
      say64(result.groups.length+" nhóm cùng chạm đài. Kiểm tra trước khi gộp.");
    } catch(e){say64(e.message);}
  };
  $("fragmentGroup").onchange=()=>{fragments=new Set(JSON.parse($("fragmentGroup").value || "[]"));renderLists();};
  $("combine").onclick=()=>instanceEdit(false);$("separate").onclick=()=>instanceEdit(true);
  for (const [id,tool] of [["promptBox","box"],["promptPos","positive"],["promptNeg","negative"]]) $(id).onclick=()=>{
    if (blindReview()) return say64("Ảnh thuộc cohort độc lập.");
    promptTool=tool; corner=null; say64(tool==="box"?"Bấm hai góc của vùng cần xem.":"Bấm điểm trên ảnh rồi chạy SAM.");
  };
  $("partBox").onclick=()=>{
    const obj=item().objects.find(o=>o.id===selected);
    if (!obj || blindReview()) return say64("Chọn polygon quả hoặc đài làm mốc.");
    const pts=outlines(obj).flat(), xs=pts.map(p=>p[0]),ys=pts.map(p=>p[1]);
    const a=Math.min(...xs),b=Math.min(...ys),c=Math.max(...xs),d=Math.max(...ys),pad=.35*Math.max(c-a,d-b);
    clearPrompt64();promptBox64=[Math.max(0,Math.floor(a-pad)),Math.max(0,Math.floor(b-pad)),
      Math.min(canvas.width,Math.ceil(c+pad)),Math.min(canvas.height,Math.ceil(d+pad))];draw();
  };
  $("attachBox").onclick=async()=>{
    if (!bitmap || !selected || blindReview()) return say64("Chọn một quả hoặc đài ngoài cohort độc lập.");
    const row=item(), anchor=selected, serial=++promptSerial;
    try{
      const reply=await getJSON("/v64-assist/"+row.id,{method:"POST",headers:{"Content-Type":"application/json"},
        body:JSON.stringify({mode:"attachment",anchor,image_sha256:row.image_sha256,objects:geometry(row)})});
      if(row!==item() || serial!==promptSerial || anchor!==selected) return;
      clearPrompt64();promptBox64=reply.box;draw();say64("Tiếp giáp quan sát "+reply.observed_pair.join(" · ")+". Chọn điểm để hướng dẫn SAM.");
    }catch(e){if(row===item())say64(e.message);}
  };
  $("modelHints").onclick=()=>runAssist("models");$("sam").onclick=()=>runAssist("sam");
  $("hint").onchange=()=>{const hint=suggestions64[Number($("hint").value)];if (hint) {$("maskLayer").value=hint.method;draw();}};
  $("useHint").onclick=()=>{
    const hint=suggestions64[Number($("hint").value)]; if (!hint?.bbox || blindReview()) return;
    const [x,y,w,h]=hint.bbox;promptSerial++;promptBox64=[x,y,x+w,y+h];pointPrompts=[];suggestions64=suggestions64.filter(p=>p.method!=="sam2.1_t");
    $("maskLayer").value=hint.method; draw();
  };
  $("resetPrompt").onclick=()=>{clearPrompt64();draw();};
  $("adopt").onclick=()=>{
    if (!requireReviewer() || blindReview()) return;
    const rec=suggestions64.find(p=>p.method==="sam2.1_t");
    if (!rec?.exact_pixels || rec.holes.length || !rec.polygons.length) return say64("Mask có lỗ, mất pixel hoặc chưa có đề xuất phù hợp. Khoanh lại vùng.");
    const row=item(),before=snapshot(row);
    const obj={id:"sam-"+crypto.randomUUID(),label:$("label").value,provenance:"AUTO_ASSISTED",
      proposal:{method:rec.method,checkpoint_sha256:rec.checkpoint_sha256,prompt:rec.prompt,image_sha256:row.image_sha256},review_decision:"pending"};
    if (rec.polygons.length===1) obj.points=rec.polygons[0];else obj.parts=rec.polygons;
    row.objects.push(obj);selected=obj.id;clearPrompt64();$("maskLayer").value="edited";
    changed(before,"ADD_SAM_DRAFT",["polygons_reviewed","links_verified","reviewed"]);refreshRow();
  };
  document.addEventListener("keydown",e=>{
    if (e.key.toLowerCase()==="a" && !e.ctrlKey && !e.altKey && !e.metaKey && !e.target.matches("input,select,textarea") && !blindReview()) {
      if ($("proposalSeen").checked) $("acceptProposals").click();
    }
  });
}

