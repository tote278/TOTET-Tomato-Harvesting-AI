"use strict";
const $ = id => document.getElementById(id);
const canvas = $("image"), ctx = canvas.getContext("2d");
const labels = {laboro:"Laboro", v6_seg:"V6 Segmentation",trace:"Pedicel skeleton",v6_pose:"V6 Pose",wur_detect:"WUR Detect"};
const colors = {l_fully_ripened:"#ff5454",l_half_ripened:"#ffbd53",l_green:"#82d299"};
let catalog, report, rgb, depth, segTiles = [], epoch = 0, activeRoles = [], cropRect, requested = null;
let activeCheckpoints = [], comparisonTiles = {}, focusedModel = null;
let episode = null, episodeBusy = false, episodeTimer = 0, scheduledRequest = null;
let adaptive = null, adaptiveTiles = {}, adaptiveBusy = false;
const cases = new Map(), layers = {}, models = {}, checkpoints = {}, viewReports = new Map();
function status(text) { $("status").textContent = text; }
function checkbox(container, title, value) {
  const input = document.createElement("input"), label = document.createElement("label");
  input.type="checkbox"; input.checked=value; label.append(input,document.createTextNode(title)); $(container).append(label);
  return input;
}
for (const [key,label] of Object.entries(labels)) {
  layers[key] = checkbox("layers",label,true); layers[key].onchange = draw;
  if (key !== "trace") models[key] = checkbox("models",label,key === "laboro");
}
models.v6_pose.disabled = true;
function makeImage(url) {
  const im = new Image(); im.src=url; return im.decode().then(() => im);
}
async function json(url, options) {
  const res = await fetch(url,options), body = await res.json();
  if (!res.ok) throw Error(body.error || res.statusText);
  return body;
}
function asset(action, r=report) {
  return "/frame/"+encodeURIComponent(r.frame_id)+"/"+action+"?hash="+r.source_sha256;
}
function clearResults() {
  report = null; rgb = depth = null; segTiles = []; comparisonTiles = {};
  clearAdaptive();
  $("comparison").hidden=true; $("comparisonGrid").replaceChildren();
  canvas.width=1; canvas.height=1; $("detail").replaceChildren(); $("targetInfo").textContent="";
  $("pixel").textContent=""; $("target").replaceChildren(); controls();
}
function controls() {
  $("lock").disabled = !report || !!requested || !$("target").value || episodeBusy;
  $("target").disabled = !report || !!report.target || episodeBusy;
  $("release").disabled = !requested || episodeBusy;
  $("crop").disabled = !report?.roi;
  $("savePng").disabled = $("saveJson").disabled = !report || !rgb;
  $("run").disabled = !report || episodeBusy || !!(requested && episode?.request_id);
  $("prev").disabled = !catalog || $("frameList").selectedIndex<=0 || !!requested;
  $("next").disabled = !catalog || $("frameList").selectedIndex>=catalog.images.length-1 || !!requested;
  $("frameList").disabled = !!requested;
  $("adaptiveControls").hidden = !$("adaptiveMode").checked;
  $("runAdaptive").disabled = !requested || !report?.target || !episode || adaptiveBusy || episodeBusy ||
    episode.stage==="STOP" || episode.stage==="MANUAL_REMOVAL_RECORDED";
  const candidate=!!(requested && report && !report.target && report.frame_id!==episode?.view_history[0].frame_id);
  $("episodePanel").hidden = !episode;
  $("observationPicker").hidden = !requested;
  $("observationForm").hidden = !candidate;
  $("openObservation").disabled = episodeBusy || !$("observationFrame").value || episode?.stage==="STOP";
  $("uploadObservation").disabled = episodeBusy;
  $("returnAnchor").disabled = episodeBusy || report?.frame_id===episode?.view_history[0].frame_id;
  const formReady=$("observationKind").value && ($("identity").value!=="REVIEWED_SAME_FRUIT" ||
    ($("target").value && $("identityReviewer").value.trim() && $("identityNote").value.trim()));
  $("requestView").disabled = !candidate || !formReady || episodeBusy || !!episode?.request_id || episode?.stage==="STOP";
  $("recordView").disabled = !candidate || !formReady || !episode?.request_id || episodeBusy;
  for (const id of ["observationKind","identity","identityReviewer","identityNote","observationModel"])
    $(id).disabled = episodeBusy;
  $("manualRemoval").hidden = !requested;
  $("rescan").disabled = !requested || episodeBusy || !$("removalConfirmed").checked ||
    !$("removalReviewer").value.trim() || !$("removalNote").value.trim() || !$("rescanFrame").value;
}
function clearAdaptive() {
  adaptive = null; adaptiveTiles = {};
  $("adaptiveModel").replaceChildren();
  $("adaptiveSummary").textContent = "";
  $("adaptiveHistory").replaceChildren();
}
function summarizeAdaptive() {
  if (!adaptive) return;
  const row=adaptive.history.findLast(step=>step.model===$("adaptiveModel").value);
  const detail=[adaptive.outcome.status, ...adaptive.outcome.reason_codes,
    adaptive.elapsed_ms.toFixed(1)+" ms", adaptive.expansions+" lần mở ROI", "Crop kỹ thuật số"];
  if (row) detail.push("Cùng mask · V6.2 "+row.legacy.status+" / V6.3 "+row.trace.status,
    ...row.trace.reason_codes, row.trace.contacts.length+" cặp đài–cuống");
  if (adaptive.deadline_exceeded) detail.push("Vượt ngân sách thời gian");
  $("adaptiveSummary").textContent=detail.join(" · ");
}
function detail(key,val) {
  const term=document.createElement("dt"), value=document.createElement("dd");
  term.textContent=key; value.textContent=val; $("detail").append(term,value);
}
function remember(frameId,reason) {
  const k=frameId+" "+reason;
  if (cases.has(k)) return;
  cases.set(k,true); $("noIssues").hidden=true;
  const button=document.createElement("button"); button.textContent=frameId+" · "+reason;
  button.onclick=()=>{ if (requested) return status("Nhả khóa trước khi mở ca khác."); $("frameList").value=frameId; readFrame(); };
  $("errors").append(button);
}
function retainReport(r) {
  const previous=viewReports.get(r.frame_id);
  viewReports.set(r.frame_id,{...r,comparisons:{...previous?.comparisons,...r.comparisons}});
}
async function readFrame() {
  const id = $("frameList").value, ticket = ++epoch;
  const bound=episode?.view_history.find(view=>view.frame_id===id && ["TARGET_LOCKED","REVIEWED_REACQUISITION"].includes(view.status));
  const target=requested && bound?.detection_id;
  clearResults(); status("Đang đọc " + id + "…");
  try {
    const roles=requested && !target ? ["laboro"] : activeRoles;
    const query = new URLSearchParams({roles:roles.join(",")});
    if (target) {
      query.set("target",target);
      if (activeCheckpoints.length) query.set("models",activeCheckpoints.join(","));
    }
    const r = await json("/frame/"+encodeURIComponent(id)+"/report?"+query);
    if (ticket !== epoch) return;
    const decode = rows => Promise.all(rows.map(o=>makeImage("data:image/png;base64,"+o.png)));
    const [im, dep, tiles, comparisons] = await Promise.all([
      makeImage(asset("rgb",r)),r.depth_limits_m ? makeImage(asset("depth",r)) : null,
      decode(r.raw.v6_seg || []),
      Promise.all(Object.entries(r.comparisons).map(async ([modelId,row])=>[modelId,await decode(row.overlays)]))
    ]);
    if (ticket !== epoch) return;
    [report,rgb,depth,segTiles]=[r,im,dep,tiles];
    comparisonTiles=Object.fromEntries(comparisons);
    if (!(focusedModel in r.comparisons)) focusedModel=Object.keys(r.comparisons)[0] || null;
    if (target) retainReport(r);
    $("view").querySelector('option[value="depth"]').disabled=!depth;
    if ($("view").value==="depth" && !depth) $("view").value="rgb";
    const ripe=(r.raw.laboro||[]).filter(o=>o.class_name==="l_fully_ripened");
    $("target").replaceChildren(new Option("Chọn một quả chín",""),...ripe.map(o=>new Option(o.prediction_id+" · "+Math.round(100*o.confidence)+"%",o.prediction_id)));
    $("target").value=r.target?.prediction_id || "";
    $("targetInfo").textContent = r.target ? r.target.prediction_id : (r.raw.laboro ? ripe.length+" dự đoán chín trong ảnh này" : "Chạy Laboro để chọn mục tiêu.");
    detail("Frame",r.frame_id); detail("Ảnh",r.source_resolution.join(" × "));
    detail("Nguồn",r.labels.join(" / ")); detail("Tọa độ",r.coordinate_space);
    for (const [key,state] of Object.entries(r.model_status)) detail(labels[key],state);
    if (r.fusion && !focusedModel) {
      detail("Fusion",r.fusion.status); detail("Lý do",r.fusion.reason_codes.join(", "));
      if (["REOBSERVE","LOCAL_RESEARCH_ONLY"].includes(r.fusion.status)) remember(id,r.fusion.reason_codes.join(", "));
    }
    if (r.depth_limits_m) detail("Thang depth",r.depth_limits_m.join(" – ")+" m · camera trái");
    controls(); draw();
  } catch (e) {
    if(ticket!==epoch) return;
    status(e.message); remember(id,e.message); controls();
  }
}
function drawSkeleton(context, fusion, width) {
  const points=fusion?.trace?.centerline_xy || [];
  context.beginPath(); points.forEach(([x,y],i)=>i?context.lineTo(x,y):context.moveTo(x,y));
  context.strokeStyle="#b8ff72"; context.lineWidth=width; context.stroke();
}
function drawMaskSkeletons(context, masks, width) {
  context.fillStyle="#52e7ef";
  for (const mask of masks) {
    for (const [x,y] of mask.skeleton_xy || []) context.fillRect(x-width/2,y-width/2,width,width);
  }
}
function comparisonGrid() {
  const rows=Object.entries(report.comparisons);
  $("comparison").hidden=!rows.length;
  const grid=$("comparisonGrid"); grid.replaceChildren();
  for (const [modelId,row] of rows) {
    const card=document.createElement("article"), title=document.createElement("h3"), preview=document.createElement("canvas");
    const description=document.createElement("p"), focus=document.createElement("button");
    const [left,top,right,bottom]=cropRect;
    const width=right-left, height=bottom-top, scale=Math.min(1,400/Math.max(width,height));
    preview.width=Math.max(1,Math.round(width*scale)); preview.height=Math.max(1,Math.round(height*scale));
    preview.setAttribute("role","img"); preview.setAttribute("aria-label",row.label+" · mask và skeleton");
    const context=preview.getContext("2d");
    context.scale(preview.width/width,preview.height/height); context.translate(-left,-top);
    context.drawImage(rgb,0,0);
    if (layers.v6_seg.checked) row.overlays.forEach((o,i)=>context.drawImage(comparisonTiles[modelId][i],o.roi[0],o.roi[1]));
    if (layers.trace.checked) {
      drawMaskSkeletons(context,row.overlays,1.5/scale);
      drawSkeleton(context,row.fusion,2/scale);
    }
    const [x,y,r,b]=report.target.bbox_xyxy;
    context.strokeStyle="#59aaff"; context.lineWidth=1/scale; context.strokeRect(x,y,r-x,b-y);
    title.textContent=row.label;
    const input=row.input_kind==="DIGITAL_ROI" ? "Đầu vào ROI kỹ thuật số" : "Đầu vào toàn khung";
    const reasons=row.fusion?.reason_codes || row.reason_codes || [];
    const traceState=row.fusion?.status==="REOBSERVE" ? "NEEDS_REOBSERVATION" : row.fusion?.status;
    description.textContent=[input,traceState || row.status,...reasons].join(" · ");
    focus.textContent="Xem trên ảnh chính"; focus.setAttribute("aria-pressed",String(modelId===focusedModel));
    focus.onclick=()=>{focusedModel=modelId; $("view").value="fusion"; draw(); grid.querySelector('[aria-pressed="true"]')?.focus();};
    card.append(title,preview,description,focus); grid.append(card);
  }
}
function draw() {
  if (!report || !rgb) return;
  const r=report, view=$("view").value;
  const comparison=r.comparisons[focusedModel], fusion=comparison ? comparison.fusion : r.fusion;
  const visible=key=>view===key || (view==="fusion" && layers[key].checked);
  cropRect = $("crop").checked && r.roi ? r.roi : [0,0,...r.source_resolution];
  const [l,t,right,bottom]=cropRect, w=right-l, h=bottom-t;
  canvas.width=w; canvas.height=h;
  ctx.drawImage(view==="depth" ? depth : rgb,l,t,w,h,0,0,w,h);
  ctx.save(); ctx.translate(-l,-t);
  const stroke=Math.max(2,Math.min(w,h)/320), font=Math.max(12,Math.min(w,h)/48);
  function box(bounds,caption,color) {
    const [x,y,r,b]=bounds;
    ctx.strokeStyle=color; ctx.lineWidth=stroke; ctx.strokeRect(x,y,r-x,b-y);
    ctx.font=font+"px system-ui"; const width=ctx.measureText(caption).width;
    const offset=Math.max(t,y-font-5);
    ctx.fillStyle="#10181e"; ctx.fillRect(x,offset,width+6,font+5); ctx.fillStyle=color; ctx.fillText(caption,x+3,offset+font);
  }
  const usingAdaptive=$("adaptiveMode").checked && adaptive && view==="fusion";
  const v63Model=$("adaptiveModel").value;
  const masks=usingAdaptive ? (adaptive.model_overlays[v63Model]?.layers || []) :
    comparison ? comparison.overlays : (r.raw.v6_seg||[]);
  const tiles=usingAdaptive ? (adaptiveTiles[v63Model] || []) :
    comparison ? comparisonTiles[focusedModel] : segTiles;
  if (visible("v6_seg")) masks.forEach((o,i)=>ctx.drawImage(tiles[i],o.roi[0],o.roi[1]));
  if (visible("wur_detect")) for (const o of r.raw.wur_detect||[]) box(o.bbox_xyxy_px,"WUR "+o.class_name,"#b3bbc2");
  if (visible("laboro")) for (const o of r.raw.laboro||[]) box(o.bbox_xyxy,"Laboro "+o.class_name,colors[o.class_name]);
  if (visible("trace")) {
    drawMaskSkeletons(ctx,masks,stroke);
    if (!usingAdaptive) drawSkeleton(ctx,fusion,stroke*1.6);
  }
  if (usingAdaptive) window.drawAdaptiveEvidence(ctx,adaptive,v63Model,stroke);
  if (r.target && (view==="fusion" || view==="laboro")) box(r.target.bbox_xyxy,"Khóa "+r.target.prediction_id,"#59aaff");
  ctx.restore();
  let msg = view === "fusion" ? (fusion?.reason_codes.join(" · ") || comparison?.reason_codes?.join(" · ") || "Chọn và khóa một quả chín để xem Fusion.") : "";
  if (view === "fusion" && fusion?.status === "REOBSERVE") msg="NEEDS_REOBSERVATION · "+msg;
  if (view === "trace") msg="Xanh lam là skeleton từ mask dự đoán. Xanh lá là đường tâm truy vết cho mục tiêu.";
  if (view in r.model_status && r.model_status[view]!=="VALID") msg=r.model_status[view];
  if (view==="depth") msg="Bấm pixel để đọc depth và XYZ quan sát được trong hệ camera trái.";
  if (usingAdaptive) msg=adaptive.outcome.status+" · "+adaptive.outcome.reason_codes.join(" · ");
  const cropLabel=$("crop").checked && r.roi ? "Phóng ROI kỹ thuật số" : "Khung ảnh gốc";
  status([r.frame_id,cropLabel,view==="rgb" ? "RGB" : view,comparison?.label,msg].filter(Boolean).join(" · "));
  comparisonGrid();
}
function download(url,name) {
  const a=document.createElement("a"); a.href=url; a.download=name; a.click();
}
function downloadJson(payload,name) {
  const url=URL.createObjectURL(new Blob([JSON.stringify(payload,null,2)+"\n"],{type:"application/json"}));
  download(url,name); setTimeout(()=>URL.revokeObjectURL(url),1000);
}
function episodeExport() {
  return {episode,view_reports:[...viewReports.values()]};
}
$("savePng").onclick = () => {
  const name=report.frame_id+"-"+$("view").value+".png";
  canvas.toBlob(blob=>{ const url=URL.createObjectURL(blob); download(url,name); setTimeout(()=>URL.revokeObjectURL(url),1000); });
};
$("saveJson").onclick = () => {
  downloadJson(adaptive ? {...report,adaptive_v63:adaptive} : report,report.frame_id+".json");
};
$("adaptiveMode").onchange=()=>{if (!$("adaptiveMode").checked) clearAdaptive(); controls(); draw();};
$("adaptiveModel").onchange=()=>{summarizeAdaptive(); draw();};
$("runAdaptive").onclick=async()=>{
  const base=report, lock=episode.episode_id;
  adaptiveBusy=true; controls();
  $("adaptiveSummary").textContent="Đang suy luận…";
  try {
    const query=new URLSearchParams({hash:base.source_sha256,episode:lock,
      fallback:$("adaptiveFallback").checked ? "1" : "0"});
    const result=await json("/frame/"+encodeURIComponent(base.frame_id)+"/adaptive?"+query);
    if (result.frame_id!==base.frame_id || result.source_sha256!==base.source_sha256 ||
        result.prediction_id!==base.target.prediction_id || result.episode_id!==lock) throw Error("Bằng chứng lệch frame hoặc quả");
    const decoded=await Promise.all(Object.entries(result.model_overlays).map(async ([key, model])=>
      [key,await Promise.all(model.layers.map(item=>makeImage("data:image/png;base64,"+item.png)))]));
    if (report!==base || !requested || episode?.episode_id!==lock || !$("adaptiveMode").checked) return;
    adaptive=result; adaptiveTiles=Object.fromEntries(decoded);
    $("adaptiveModel").replaceChildren(...Object.entries(result.model_overlays).map(([key,item])=>new Option(item.label,key)));
    if (result.selected_model) $("adaptiveModel").value=result.selected_model;
    $("adaptiveHistory").replaceChildren(...result.history.map(step=>{
      const entry=document.createElement("li");
      entry.textContent=[step.model,step.trigger,step.window.join(", "),step.edge_sides.join("/"),
        step.elapsed_ms.toFixed(1)+" ms"].filter(Boolean).join(" · ");
      return entry;
    }));
    $("view").value="fusion"; $("crop").checked=false;
    summarizeAdaptive(); draw();
  } catch(error) {
    if (report===base) $("adaptiveSummary").textContent=error.message;
  } finally {
    adaptiveBusy=false; controls();
  }
};
$("saveEpisode").onclick=()=>downloadJson(episodeExport(),episode.episode_id+".json");
canvas.onclick = async e => {
  if (!report?.depth_limits_m || $("view").value!=="depth") return;
  const r=report, bounds=canvas.getBoundingClientRect();
  const x=Math.floor(cropRect[0]+(e.clientX-bounds.left)*canvas.width/bounds.width);
  const y=Math.floor(cropRect[1]+(e.clientY-bounds.top)*canvas.height/bounds.height);
  try {
    const p=await json(asset("pixel",r)+"&x="+x+"&y="+y);
    if (r===report) $("pixel").textContent="("+x+", "+y+") · "+(p.xyz ? "XYZ (m) "+p.xyz.map(v=>v.toFixed(4)).join(", ") : p.reason_codes.join(" · "));
  } catch(e) { if(r===report) status(e.message); }
};
$("view").onchange=$("crop").onchange=draw;
$("frameList").onchange=()=>{requested=null;$("crop").checked=false;readFrame();};
for (const [id,step] of [["next",1],["prev",-1]]) $(id).onclick=()=>{ $("frameList").selectedIndex+=step; $("frameList").onchange(); };
$("target").onchange=controls;
async function episodeCall(action,payload={}) {
  return json("/episode/"+action,{method:"POST",headers:{"Content-Type":"application/json"},
    body:JSON.stringify({episode_id:episode?.episode_id,...payload})});
}
function showEpisode() {
  $("episodeState").textContent=[episode.stage,...episode.reason_codes,
    episode.request_id ? "Lượt đang mở · tối đa 10 giây" : "",
    episode.manual_removal ? episode.manual_removal.reviewer+" · "+episode.manual_removal.note : "",
    "Cung cấp ảnh gốc từ góc xiên thấy quả, đài và hai bên cuống."].filter(Boolean).join(" · ");
  const history=episode.view_history.map(view=>{
    const line=document.createElement("li"), location=view.kind==="NATIVE_NEW_VIEW" ? "Góc nhìn gốc do người dùng khai báo" : view.kind;
    line.textContent=[view.frame_id,location,view.detection_id,view.status,view.identity_status,
      view.reviewer,view.identity_note,view.research?.checkpoint_id,view.research?.trace_status,
      ...(view.reasons || []),...(view.research?.reason_codes || [])].filter(Boolean).join(" · ");
    if (requested && ["TARGET_LOCKED","REVIEWED_REACQUISITION"].includes(view.status) && catalog.images.some(frame=>frame.id===view.frame_id)) {
      const open=document.createElement("button"); open.textContent="Xem góc này";
      open.onclick=()=>setEpisodeFrame(view.frame_id,"fusion"); line.append(open);
    }
    return line;
  });
  $("viewHistory").replaceChildren(...history);
  const selected=$("rescanFrame").value;
  const recorded=new Set(episode.view_history.map(view=>view.frame_id));
  $("rescanFrame").replaceChildren(new Option("Chọn ảnh mới",""),
    ...catalog.images.filter(frame=>!recorded.has(frame.id)).map(frame=>new Option(frame.name,frame.id)));
  $("rescanFrame").value=recorded.has(selected) ? "" : selected;
  const requestId=requested && episode.request_id;
  if (requestId!==scheduledRequest) {
    clearTimeout(episodeTimer); scheduledRequest=requestId;
    if (requestId) {
      const pollDeadline=()=>{
        if (scheduledRequest!==requestId) return;
        if (episodeBusy) episodeTimer=setTimeout(pollDeadline,250);
        else updateEpisode("poll");
      };
      episodeTimer=setTimeout(pollDeadline,10300);
    }
  }
  controls();
}
async function updateEpisode(action,payload={}) {
  if (episodeBusy) return null;
  episodeBusy=true; controls();
  try {
    const result=await episodeCall(action,payload);
    const {view_report:observation,...state}=result;
    episode=state;
    if (observation) retainReport(observation);
    showEpisode();
    return episode;
  } catch (error) {
    if (requested && episode) showEpisode();
    $("episodeState").textContent=error.message;
    status(error.message);
    return null;
  } finally { episodeBusy=false; controls(); }
}
function setEpisodeFrame(id,view) {
  $("frameList").value=id;
  $("view").value=view; $("crop").checked=false;
  readFrame();
}
$("lock").onclick=async()=>{
  const target=$("target").value;
  const state=await updateEpisode("start",{frame_id:report.frame_id,source_sha256:report.source_sha256,prediction_id:target});
  if (!state) return;
  requested=target; viewReports.clear();
  $("removalConfirmed").checked=false; $("removalNote").value=""; $("manualRemoval").open=false;
  $("observationFrame").replaceChildren(new Option("Chọn ảnh kế tiếp",""),
    ...catalog.images.filter(frame=>frame.id!==report.frame_id).map(frame=>new Option(frame.name,frame.id)));
  $("view").value="fusion";
  showEpisode(); readFrame();
};
$("release").onclick=()=>{requested=null; $("crop").checked=false; showEpisode(); readFrame();};
$("openObservation").onclick=()=>{
  $("observationKind").value=""; $("identity").value="UNKNOWN"; $("identityNote").value="";
  setEpisodeFrame($("observationFrame").value,"laboro");
};
$("observationFrame").onchange=controls;
$("uploadObservation").onchange=async event=>{
  const input=event.currentTarget, file=input.files[0];
  if (!file) return;
  input.value="";
  episodeBusy=true; controls();
  try {
    const query=new URLSearchParams({episode_id:episode.episode_id,name:file.name});
    const source=await json("/episode/upload?"+query,{method:"POST",headers:{"Content-Type":"application/octet-stream"},body:file});
    catalog.images.push(source);
    $("frameList").append(new Option(source.name,source.id));
    $("observationFrame").append(new Option(source.name,source.id));
    $("rescanFrame").append(new Option(source.name,source.id));
    $("observationFrame").value=source.id;
    $("openObservation").onclick();
  } catch(error) { $("episodeState").textContent=error.message; }
  finally { episodeBusy=false; controls(); }
};
$("returnAnchor").onclick=()=>setEpisodeFrame(episode.view_history[0].frame_id,"fusion");
for (const id of ["observationKind","identity","identityReviewer","identityNote"]) $(id).oninput=controls;
$("requestView").onclick=()=>updateEpisode("request");
$("recordView").onclick=async()=>{
  const state=await updateEpisode("observe",{request_id:episode.request_id,
    frame_id:report.frame_id,source_sha256:report.source_sha256,prediction_id:$("target").value || null,
    view_kind:$("observationKind").value,identity_status:$("identity").value,
    reviewer:$("identityReviewer").value,identity_note:$("identityNote").value,
    model_id:$("observationModel").value || null});
  if (state?.view_history.at(-1)?.status==="REVIEWED_REACQUISITION") setEpisodeFrame(report.frame_id,"fusion");
};
for (const id of ["removalReviewer","removalNote","removalConfirmed","rescanFrame"]) $(id).oninput=controls;
$("rescan").onclick=async()=>{
  const state=await updateEpisode("manual-removal",{confirmed:$("removalConfirmed").checked,
    reviewer:$("removalReviewer").value,note:$("removalNote").value,rescan_frame_id:$("rescanFrame").value});
  if (state?.stage!=="MANUAL_REMOVAL_RECORDED") return;
  downloadJson(episodeExport(),state.episode_id+".json");
  requested=null; showEpisode();
  activeRoles=["laboro"]; activeCheckpoints=[];
  setEpisodeFrame(state.rescan_source.frame_id,"laboro");
};
$("run").onclick=()=>{
  if (requested && !models.laboro.checked) return status("Nhả khóa trước khi tắt Laboro.");
  activeCheckpoints=Object.keys(checkpoints).filter(k=>checkpoints[k].checked && !checkpoints[k].disabled);
  activeRoles=Object.keys(models).filter(k=>models[k].checked && !models[k].disabled);
  if (activeCheckpoints.length) {
    for (const role of ["laboro","v6_seg"]) if (!activeRoles.includes(role)) activeRoles.push(role);
    models.laboro.checked=true;
  }
  readFrame();
};
(async()=>{
  controls();
  try {
    catalog=await json("/catalog"); models.v6_seg.disabled=!catalog.seg;
    models.v6_seg.parentElement.hidden=!catalog.seg;
    const available=[];
    for (const [id,spec] of Object.entries(catalog.checkpoints)) {
      checkpoints[id]=checkbox("checkpoints",spec.label,false);
      checkpoints[id].disabled=spec.status!=="SHA256_VERIFIED";
      const label=checkpoints[id].parentElement;
      label.title=spec.path+" · SHA-256 "+spec.sha256+" · "+spec.status;
      if (checkpoints[id].disabled) label.append(" · Không khả dụng");
      else available.push(new Option(spec.label,id));
    }
    $("observationModel").replaceChildren(new Option("Chỉ ghi định danh",""),...available);
    $("frameList").replaceChildren(...catalog.images.map(o=>new Option(o.name,o.id)));
    await readFrame();
  } catch(e) { status(e.message); }
})();
