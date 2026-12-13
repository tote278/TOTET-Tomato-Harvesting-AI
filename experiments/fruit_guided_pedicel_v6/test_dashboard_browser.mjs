// Run against a disposable Chromium profile and a V6 server using the V5 demo image folder.
// node test_dashboard_browser.mjs <DevTools port> <V6 port> [receipt.json]
import assert from "node:assert/strict";
import {readFile,writeFile} from "node:fs/promises";
const [devPort,serverPort,output]=process.argv.slice(2);
const origin="http://127.0.0.1:"+serverPort;
const targets=await (await fetch("http://127.0.0.1:"+devPort+"/json/list")).json();
const ws=new WebSocket(targets.find(t=>t.type==="page").webSocketDebuggerUrl);
await new Promise((resolve,reject)=>{ws.onopen=resolve; ws.onerror=reject;});
let n=0;
const callbacks=new Map(), errors=[];
ws.onmessage=({data})=>{
  const m=JSON.parse(data);
  if(m.method==="Runtime.exceptionThrown") errors.push(m.params.exceptionDetails.exception?.description || m.params.exceptionDetails.text);
  if(m.id && callbacks.has(m.id)) {callbacks.get(m.id)(m); callbacks.delete(m.id);}
};
async function cmd(method,params={}) {
  const id=++n; const msg=new Promise(resolve=>callbacks.set(id,resolve)); ws.send(JSON.stringify({id,method,params}));
  const r=await msg; if(r.error) throw Error(JSON.stringify(r.error)); return r.result;
}
async function run(expression) {
  const r=await cmd("Runtime.evaluate",{expression,awaitPromise:true,returnByValue:true});
  if(r.exceptionDetails) throw Error(r.exceptionDetails.exception?.description || r.exceptionDetails.text);
  return r.result.value;
}
const sleep=ms=>new Promise(resolve=>setTimeout(resolve,ms));
async function until(expression) {
  const end=Date.now()+60000;
  do {try {if(await run(expression)) return;}catch{} await sleep(200);} while(Date.now()<end);
  throw Error("Timed out: "+expression+" / "+await run("document.body.innerText.slice(-2200)"));
}
const receipt={};
try {
  await cmd("Runtime.enable"); await cmd("Page.enable");
  await cmd("Page.navigate",{url:origin+"/review"});
  await until('typeof bitmap!=="undefined" && bitmap && document.getElementById("notice").textContent.includes("458")');
  receipt.review=await run('({images:doc.images.length,reviewed:doc.images.filter(r=>r.reviewed).length,objects:item().objects.length,dimensions:[canvas.width,canvas.height],filterCount:$("filter").options.length})');
  assert.equal(receipt.review.images,458); assert.equal(receipt.review.reviewed,0); assert.ok(receipt.review.objects>0);
  assert.equal(await run('positions.length'),396);
  await run('$("split").value="test"; $("split").onchange()');
  await until('bitmap && positions.length===62 && rowSplits.get(item().original_name)==="test"');
  receipt.holdoutReview=await run('({development:doc.images.length-positions.length,annotationOnlyTest:positions.length})');
  await run('$("split").value="development"; $("split").onchange()');
  await until('bitmap && positions.length===396');
  await run('$("filter").value="invalid"; $("filter").dispatchEvent(new Event("change"))');
  await until('bitmap && issues.has(item().id) && $("issue").textContent.length>0');
  receipt.invalidReviewID=await run("item().id");
  // Independent synthetic document, isolated from the source review and any true human decisions.
  await run(`(async()=>{
    const blob=await (await fetch("/review-image/"+item().id)).blob();
    const template={...item(),id:"fixture-1",original_name:"UI fixture",image:"images/fixture.png",
      reviewer:"",reviewed:false,links:[],notes:"",objects:[{id:"fixture-fruit",label:"fruit",points:[[5,5],[30,5],[30,30]]},{id:"fixture-ped",label:"pedicel",points:[[30,5],[44,5],[44,8]]}]};
    const fx=new Blob([JSON.stringify({version:1,source:{id:"UI-fixture"},images:[template]})]);
    serverImages=false; files=new Map([["fixture.png",blob]]); window.fixtureDoc=fx;
    await openDoc(fx);
    $("reviewer").value="UI fixture"; $("reviewer").dispatchEvent(new Event("change"));
    selected="fixture-fruit"; $("holdFruit").click(); selected="fixture-ped"; $("pair").click();
  })()`);
  await until('item().links[0]?.pedicel==="fixture-ped" && $("draftStatus").textContent.includes("Đã lưu")');
  await run("openDoc(window.fixtureDoc)");
  receipt.fixture=await run('({linked:item().links[0].pedicel,reviewed:item().reviewed,restored:$("draftStatus").textContent.includes("khôi phục")})');
  assert.deepEqual(receipt.fixture,{linked:"fixture-ped",reviewed:false,restored:true});
  await cmd("Page.navigate",{url:origin+"/"});
  await until('typeof report!=="undefined" && report && rgb');
  assert.equal(await run('Object.keys(report.raw).length'),0);
  await run('models.wur_detect.checked=true; $("run").click()');
  await until('report?.raw.laboro?.length>0 && Array.isArray(report.raw.wur_detect) && rgb && $("target").options.length>1');
  await run('$("target").selectedIndex=1; $("target").dispatchEvent(new Event("change")); $("lock").click()');
  await until('report?.target && rgb && report.fusion');
  receipt.target=await run('({id:report.target.prediction_id,lab:report.raw.laboro.length,wur:report.raw.wur_detect.length,models:report.model_status,reason:report.fusion.reason_codes,depth:report.cut_xyz_m})');
  assert.equal(receipt.target.models.v6_pose,"MODEL_NOT_AVAILABLE");
  assert.equal(receipt.target.depth,null);
  const overlayBefore=await run('canvas.toDataURL()');
  await run('layers.wur_detect.click(); layers.laboro.click()'); assert.notEqual(await run('canvas.toDataURL()'),overlayBefore);
  await run('$("crop").click()'); assert.ok(await run('canvas.width<rgb.width || canvas.height<rgb.height'));
  assert.equal(await run('$("next").disabled'),true);
  await run('$("release").click()'); await until('report && !report.target && rgb');
  await run('$("frameList").value=catalog.images.find(o=>o.id.startsWith("zed-")).id; $("frameList").onchange()');
  await until('report?.depth_limits_m && rgb && depth');
  await run('$("view").value="depth"; $("view").onchange()');
  receipt.savedDepth=await run(`(async()=>{const p=await json(asset("pixel")+"&x=640&y=360");return {frame:report.frame_id,point:p.xyz,status:p.status};})()`);
  assert.equal(receipt.savedDepth.status,"OBSERVED"); assert.equal(receipt.savedDepth.point.length,3);
  await run('$("frameList").value=catalog.images[0].id; $("frameList").onchange();');
  await until('report?.frame_id===catalog.images[0].id && $("target").options.length>1');
  await run(`Object.values(checkpoints).forEach(input=>{input.checked=true;}); $("run").click();`);
  await until('report?.raw.laboro?.length>0 && rgb');
  await run('$("target").selectedIndex=1; $("target").onchange(); $("lock").click()');
  await until('report?.target && Object.keys(report.comparisons).length===4 && $("comparisonGrid").children.length===4');
  receipt.comparison=await run(`Object.fromEntries(Object.entries(report.comparisons).map(([key,model])=>[key,{
    status:model.status, kind:model.input_kind, sha256:model.sha256, masks:model.overlays.length,
    maskBoundsValid:model.overlays.every(o=>o.roi[0]>=model.input_xyxy[0] && o.roi[1]>=model.input_xyxy[1] && o.roi[2]<=model.input_xyxy[2] && o.roi[3]<=model.input_xyxy[3]),
    bound:model.fusion?.binding.target_id===report.target.prediction_id,
    trace:model.fusion?.trace?.status, reasons:model.fusion?.reason_codes}]))`);
  assert.deepEqual(Object.keys(receipt.comparison),["a_full","a_roi","b_full","b_roi"]);
  for (const [key,model] of Object.entries(receipt.comparison)) {
    assert.equal(model.status,"VALID"); assert.ok(model.bound && model.maskBoundsValid);
    assert.equal(model.kind,key.endsWith("roi") ? "DIGITAL_ROI" : "SOURCE_FULL_FRAME");
    assert.equal(model.sha256.length,64);
  }
  await run('$("crop").checked=true; $("crop").onchange();');
  assert.ok(await run('$("status").textContent.includes("kỹ thuật số") && canvas.width<rgb.width'));
  await run('$("observationFrame").value=catalog.images[1].id; $("observationFrame").onchange(); $("openObservation").click()');
  await until('report?.frame_id===catalog.images[1].id && !$("observationForm").hidden');
  await run('$("observationKind").value="DIGITAL_ROI"; $("observationKind").oninput(); $("requestView").click()');
  await until('episode?.request_id && !$("recordView").disabled');
  await run('$("recordView").click()');
  await until('episode?.view_history.length===2');
  receipt.digitalRefusal=await run('({target:episode.target_id,locked:requested,reasons:episode.reason_codes,state:episode.stage})');
  assert.equal(receipt.digitalRefusal.target,receipt.digitalRefusal.locked);
  assert.ok(receipt.digitalRefusal.reasons.includes("NEW_NATIVE_VIEW_REQUIRED"));
  await run('$("returnAnchor").click();');
  await until('report?.target && rgb');
  await run('$("release").click()');
  await until('report && !report.target && rgb');
  await run('$("target").selectedIndex=1; $("target").onchange(); $("lock").click()');
  await until('report?.target && episode?.view_history.length===1 && rgb');
  const fixtureName=await run('catalog.images[1].name');
  const fixture=(await readFile(new URL("../../harvest_ai/v5_rgbd/runtime/image_dir_inputs/demo/"+fixtureName,import.meta.url))).toString("base64");
  await run(`(()=>{
    const data=Uint8Array.from(atob(${JSON.stringify(fixture)}),c=>c.charCodeAt(0));
    const input=$("uploadObservation"), files=new DataTransfer();
    files.items.add(new File([data],"episode-fixture.jpg",{type:"image/jpeg"}));
    input.files=files.files; input.dispatchEvent(new Event("change"));
  })()`);
  await until('report?.frame_id.startsWith("observation-") && $("target").options.length>1 && rgb');
  await run(`$("target").selectedIndex=1; $("observationKind").value="NATIVE_NEW_VIEW";
    $("identity").value="REVIEWED_SAME_FRUIT"; $("identityReviewer").value="browser fixture";
    $("identityNote").value="Synthetic review only; same physical fruit is untested.";
    $("observationModel").value="a_roi"; $("identity").oninput(); $("requestView").click();`);
  await until('episode?.request_id && !$("recordView").disabled');
  await run('$("recordView").click()');
  await until('episode?.view_history.at(-1)?.status==="REVIEWED_REACQUISITION" && report?.target && rgb');
  receipt.uploadFixture=await run(`({stage:episode.stage,bound:episode.view_history.at(-1).research?.checkpoint_id,
    targetPreserved:episode.target_id===requested,reportCount:episodeExport().view_reports.length,
    execution_authorized:episode.execution_authorized})`);
  assert.equal(receipt.uploadFixture.bound,"a_roi"); assert.equal(receipt.uploadFixture.execution_authorized,false);
  assert.ok(receipt.uploadFixture.targetPreserved && receipt.uploadFixture.reportCount===2);
  await run(`window.qaSaved=null; downloadJson=(payload,name)=>{window.qaSaved={payload,name};};
    $("removalReviewer").value="browser fixture"; $("removalNote").value="Synthetic removal record only.";
    $("removalConfirmed").checked=true; $("rescanFrame").value=catalog.images.find(o=>o.id.startsWith("zed-")).id;
    $("rescanFrame").oninput(); $("rescan").click();`);
  await until('episode?.stage==="MANUAL_REMOVAL_RECORDED" && !requested && report?.frame_id===episode.rescan_source.frame_id && window.qaSaved');
  receipt.rescanFixture=await run('({saved:window.qaSaved.payload.episode.stage,scan:report.frame_id,depth:!!depth,motion:episode.execution_authorized})');
  assert.equal(receipt.rescanFixture.saved,"MANUAL_REMOVAL_RECORDED");
  assert.equal(receipt.rescanFixture.motion,false);
  assert.deepEqual(errors,[]); receipt.jsErrors=errors;
  console.log(JSON.stringify(receipt,null,2));
  if(output) await writeFile(output,JSON.stringify(receipt,null,2)+"\n");
} finally {ws.close();}
