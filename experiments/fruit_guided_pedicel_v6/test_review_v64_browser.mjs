// Run against a disposable Cốc Cốc profile and the loopback workbench.
import assert from "node:assert/strict";
import {writeFile} from "node:fs/promises";
const [port,workPort,out]=process.argv.slice(2);
const browser=await(await fetch("http://127.0.0.1:"+port+"/json/version")).json();
const ws=new WebSocket(browser.webSocketDebuggerUrl);
let sessionId, browserContextId;
await new Promise(r=>ws.onopen=r);
const callbacks=new Map(), errors=[];let seq=0;
ws.onmessage=({data})=>{const r=JSON.parse(data);if (r.method==="Runtime.exceptionThrown") errors.push(r.params.exceptionDetails.exception?.description || r.params.exceptionDetails.text);
if (callbacks.has(r.id)) {callbacks.get(r.id)(r);callbacks.delete(r.id);}};
function call(method,params={}) {const id=++seq;return new Promise(resolve=>{callbacks.set(id,resolve);ws.send(JSON.stringify({id,method,params,sessionId}));});}
async function js(expression) {const r=(await call("Runtime.evaluate",{expression,awaitPromise:true,returnByValue:true})).result;
if (r.exceptionDetails) throw Error(r.exceptionDetails.exception?.description||r.exceptionDetails.text);return r.result.value;}
async function wait(expression) {const end=Date.now()+90000;while(Date.now()<end) {if(await js(expression))return;await new Promise(r=>setTimeout(r,200));}
throw Error("Timeout: "+expression+" "+await js("document.body.innerText.slice(0,2300)+' '+document.querySelector('#v64status')?.innerText"));}
const receipt={browser:"Cốc Cốc · disposable profile"};
async function open(id) {await call("Page.navigate",{url:"http://127.0.0.1:"+workPort+"/review-v64?image="+id});
await wait('typeof bitmap!=="undefined" && bitmap && Object.keys(auditRows).length===458 && item().id==="'+id+'"');}
try {
  browserContextId=(await call("Target.createBrowserContext",{disposeOnDetach:true})).result.browserContextId;
  const {targetId}=(await call("Target.createTarget",{url:"about:blank",browserContextId})).result;
  sessionId=(await call("Target.attachToTarget",{targetId,flatten:true})).result.sessionId;
  await call("Runtime.enable");await call("Page.enable");await open("img-00336");
  receipt.progress=await js("({total:doc.images.length,eligibleUI:doc.images.filter(complete).length,split:positions.length,raw:doc.images.filter(r=>r.whole_image_reviewed===true).length})");
  assert.equal(receipt.progress.total,458);assert.equal(receipt.progress.eligibleUI,8);
  await js('window.original=JSON.stringify(item().objects); $("findFragments").click()');
  await wait('fragments.size===4');await js('$("combine").click()');
  receipt.fragmentSelection={manualClicks:4,suggestedClicks:1,scope:"IMG_2264 only, merge confirmation common"};
  receipt.merge=await js('({parts:item().objects.at(-1).parts.length,ids:item().objects.at(-1).part_ids,identical:item().objects.at(-1).parts.every((r,i)=>sameValue(r,JSON.parse(original).find(o=>o.id===item().objects.at(-1).part_ids[i]).points)),event:item().instance_history.at(-1).action})');
  assert.equal(receipt.merge.parts,4);assert.equal(receipt.merge.identical,true);
  await js('$("undoEdit").click()');assert.ok(await js('JSON.stringify(item().objects)===original'));
  await js('$("redoEdit").click(); selected=item().objects.at(-1).id; $("separate").click()');assert.equal(await js('item().instance_history.at(-1).action'),"SPLIT");
  await js('$("undoEdit").click()');await wait('$("draftStatus").textContent.includes("Đã lưu")');
  await open("img-00336");assert.equal(await js('item().objects.at(-1).parts.length'),4);
  receipt.reload=true;
  const exported=await js('(()=>{let blob;const save=URL.createObjectURL,click=HTMLAnchorElement.prototype.click;URL.createObjectURL=b=>{blob=b;return "blob:fixture"};HTMLAnchorElement.prototype.click=()=>{};try{$("save").click()}finally{URL.createObjectURL=save;HTMLAnchorElement.prototype.click=click}return blob.text().then(s=>JSON.parse(s).images.find(r=>r.id===item().id).objects.at(-1).parts.length)})()');
  assert.equal(exported,4);receipt.exportedParts=exported;
  await open("img-00335");
  assert.deepEqual(await js('getJSON("/v64-check/"+item().id,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(item())}).then(r=>r.errors)'),[]);
  await js('[...$("links").querySelectorAll("button")].find(b=>b.textContent==="Bỏ gán liên kết này").click(); $("suggest").click()');
  await wait('availableProposals(item()).length===1');
  assert.equal(await js('item().links.length'),0);
  await js('$("proposalSeen").click(); $("acceptProposals").click()');
  assert.equal(await js('item().links[0].status'),"HUMAN_VERIFIED");
  assert.equal(await js('item().links[0].cut_geometry_validity'),"UNVERIFIED");
  receipt.explicitAssociation=true;
  await js('selected="a-85";$("attachBox").click()');
  await wait('promptBox64 && $("v64status").textContent.includes("Tiếp giáp quan sát")');
  receipt.attachmentBox=await js('promptBox64');
  await js('$("partBox").click();$("modelHints").click()');
  await wait('$("v64status").textContent.includes("đề xuất hình học")');
  receipt.models=await js('suggestions64.map(p=>[p.method,p.class_name])');
  await js('promptBox64=[280,16,460,213];pointPrompts=[{p:[370,126],label:1},{p:[285,20],label:0}];$("sam").click()');
  await wait('suggestions64.some(p=>p.method==="sam2.1_t")');
  receipt.sam=await js('suggestions64.filter(p=>p.method==="sam2.1_t").map(({method,checkpoint_sha256,exact_pixels,polygons,holes})=>({method,checkpoint_sha256,exact_pixels,parts:polygons.length,holes:holes.length}))');
  await js('$("label").value="pedicel";$("adopt").click()');
  assert.equal(await js('item().objects.at(-1).review_decision'),"pending");
  assert.equal(await js('item().whole_image_reviewed'),false);
  receipt.adoptedAsPending=true;
  await js('$("reviewed").click()');assert.equal(await js("item().whole_image_reviewed"),false);
  await open("img-00340");assert.ok(await js("blindReview()"));
  receipt.independentBlind=true;
  assert.equal(await js('fetch("/v64-assist/"+item().id,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({mode:"sam",image_sha256:item().image_sha256})}).then(r=>r.status)'),400);
  receipt.jsErrors=errors;assert.deepEqual(errors,[]);
  await writeFile(out,JSON.stringify(receipt,null,2));console.log(receipt);
} finally {ws.close();}

