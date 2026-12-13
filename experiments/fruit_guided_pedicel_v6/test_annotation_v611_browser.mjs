// Use a disposable browser profile. This test writes only to its IndexedDB.
import assert from "node:assert/strict";
import {writeFile} from "node:fs/promises";

const [browserPort, serverPort, output] = process.argv.slice(2);
const origin = `http://127.0.0.1:${serverPort}`;
const browser = await (await fetch(`http://127.0.0.1:${browserPort}/json/version`)).json();
const socket = new WebSocket(browser.webSocketDebuggerUrl);
let sessionId;
await new Promise((resolve, reject) => { socket.onopen = resolve; socket.onerror = reject; });
let requestID = 0;
const callbacks = new Map(), exceptions = [];
socket.onmessage = ({data}) => {
  const msg = JSON.parse(data);
  if (msg.method === "Runtime.exceptionThrown") exceptions.push(msg.params.exceptionDetails.text);
  if (callbacks.has(msg.id)) { callbacks.get(msg.id)(msg); callbacks.delete(msg.id); }
};
async function command(method, params = {}) {
  const id = ++requestID;
  const pending = new Promise(resolve => callbacks.set(id, resolve));
  socket.send(JSON.stringify({method,params,id,sessionId}));
  const msg = await pending;
  assert.equal(msg.error, undefined);
  return msg.result;
}
async function evaluate(expression) {
  const msg = await command("Runtime.evaluate",{expression,awaitPromise:true,returnByValue:true});
  assert.equal(msg.exceptionDetails,undefined,msg.exceptionDetails?.exception?.description);
  return msg.result.value;
}
async function waitFor(expression) {
  const end = Date.now() + 20_000;
  do {
    const result = await command("Runtime.evaluate",{expression,returnByValue:true});
    if (result.result.value) return;
    await new Promise(resolve => setTimeout(resolve,100));
  } while (Date.now() < end);
  throw Error(`Timed out waiting for ${expression}\n${await evaluate("document.body.innerText.slice(-2600)")}`);
}

const receipt = {};
try {
  const {browserContextId}=await command("Target.createBrowserContext",{disposeOnDetach:true});
  const {targetId}=await command("Target.createTarget",{url:"about:blank",browserContextId});
  ({sessionId}=await command("Target.attachToTarget",{targetId,flatten:true}));
  await command("Runtime.enable");
  await command("Page.enable");
  await command("Page.navigate",{url:origin+"/review"});
  await waitFor('typeof bitmap !== "undefined" && bitmap && Object.keys(auditRows).length===458');
  const baseline = await evaluate('({key:docKey,development:positions.length,reviewed:doc.images.filter(r => r.reviewed).length,seed:seedAudit.size,seedSchema:[...seedAudit.values()].filter(r=>r.schema_complete).length})');
  assert.equal(baseline.development,396);
  assert.equal(baseline.reviewed,0,"Run against a disposable profile without existing review drafts");
  assert.equal(baseline.seed,10);
  assert.equal(baseline.seedSchema,3);
  receipt.baseline = baseline;

  await evaluate('$("reviewer").value="Disposable browser fixture"; $("reviewer").dispatchEvent(new Event("change")); $("mergeSeed").click()');
  await waitFor('$("mergeStatus").textContent.includes("9 ảnh") && $("mergeStatus").textContent.includes("img-00001")');
  assert.equal(await evaluate('item().reviewer'),"Disposable browser fixture");
  assert.equal(await evaluate('doc.images.filter(r=>r.reviewed).length'),9);
  await evaluate('$("undoEdit").click(); $("mergeSeed").click()');
  await waitFor('$("mergeStatus").textContent.includes("1 ảnh") && doc.images.filter(r=>r.reviewed).length===10');
  assert.equal(await evaluate('doc.images.filter(complete).length'),0);
  assert.equal(await evaluate('docKey'),baseline.key);
  receipt.merge = await evaluate('({operator:seedAudit.size,legacyFlags:doc.images.filter(r=>r.reviewed).length,newComplete:doc.images.filter(complete).length,autosave:$("draftStatus").textContent})');

  await evaluate('$("maskLayer").value="compare"; $("maskLayer").onchange()');
  await waitFor('maskProposals.length>0 && !$("maskMethodField").hidden');
  receipt.masks = await evaluate('({methods:[...$("maskMethod").options].map(o=>o.value),proposals:maskProposals.length,allBound:maskProposals.every(p=>p.image_sha256===item().image_sha256 && p.prompt_polygon.length)})');
  assert.ok(receipt.masks.methods.includes("opencv_close"));
  assert.ok(receipt.masks.allBound);

  await evaluate('$("scan").click()');
  await waitFor('$("assistStatus").textContent.includes("458") && $("assistStatus").textContent.includes("448")');
  await evaluate('$("batchSuggest").click()');
  await waitFor('batchOn && $("assistStatus").textContent.includes("448")');
  assert.equal(await evaluate('availableProposals(item()).length'),0);
  await evaluate(`(() => {
    const row = Object.values(auditRows).find(r=>r.proposals.length && !seedAudit.has(r.id) && r.split!=="test");
    const loc = doc.images.findIndex(i => i.id===row.id);
    $("maskLayer").value="edited"; $("index").value=loc; $("index").onchange();
  })()`);
  await waitFor('bitmap && !seedAudit.has(item().id) && availableProposals(item()).length>0');
  const candidateID = await evaluate('item().id');
  await evaluate('$("suggest").click()');
  await waitFor('latestSuggestions.has(item().id) && $("assistStatus").textContent.includes("Ảnh hiện tại")');
  assert.equal(await evaluate('item().links.length'),0);
  await evaluate('$("reviewer").value="Disposable browser fixture"; $("reviewer").dispatchEvent(new Event("change")); $("viewed").click(); $("acceptPolygons").click(); $("proposalSeen").click(); $("acceptProposals").click()');
  const accepted = await evaluate('({links:item().links.length,viewed:item().viewed,masks:item().polygons_reviewed,allVerified:item().links.every(l=>l.status==="HUMAN_VERIFIED" && l.proposal.status==="AUTO_PROPOSED"),isComplete:complete(item())})');
  assert.ok(accepted.links && accepted.viewed && accepted.masks && accepted.allVerified && !accepted.isComplete);
  await evaluate('$("undoEdit").click()');
  assert.equal(await evaluate('item().links.length'),0);
  await evaluate('$("redoEdit").click(); $("linksVerified").click(); $("reviewed").click()');
  assert.equal(await evaluate('complete(item())'),true);
  receipt.candidate = {id:candidateID, ...accepted, afterWholeImage:true};

  await command("Page.navigate",{url:origin+"/review?image="+candidateID});
  await waitFor(`typeof bitmap !== "undefined" && bitmap && item().id===${JSON.stringify(candidateID)} && complete(item()) && independentIDs.size>0`);
  assert.equal(await evaluate('docKey'),baseline.key);
  assert.equal(await evaluate('doc.images.filter(r=>r.reviewed).length'),11);
  await evaluate('$("filter").value="independent"; $("filter").onchange()');
  await waitFor('bitmap && positions.length===24 && independentIDs.has(item().id)');
  assert.equal(await evaluate('$("suggest").disabled && $("batchSuggest").disabled && $("proposalPanel").hidden && $("maskLayer").querySelector("[value=ai]").disabled'),true);
  const testImages=await evaluate('doc.images.filter(r=>rowSplits.get(r.original_name)==="test").length');
  assert.equal(testImages,62);
  receipt.retained = {testImages,independentBlind:24,restoredComplete:true,testMembershipMetadataOnly:true};
  assert.deepEqual(exceptions,[]);
  receipt.jsErrors = exceptions;
  console.log(JSON.stringify(receipt,null,2));
  if (output) await writeFile(output,JSON.stringify(receipt,null,2)+"\n");
} finally { socket.close(); }
