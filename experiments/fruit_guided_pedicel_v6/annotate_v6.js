const $ = key => document.getElementById(key);
  const v64 = location.pathname === "/review-v64";
  const outlines = o => o.parts || [o.points];
  let reviewSourceKey, startingById=new Map(), skippedPriority=new Set();
  const geometryOK = row => row.objects.length && row.objects.every(o => o.review_decision === "accepted" && o.reviewed_by);
  function linksOK(row) {
    const seen = new Set(), labels = new Map(row.objects.map(o => [o.id,o.label]));
    for (const link of row.links) {
      if (!["visible","absent","occluded"].includes(link.visibility) || (link.visibility==="visible")!==Boolean(link.pedicel)
          || (link.visibility==="visible" && !link.calyx) || link.pedicel_completeness==="visible_unannotated") return false;
      for (const part of ["fruit","calyx","pedicel"]) {
        const id = link[part];
        if (!id && part !== "fruit") continue;
        if (labels.get(id)!==part || seen.has(id)) return false;
        seen.add(id);
      }
    }
    const hasStem = row.objects.some(o => o.label==="pedicel");
    return row.objects.every(o => o.label==="supporting_branch" || seen.has(o.id)) &&
      (hasStem !== row.tags.includes("no_visible_pedicel"));
  }
  const names = {fruit:"Quả", calyx:"Đài", pedicel:"Cuống riêng", supporting_branch:"Nhánh đỡ"};
  const colors = {fruit:"#ff695b", calyx:"#dfdf69", pedicel:"#54f19c", supporting_branch:"#67c6ff"};
  const featureLabels = {elongated:"Quả thuôn", on_plant:"Trên cây", crowded:"Quả sát nhau", occluded:"Che khuất",
    competing:"Nhiều cuống cạnh tranh", green_fruit:"Quả xanh", leaf:"Lá", stem:"Thân hoặc trục chùm", no_visible_pedicel:"Không thấy cuống riêng"};
  const states = {visible:"Thấy rõ", occluded:"Che khuất", absent:"Không thấy", ambiguous:"Nhiều ứng viên"};
  const reviewFields = {viewed:"viewed", polygonsReviewed:"polygons_reviewed", linksVerified:"links_verified", reviewed:"whole_image_reviewed"};
  const editableIdentity = ["id", "image", "original_name", "image_sha256", "original_sha256", "width", "height"];
  const competingFlags = ["COMPETING_LINKS", "SHARED_STEM_OR_TRUSS_RISK", "CROSSING_PEDICELS", "STEM_CONTACT_NOT_UNIQUE_ENDPOINT", "POSSIBLE_SPLIT_FRUIT_OR_SHARED_CALYX"];
  let doc, files = new Map(), position = 0, bitmap, pending = [], selected = "", imageURL, generation = 0;
  let serverImages = false, issues = new Map(), traceDrag = null, positions = [], docKey, db;
  let baselines = new Map(), history = new Map(), changedGeometry = new Set(), merging = false;
  let auditRows = {}, trainingRows = {}, seedAudit = new Map(), batchOn = false, maskProposals = [];
  let latestSuggestions = new Map(), maskCounts = {}, assistMethod = "", serverAssistance = false, independentIDs = new Set();
  const canvas = $("canvas");
  const ctx = canvas.getContext("2d");
  const notify = message => $("notice").textContent = message;
  const item = () => doc.images[position];
  const create = (tag, value) => { const el = document.createElement(tag); if (value) el.textContent = value; return el; };
  const options = (el, rows) => el.replaceChildren(...rows.map(([id, caption]) => new Option(caption, id)));
  const sameValue = (left, right) => {
    if (left === right) return true;
    if (!left || !right || typeof left !== "object" || typeof right !== "object" || Array.isArray(left) !== Array.isArray(right)) return false;
    const keys = Object.keys(left);
    return keys.length === Object.keys(right).length && keys.every(key => Object.hasOwn(right, key) && sameValue(left[key], right[key]));
  };
  const complete = row => Object.values(reviewFields).every(field => row[field] === true) && (!v64 || (geometryOK(row) && linksOK(row) && row.links.every(l => l.status==="HUMAN_VERIFIED" && l.verified_by)));
  const geometry = row => row.objects.map(({id, label, points,parts}) => parts ? {id,label,parts} : {id,label,points});
  const hasSourceGeometry = row => !changedGeometry.has(row.id);
  const reviewAllowed = () => bitmap && (item().reviewer?.trim() || (v64 && $("reviewer").value.trim()));
  const requireReviewer = () => {
    if (reviewAllowed()) { if (v64 && !item().reviewer) item().reviewer = $("reviewer").value.trim(); return true; }
    notify("Điền tên người duyệt và mở đúng ảnh trước.");
    return false;
  };
  options($("label"), Object.entries(names));

  async function digest(bytes) {
    const hash = await crypto.subtle.digest("SHA-256", bytes);
    return Array.from(new Uint8Array(hash), x => x.toString(16).padStart(2, "0")).join("");
  }
  function database() {
    return new Promise((resolve, reject) => {
      const open = indexedDB.open("totet-v6-review", 1);
      open.onupgradeneeded = () => open.result.createObjectStore("rows", {keyPath:["doc", "id"]});
      open.onsuccess = () => resolve(open.result);
      open.onerror = () => reject(open.error);
    });
  }
  function persist(rows = [item()]) {
    if (!db || !rows.length) return;
    try {
      const tx = db.transaction("rows", "readwrite");
      const drafts = tx.objectStore("rows");
      rows.forEach(row => drafts.put({doc:docKey, id:row.id, row, history:history.get(row.id)}));
      tx.oncomplete = () => $("draftStatus").textContent = "Đã lưu tiến độ trong trình duyệt. Xuất JSON để chuẩn hóa hoặc chuyển máy.";
      tx.onabort = () => $("draftStatus").textContent = "Không thể lưu tiến độ trong trình duyệt. Hãy xuất JSON.";
    } catch { $("draftStatus").textContent = "Không thể lưu tiến độ trong trình duyệt. Hãy xuất JSON."; }
  }
  function historyFor(row) {
    if (!history.has(row.id)) history.set(row.id,{past:[], future:[]});
    return history.get(row.id);
  }
  function trackGeometry(row) {
    if (sameValue(geometry(row), geometry(baselines.get(row.id)))) changedGeometry.delete(row.id);
    else changedGeometry.add(row.id);
  }
  function snapshot(row) {
    const {review_history, ...state} = row;
    return structuredClone(state);
  }
  function record(row, action, previous) {
    (row.review_history ||= []).push({action, at:new Date().toISOString(), reviewer:row.reviewer || previous.reviewer || null});
  }
  function noteChange(row, before, action) {
    const edits = historyFor(row);
    edits.past.push(before);
    if (edits.past.length > 20) edits.past.shift();
    edits.future.length = 0;
    record(row, action, before);
    trackGeometry(row);
  }
  function changed(before, action, invalidates = []) {
    const row = item();
    for (const key of invalidates) row[key] = false;
    if (invalidates.includes("polygons_reviewed")) delete row.coverage_rechecked_by;
    if (invalidates.includes("reviewed")) row.whole_image_reviewed = false;
    noteChange(row, before, action);
    persist();
    renderStatus();
  }
  function restoreEdit(redo) {
    if (!doc || pending.length || traceDrag) return;
    const row = item(), edits = historyFor(row);
    const from = redo ? edits.future : edits.past;
    const to = redo ? edits.past : edits.future;
    if (!from.length) return;
    to.push(snapshot(row));
    const restored = from.pop();
    restored.review_history = row.review_history;
    record(restored, redo ? "REDO" : "UNDO", row);
    doc.images[position] = restored;
    trackGeometry(restored);
    persist();
    refreshRow();
  }
  const auditFor = row => auditRows[row.id]?.image_sha256 === row.image_sha256 ? auditRows[row.id] : null;
  const riskOf = row => auditFor(row)?.priority ?? 0;
  const isCompeting = row => row.tags.includes("competing") || row.links.some(l => l.visibility === "ambiguous") ||
    (auditFor(row)?.flags || []).some(flag => competingFlags.includes(flag));
  const isMissing = row => !row.objects.some(o => o.label === "fruit") || !row.objects.some(o => o.label === "pedicel") ||
    (auditFor(row)?.flags || []).some(flag => flag.startsWith("MISSING_") || flag === "POSSIBLE_INCOMPLETE_COVERAGE");
  const inTraining = row => hasSourceGeometry(row) && Boolean(trainingRows[row.id]?.length);
  const blindReview = () => $("filter").value === "independent" || (v64 && (independentIDs.has(item()?.id) || $("blind64").checked));
  function filtered(row) {
    if (rowSplits.size && (rowSplits.get(row.original_name) === "test") !== ($("split").value === "test")) return false;
    const count = name => row.objects.filter(o => o.label === name).length;
    switch ($("filter").value) {
      case "fragment": return (auditFor(row)?.flags || []).includes("POSSIBLE_SPLIT_FRUIT_OR_SHARED_CALYX") || /chia mảnh|chia thành|gộp instance/i.test(row.notes);
      case "crossing": return (auditFor(row)?.flags || []).includes("CROSSING_PEDICELS");
      case "pending": return !complete(row) && !seedAudit.has(row.id);
      case "reviewed": return complete(row);
      case "invalid": return issues.has(row.id);
      case "many": return count("fruit") > 1;
      case "missing": return isMissing(row);
      case "competing": return isCompeting(row);
      case "occluded": return row.tags.includes("occluded") || row.links.some(l => l.visibility === "occluded");
      case "high": return riskOf(row) >= 6;
      case "medium": return riskOf(row) >= 3 && riskOf(row) < 6;
      case "low": return Boolean(auditFor(row)) && riskOf(row) < 3;
      case "training": return inTraining(row);
      case "seed": return seedAudit.has(row.id);
      case "independent": return independentIDs.has(row.id);
      default: return $("filter").value.startsWith("flag:") ? (rowFlags.get(row.original_name) || []).includes($("filter").value.slice(5)) : true;
    }
  }
  function populate() {
    positions = doc.images.map((_, i) => i).filter(i => filtered(doc.images[i]));
    options($("index"), positions.map(i => [i, doc.images[i].original_name]));
  }
  function mayLeave() {
    return !pending.length || confirm("Bỏ nét chưa đóng để chuyển ảnh?");
  }
  function move(step) {
    const dest = positions[positions.indexOf(position) + step];
    if (dest !== undefined && mayLeave()) { position = dest; show(); }
  }

  function draw() {
    if (!bitmap) return;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(bitmap, 0, 0);
    const ratio = bitmap.width / canvas.clientWidth;
    function path(points, label, closed, id = "") {
      if (!points.length) return;
      ctx.beginPath();
      points.forEach(([x, y], i) => i ? ctx.lineTo(x, y) : ctx.moveTo(x, y));
      ctx.strokeStyle = colors[label];
      ctx.lineWidth = (id && selected === id ? 4 : 2) * ratio;
      if (closed) {
        ctx.closePath();
        ctx.fillStyle = colors[label] + "38";
        ctx.fill();
      }
      ctx.stroke();
      if (id && selected === id && $("tool").value === "vertex") {
        ctx.fillStyle = "#ffffff";
        for (const [x, y] of points) ctx.fillRect(x-2*ratio, y-2*ratio, 4*ratio, 4*ratio);
      }
      ctx.fillStyle = colors[label];
      ctx.font = String(13 * ratio) + "px system-ui";
      if (id) ctx.fillText(id, points[0][0], points[0][1] - 4 * ratio);
      else for (const [x, y] of points) ctx.fillRect(x - ratio, y - ratio, 3 * ratio, 3 * ratio);
    }
    const row = item();
    const layer = $("maskLayer").value;
    if (layer === "edited") row.objects.forEach(obj => outlines(obj).forEach(r => path(r, obj.label, true, obj.id)));
    if (["source", "compare"].includes(layer)) baselines.get(row.id).objects.forEach(obj => path(obj.points, obj.label, true, obj.id));
    if (layer === "compare") for (const p of maskProposals) {
      if (p.method === $("maskMethod").value && p.prompt_origin === "seed") path(p.prompt_polygon,p.class,true,p.source_id + " · seed");
    }
    if (["ai", "compare"].includes(layer)) drawAIMasks(ratio);
    if ($("showLinks").checked && layer!=="rgb") drawLinks(row, ratio);
    path(pending, $("label").value, false);
    if (v64) drawRefinement(layer,ratio);
  }
  function zoom() {
    if (!bitmap) return;
    canvas.style.width = Math.min(bitmap.width, $("viewport").clientWidth) * Number($("zoom").value) + "px";
    draw();
  }
  const proposalKey = p => [p.fruit, p.calyx, p.pedicel].join("|");
  const decisionLinks = row => row.links.map(({fruit, calyx, pedicel}) => ({fruit, calyx, pedicel}));
  function associationResult(row) {
    if (seedAudit.has(row.id)) return null;
    const live = latestSuggestions.get(row.id);
    return live && sameValue(live.objects, geometry(row)) && sameValue(live.links, decisionLinks(row))
      ? live.result : (batchOn && hasSourceGeometry(row) ? auditFor(row) : null);
  }
  function availableProposals(row) {
    const results = associationResult(row);
    if (!results) return [];
    const occupied = new Set(row.links.flatMap(l => [l.fruit,l.calyx,l.pedicel]).filter(Boolean));
    const rejected = new Set((row.association_rejections || []).map(proposalKey));
    return results.proposals.filter(p => p.status === "AUTO_PROPOSED" && !rejected.has(proposalKey(p)) &&
      [p.fruit,p.calyx,p.pedicel].every(id => id && !occupied.has(id)));
  }
  function traceLine(points, color, ratio, dashed = false) {
    if (points.length < 2) return;
    ctx.save();
    ctx.beginPath();
    points.forEach(([x,y], i) => i ? ctx.lineTo(x,y) : ctx.moveTo(x,y));
    ctx.setLineDash(dashed ? [7 * ratio, 5 * ratio] : []);
    ctx.lineWidth = 3 * ratio;
    ctx.strokeStyle = color;
    ctx.stroke();
    ctx.restore();
  }
  function drawLinks(row, ratio) {
    const centers = new Map(row.objects.map(o => { const pts=outlines(o).flat(); return [o.id, pts.reduce(([x,y],[u,v]) => [x+u/pts.length,y+v/pts.length],[0,0])]; }));
    for (const link of row.links) {
      const verified = link.status === "HUMAN_VERIFIED";
      const points = [link.fruit,link.calyx,link.pedicel].map(id => centers.get(id)).filter(Boolean);
      traceLine(verified && link.proposal?.chain ? link.proposal.chain : points, verified ? "#54f19c" : "#d1d9de", ratio);
    }
    if (!blindReview()) for (const p of availableProposals(row)) traceLine(p.chain, "#fbbe63", ratio, true);
  }
  function drawAIMasks(ratio) {
    if (blindReview()) return;
    for (const proposal of maskProposals.filter(p => p.method === $("maskMethod").value)) {
      ctx.save();
      ctx.beginPath();
      for (const ring of [...proposal.polygons, ...(proposal.holes || [])]) {
        ring.forEach(([x,y], i) => i ? ctx.lineTo(x,y) : ctx.moveTo(x,y));
        ctx.closePath();
      }
      ctx.lineWidth = 2 * ratio;
      ctx.strokeStyle = "#e8a9ff";
      ctx.fillStyle = "#b569d34d";
      ctx.setLineDash([5 * ratio, 4 * ratio]);
      ctx.fill("evenodd");
      ctx.stroke();
      ctx.restore();
    }
  }
  function renderProgress() {
    const images = doc.images;
    const audited = Object.values(auditRows);
    const count = fn => images.filter(fn).length;
    const sum = fn => images.reduce((total, row) => total + fn(row), 0);
    const recordedPart = link => Boolean(link.calyx || link.pedicel);
    const auditCount = status => audited.reduce((total, row) => total + row.outcomes.filter(o => o.status === status).length, 0);
    const counts = [
      ["Toàn bộ", images.length, sum(row => row.objects.length), sum(row => row.links.filter(recordedPart).length)],
      ["Nhãn nguồn (SOURCE_ANNOTATED)", baselines.size, [...baselines.values()].reduce((n, row) => n + row.objects.length, 0), null],
      ["Đã xem ảnh", count(row => row.viewed === true), null, null],
      ["Đã duyệt polygon", count(row => row.polygons_reviewed === true), sum(row => row.objects.filter(o => o.review_decision === "accepted").length), null],
      ["Đã rà soát liên kết (HUMAN_VERIFIED)", count(row => row.links_verified === true), null, sum(row => row.links.filter(l => recordedPart(l) && l.status === "HUMAN_VERIFIED").length)],
      ["Đã kiểm toàn ảnh", count(complete), null, null],
      ...(v64 ? [["Cờ kiểm toàn ảnh trong JSON gốc/nháp",count(r=>r.whole_image_reviewed===true),null,null]] : []),
      ["Seed · người dùng xác nhận đã duyệt", seedAudit.size, null, null],
      ["Seed · đạt kiểm tra schema", [...seedAudit.values()].filter(row => row.schema_complete).length, null, null],
      ["Bản cũ đánh dấu kiểm ảnh", count(row => row.reviewed === true && !complete(row)), null, sum(row => row.links.filter(l => recordedPart(l) && !l.status).length)],
      ["Đề xuất từ audit nguồn (AUTO_PROPOSED)", audited.filter(r => r.proposals.length).length, Object.values(maskCounts).reduce((n, value) => n + value, 0), auditCount("AUTO_PROPOSED")],
      ["Mơ hồ theo audit nguồn (AMBIGUOUS)", audited.filter(r => r.outcomes.some(o => o.status === "AMBIGUOUS")).length, null, auditCount("AMBIGUOUS")],
      ["Từ chối theo audit nguồn (REJECTED)", audited.filter(r => r.outcomes.some(o => o.status === "REJECTED")).length, null, auditCount("REJECTED")],
      ["Người duyệt đã loại", count(row => row.rejected_objects?.length || row.association_rejections?.length), sum(row => row.rejected_objects?.length || 0), sum(row => row.association_rejections?.length || 0)],
      ["Có trong train đã xuất", count(inTraining), null, null],
    ];
    const table = create("table");
    const headers = table.createTHead().insertRow();
    for (const header of ["Trạng thái", "Ảnh", "Mask", "Liên kết"]) {
      const cell = create("th",header); cell.scope = "col"; headers.append(cell);
    }
    const body = table.createTBody();
    for (const [caption,...values] of counts) {
      const row = body.insertRow();
      const heading = create("th",caption); heading.scope = "row"; row.append(heading);
      values.forEach(value => row.insertCell().textContent = value ?? "—");
    }
    $("progress").replaceChildren(table);
  }
  function renderStatus() {
    const row = item();
    for (const [id, field] of Object.entries(reviewFields)) $(id).checked = row[field] === true;
    $("reviewed").checked = complete(row);
    const seed = seedAudit.get(row.id);
    $("legacyReview").textContent = seed ? `Seed đã được người dùng duyệt · ${seed.schema_complete ? "Đạt kiểm tra schema" : "Còn hạn chế về nhãn hoặc liên kết"}.`
      : (row.reviewed && !complete(row) ? "Bản cũ đánh dấu đã kiểm ảnh." : "");
    const edits = historyFor(row);
    $("undoEdit").disabled = !edits.past.length;
    $("redoEdit").disabled = !edits.future.length;
    renderProgress();
  }
  function renderProposals() {
    const row = item();
    const proposals = blindReview() ? [] : availableProposals(row);
    const result = associationResult(row);
    const outcomes = result?.outcomes || [];
    $("proposalPanel").hidden = blindReview() || !result;
    $("proposalSeenLabel").hidden = !proposals.length;
    $("acceptProposals").hidden = !proposals.length;
    $("acceptProposals").disabled = !$("proposalSeen").checked;
    $("proposals").replaceChildren();
    for (const p of proposals) {
      const line = create("div");
      line.className = "row proposal";
      const reject = create("button", "Loại đề xuất");
      reject.onclick = () => {
        if (!requireReviewer()) return;
        const before = snapshot(row);
        (row.association_rejections ||= []).push({...p,status:"REJECTED",rejected_by:row.reviewer,rejected_at:new Date().toISOString()});
        changed(before,"REJECT_ASSOCIATION");
        $("proposalSeen").checked = false;
        renderProposals(); draw();
      };
      line.append(create("span", [p.fruit,p.calyx,p.pedicel].join(" → ")), reject,
        create("small", `AUTO_PROPOSED · ${p.confidence?.toFixed(2) || "Liên kết 2D"} · ${p.reason_codes.join(" · ")}`));
      $("proposals").append(line);
    }
    for (const outcome of outcomes.filter(o => ["AMBIGUOUS","REJECTED"].includes(o.status) && !row.links.some(l => l.fruit === o.fruit))) {
      $("proposals").append(create("p", `${outcome.fruit} · ${outcome.status} · ${outcome.reason_codes.join(" · ")}`));
    }
    if (!proposals.length && !$("proposals").childNodes.length) $("proposals").append(create("p", "Chưa có đề xuất áp dụng cho ảnh này."));
  }
  function refreshRow() {
    const row = item();
    for (const key of ["reviewer","group","notes"]) $(key).value = row[key] || (v64 && key==="reviewer" ? localStorage.getItem("totet-v64-reviewer") || "TOTET" : "");
    if (!row.objects.some(o => o.id === selected)) selected = "";
    if (!row.objects.some(o => o.id === heldFruit)) heldFruit = "";
    renderLists(); renderTags(); renderStatus(); renderReviewDetails(); draw();
  }
  function renderLists() {
    const row = item();
    $("objects").replaceChildren();
    for (const obj of row.objects) {
      const line = create("div");
      line.className = "row";
      const target = create("span", names[obj.label] + " · " + obj.id);
      target.style.color = colors[obj.label];
      const focus = create("button", selected === obj.id ? "Đã chọn" : "Chọn");
      focus.onclick = () => { selected = obj.id; renderLists(); draw(); };
      const accept = create("button", obj.review_decision === "accepted" ? "Đã nhận" : "Chấp nhận");
      accept.disabled = obj.review_decision === "accepted";
      accept.onclick = () => {
        if (!requireReviewer()) return;
        const before = snapshot(row);
        obj.review_decision = "accepted"; obj.reviewed_by = row.reviewer;
        changed(before,"ACCEPT_POLYGON",["reviewed"]); renderLists();
      };
      const remove = create("button", "Xóa");
      remove.onclick = () => {
        if (!requireReviewer()) return;
        const before = snapshot(row);
        (row.rejected_objects ||= []).push({...obj,rejected_by:row.reviewer,rejected_at:new Date().toISOString()});
        row.objects = row.objects.filter(o => o.id !== obj.id);
        const removed = row.links.filter(link => [link.fruit, link.calyx, link.pedicel].includes(obj.id));
        if (removed.length) (row.superseded_links ||= []).push(...removed);
        row.links = row.links.filter(link => !removed.includes(link));
        changed(before,"REMOVE_POLYGON",["reviewed","polygons_reviewed","links_verified"]);
        refreshRow();
      };
      if (v64) line.append(fragmentCheckbox(obj));
      line.append(target, focus, accept, remove);
      $("objects").append(line);
    }
    $("links").replaceChildren();
    for (const fruit of row.objects.filter(o => o.label === "fruit")) {
      const link = row.links.find(l => l.fruit === fruit.id);
      const line = create("div");
      line.className = "row";
      const confirmed = create("select");
      confirmed.setAttribute("aria-label", "Mức thấy cuống " + fruit.id);
      options(confirmed, [["","Chưa duyệt"], ...Object.entries(states)]);
      confirmed.value = link?.visibility || "";
      const choosePart = (name) => {
        const part = create("select");
        part.setAttribute("aria-label", names[name] + " của " + fruit.id);
        options(part, [["","Không gán " + names[name]], ...row.objects.filter(o => o.label === name && !row.links.some(l => l.fruit !== fruit.id && l[name] === o.id)).map(o => [o.id, names[name] + " · " + o.id])]);
        part.value = link?.[name] || "";
        return part;
      };
      const calyx = choosePart("calyx");
      const pedicel = choosePart("pedicel");
      pedicel.disabled = confirmed.value !== "visible";
      const saveLink = () => {
        if (!requireReviewer()) return renderLists();
        const before = snapshot(row);
        if (confirmed.value !== "visible") pedicel.value = "";
        const revised = {fruit:fruit.id, calyx:calyx.value || null, pedicel:pedicel.value || null, visibility:confirmed.value};
        replaceLink(row, link, confirmed.value ? markLink(revised) : null);
        changed(before,"EDIT_LINK",["reviewed","links_verified"]);
        $("proposalSeen").checked = false;
        renderLists(); renderProposals(); draw();
      };
      confirmed.onchange = calyx.onchange = pedicel.onchange = saveLink;
      line.append(create("span", fruit.id), confirmed, calyx, pedicel);
      if (link) line.append(create("small", link.status || "Bản cũ"));
      if (v64 && link) appendAnatomy(line,row,link);
      $("links").append(line);
    }
  }
  function renderTags() {
    $("tags").replaceChildren();
    for (const [key, label] of Object.entries(featureLabels)) {
      const wrap = create("label");
      const input = create("input");
      input.type = "checkbox";
      input.checked = item().tags.includes(key);
      input.onchange = () => {
        const row = item(), before = snapshot(row);
        row.tags = row.tags.filter(k => k !== key);
        if (input.checked) row.tags.push(key);
        changed(before,"EDIT_IMAGE_TAG",["reviewed"]);
      };
      wrap.append(input, document.createTextNode(label + " "));
      $("tags").append(wrap);
    }
  }
  let rowFlags = new Map(), rowSplits = new Map();
  let heldFruit = "";
  function markLink(link) {
    if (link.visibility === "ambiguous") return {...link,status:"AMBIGUOUS"};
    if (!link.visibility || (link.visibility === "visible") !== Boolean(link.pedicel)) return link;
    return {...link,...(v64 ? {association_status:link.visibility==="visible"?"CONFIRMED_2D":"NO_CONFIRMED_PEDICEL",attachment_visibility:link.attachment_visibility || "unknown",pedicel_completeness:link.pedicel_completeness || "unknown",skeleton_validity:link.skeleton_validity || "UNVERIFIED",cut_geometry_validity:"UNVERIFIED"} : {}),status:"HUMAN_VERIFIED",verified_by:item().reviewer,verified_at:new Date().toISOString()};
  }
  function replaceLink(row, previous, revised) {
    if (previous) {
      (row.superseded_links ||= []).push(previous);
      row.links = row.links.filter(l => l !== previous);
    }
    if (revised) row.links.push(revised);
  }
  $("holdFruit").onclick = () => {
    if (!bitmap || !item().objects.some(o=>o.id===selected && o.label==="fruit")) return notify("Chọn polygon quả trước.");
    heldFruit = selected;
    $("pairInfo").textContent = heldFruit + " · Chọn đúng đài hoặc cuống rồi bấm Gán.";
  };
  $("pair").onclick = () => {
    const part = item().objects.find(o=>o.id===selected);
    if (!bitmap || !heldFruit || !item().reviewer.trim() || !["pedicel","calyx"].includes(part?.label)) return notify("Cần tên người duyệt, quả đang giữ và đài hoặc cuống đã chọn.");
    if (!item().objects.some(o=>o.id===heldFruit)) return notify("Chọn lại polygon quả.");
    if (item().links.some(l=>l.fruit!==heldFruit && l[part.label]===part.id)) return notify("Phần này đã được gán cho quả khác.");
    const row = item(), before = snapshot(row);
    const previous = row.links.find(l => l.fruit === heldFruit);
    const link = {fruit:heldFruit,calyx:previous?.calyx || null,pedicel:previous?.pedicel || null,visibility:previous?.visibility || ""};
    link[part.label]=part.id;
    if (part.label==="pedicel") link.visibility="visible";
    replaceLink(row, previous, markLink(link));
    changed(before,"PAIR_PART",["reviewed","links_verified"]);
    $("proposalSeen").checked = false;
    renderLists(); renderProposals(); draw(); $("pairInfo").textContent = heldFruit+" ↔ "+part.id;
  };
  function renderReviewDetails() {
    const row = item();
    const currentAudit = blindReview() ? null : auditFor(row);
    if (v64) $("coverageCheck").checked=Boolean(row.coverage_rechecked_by);
    const seed = seedAudit.get(row.id);
    const training = inTraining(row) ? trainingRows[row.id] : [];
    const flags = blindReview() ? [] : (rowFlags.get(row.original_name) || []);
    $("issue").textContent = [...(issues.get(row.id) || []), ...flags, ...(currentAudit?.flags || []),
      ...(training || []), ...(seed?.issue ? ["Kiểm tra schema bản seed: " + seed.issue] : [])].join(" · ");
    $("suggest").disabled = blindReview() || Boolean(seed);
    $("batchSuggest").disabled = blindReview();
    if (blindReview() && ["ai","compare"].includes($("maskLayer").value)) $("maskLayer").value = "edited";
    for (const option of $("maskLayer").options) {
      if (["ai","compare"].includes(option.value)) option.disabled = blindReview();
    }
    renderProposals();
  }
  async function show() {
    if (!doc || position === undefined || (!files.size && !serverImages)) return;
    const id = ++generation;
    if (v64) resetRefinement();
    const row = item();
    bitmap = null;
    if (imageURL) URL.revokeObjectURL(imageURL);
    $("workspace").hidden = false;
    $("index").value = position;
    $("imageinfo").textContent = [row.original_name, rowSplits.get(row.original_name), row.width + " × " + row.height].filter(Boolean).join(" · ");
    pending = [];
    heldFruit=""; $("pairInfo").textContent="";
    selected = "";
    maskProposals = [];
    $("proposalSeen").checked = false;
    $("maskStatus").textContent = "";
    $("maskMethodField").hidden = true;
    canvas.width = 1;
    canvas.height = 1;
    refreshRow();
    const file = serverImages ? await getBlob((v64?"/v64-review-image/":"/review-image/") + encodeURIComponent(row.id)) : files.get(row.image.split("/").at(-1));
    if (!file) return notify("Thiếu ảnh " + row.image);
    const hex = await digest(await file.arrayBuffer());
    if (id !== generation) return;
    if (hex !== row.image_sha256) return notify("SHA256 sai cho ảnh " + row.image);
    imageURL = URL.createObjectURL(file);
    const image = new Image();
    image.src = imageURL;
    try { await image.decode(); } catch { if (id === generation) notify("Lỗi giải mã ảnh."); return; }
    if (id !== generation) return;
    if (image.width !== row.width || image.height !== row.height) return notify("Kích thước ảnh không khớp.");
    bitmap = image;
    canvas.width = row.width;
    canvas.height = row.height;
    zoom();
    notify("Ảnh " + (position + 1) + " / " + doc.images.length + " · Đã kiểm toàn ảnh " + doc.images.filter(complete).length);
    if (["ai","compare"].includes($("maskLayer").value)) await loadMasks();
  }
  async function getBlob(url) {
    const res = await fetch(url);
    if (!res.ok) throw Error("Không đọc được " + url + " (" + res.status + ")");
    return res.blob();
  }
  async function getJSON(url, request) {
    const response = await fetch(url, request);
    if (response.ok) return response.json();
    const detail = await response.json().catch(() => ({}));
    throw Error(detail.error || `Không đọc được ${url} (${response.status})`);
  }
  async function openDoc(blob) {
    const bytes = await blob.arrayBuffer();
    const parsed = JSON.parse(new TextDecoder().decode(bytes));
    if (parsed.version !== 1 || !parsed.images?.length) throw Error("Sai cấu trúc review JSON.");
    docKey = await digest(bytes);
    reviewSourceKey = docKey;
    doc = {...parsed};
    if (v64) doc.annotation_contract="TOTET_V64";
    baselines = new Map(parsed.images.map(row => [row.id, row]));
    let startingRows = parsed.images;
    skippedPriority.clear();
    if (v64 && serverImages) {
      const snapshotBytes = await (await getBlob("/review-v64-snapshot")).arrayBuffer();
      const imported = JSON.parse(new TextDecoder().decode(snapshotBytes));
      if (imported.images.length !== baselines.size || imported.images.some(r=>!baselines.has(r.id)||!sameIdentity(r,baselines.get(r.id)))) throw Error("Sai định danh bản duyệt.");
      startingRows = imported.images;
      docKey = "v64-" + await digest(snapshotBytes);
    }
    history = new Map();
    changedGeometry = new Set();
    latestSuggestions = new Map();
    let drafts = new Map();
    try {
      db ||= await database();
      const rows = await new Promise((resolve, reject) => {
        const req = db.transaction("rows").objectStore("rows").getAll(IDBKeyRange.bound([docKey, ""], [docKey, "\uffff"]));
        req.onsuccess = () => resolve(req.result); req.onerror = () => reject(req.error);
      });
      drafts = new Map(rows.filter(r => baselines.has(r.id) && sameIdentity(r.row, baselines.get(r.id))).map(r => [r.id, r.row]));
      history = new Map(rows.filter(r => drafts.has(r.id) && r.history).map(r => [r.id,r.history]));
      $("draftStatus").textContent = rows.length ? "Đã khôi phục bản nháp của " + rows.length + " ảnh." : "";
    } catch { db = null; $("draftStatus").textContent = "Trình duyệt không lưu được bản nháp. Hãy xuất JSON."; }
    startingById=new Map(startingRows.map(r=>[r.id,r]));
    doc.images = startingRows.map(r => drafts.get(r.id) || structuredClone(r));
    for (const row of doc.images) trackGeometry(row);
    $("filter").value = previousFilter = "all";
    populate();
    const requestedAnchor = new URLSearchParams(location.search).get("image");
    const anchor = requestedAnchor || (v64 ? doc.images.find(r => !complete(r) && !independentIDs.has(r.id) && /cần gộp thành một instance/i.test(r.notes) && !r.instance_history?.length)?.id : null);
    position = positions.find(i => doc.images[i].id === anchor || doc.images[i].original_name === anchor) ?? positions[0];
    $("save").disabled = false;
    $("merge").disabled = $("mergeSeed").disabled = false;
    await show();
  }
  const sameIdentity = (a, b) => editableIdentity.every(field => a[field] === b[field]);
  function validImport(row) {
    if (!Array.isArray(row.objects) || !Array.isArray(row.tags) || !Array.isArray(row.links) || typeof row.reviewer !== "string") return false;
    return row.objects.every(o => typeof o.id === "string" && Object.hasOwn(names, o.label) && (v64 || !o.parts) && outlines(o).every(r => Array.isArray(r) && r.length>=3 && r.every(point => Array.isArray(point) && point.length === 2 && point.every(Number.isFinite)))) &&
      row.links.every(l => typeof l.fruit === "string" && typeof l.visibility === "string");
  }
  async function mergeReview(blob) {
    if (!doc || merging) return;
    merging = true;
    const original = doc;
    try {
      const bytes = await blob.arrayBuffer();
      const incoming = JSON.parse(new TextDecoder().decode(bytes));
      if (original !== doc) return;
      if (incoming.version !== doc.version || !sameValue(incoming.source,doc.source) || !Array.isArray(incoming.images)) {
        throw Error("JSON gộp phải cùng nguồn và phiên bản với bản đang duyệt.");
      }
      const seeds = new Map();
      for (const row of incoming.images) {
        const baseline = baselines.get(row.id);
        if (seeds.has(row.id) || !baseline || !sameIdentity(row,baseline) || !validImport(row)) {
          throw Error("Không gộp vì ID, SHA, kích thước hoặc nhãn ảnh không hợp lệ: " + row.id);
        }
        seeds.set(row.id,row);
      }
      const updates = [], conflicts = [];
      const inputSha = await digest(bytes);
      if (original !== doc) return;
      doc.images = doc.images.map(current => {
        const seed = seeds.get(current.id), baseline = baselines.get(current.id);
        if (!seed || sameValue(seed,baseline) || sameValue(seed,current)) return current;
        if (v64 && serverImages) {
          if (rowSplits.get(current.original_name)==="test") return current;
          const start=startingById.get(current.id);
          if (sameValue(start,seed)) return current;
          const prior=start?.review_history || [], incomingHistory=seed.review_history || [];
          if (!sameValue(current,start) || !sameValue(incomingHistory.slice(0,prior.length),prior) ||
              (start && !sameValue(start,baseline) && incomingHistory.length<=prior.length)) {
            conflicts.push(current.id);return current;
          }
          noteChange(seed,snapshot(current),"IMPORT_REVIEW_JSON");
          seed.review_history.at(-1).input_sha256=inputSha;updates.push(seed);return seed;
        }
        const {review_history, ...content} = current;
        if (sameValue(content,seed)) return current;
        if (!sameValue(content,baseline)) { conflicts.push(current.id); return current; }
        if (review_history) seed.review_history = [...review_history, ...(seed.review_history || [])];
        noteChange(seed,snapshot(current),"IMPORT_REVIEW_JSON");
        seed.review_history.at(-1).input_sha256 = inputSha;
        updates.push(seed);
        return seed;
      });
      persist(updates);
      $("mergeStatus").textContent = `Đã gộp ${updates.length} ảnh. Giữ bản nháp hiện có ở ${conflicts.length} ảnh trùng sửa${conflicts.length ? " · " + conflicts.join(", ") : ""}.`;
      if (bitmap) refreshRow();
    } catch (e) {
      $("mergeStatus").textContent = e.message;
    } finally { merging = false; }
  }
  $("merge").onchange = async event => {
    if (event.target.files.length) await mergeReview(event.target.files[0]);
    event.target.value = "";
  };
  $("mergeSeed").onclick = async () => {
    if (merging) return;
    $("mergeSeed").disabled = true;
    try { await mergeReview(await getBlob("/review-seed")); }
    catch (e) { $("mergeStatus").textContent = e.message; }
    finally { $("mergeSeed").disabled = false; }
  };
  $("review").onchange = async event => {
    if (!event.target.files.length) return;
    if (!mayLeave()) { event.target.value = ""; return; }
    if (v64 && serverImages) {await mergeReview(event.target.files[0]);event.target.value="";return;}
    serverImages = false; issues.clear(); rowFlags.clear(); rowSplits.clear(); $("splitField").hidden = true;
    auditRows = {}; trainingRows = {}; seedAudit.clear(); independentIDs.clear(); maskCounts = {}; batchOn = false;
    serverAssistance = false; $("assistanceControls").hidden = $("mergeSeed").hidden = true;
    try { await openDoc(event.target.files[0]); } catch (e) { notify(e.message); }
  };
  $("files").onchange = async event => {
    files = new Map(Array.from(event.target.files, f => [f.name, f]));
    serverImages = false;
    await show();
  };
  for (const key of ["reviewer","group","notes"]) {
    let editing;
    const update = event => {
      const row = item(), value = event.target.value.trim() || (key === "group" ? null : "");
      if (value === row[key]) return;
      const before = editing === row ? null : snapshot(row);
      row[key] = value;
      if (v64 && key==="reviewer" && value) localStorage.setItem("totet-v64-reviewer",value);
      editing = row;
      if (before) changed(before,"EDIT_" + key.toUpperCase());
      else persist();
    };
    $(key).oninput = update;
    $(key).onchange = update;
    $(key).onblur = () => { editing = null; };
  }
  for (const [id,field] of Object.entries(reviewFields)) $(id).onchange = async event => {
    const row = item(), checked = event.target.checked;
    if (checked && (!requireReviewer() || pending.length)) {
      if (pending.length) notify("Đóng hoặc bỏ nét đang vẽ trước khi xác nhận.");
      return renderStatus();
    }
    if (checked && id === "reviewed" && ![row.viewed,row.polygons_reviewed,row.links_verified].every(Boolean)) {
      notify("Xác nhận đã xem ảnh, duyệt polygon và rà soát liên kết trước.");
      return renderStatus();
    }
    if (checked && id === "linksVerified" && row.links.some(l => !l.visibility || (l.visibility === "visible") !== Boolean(l.pedicel))) {
      notify("Chọn độ nhìn thấy và gán cuống cho các liên kết thấy rõ.");
      return renderStatus();
    }
    if (v64 && checked && ((["reviewed","polygonsReviewed"].includes(id) && !geometryOK(row)) ||
        (["reviewed","linksVerified"].includes(id) && !linksOK(row)) ||
        (id==="reviewed" && row.links.some(l => l.status!=="HUMAN_VERIFIED" || !l.verified_by)))) {
      notify("Còn polygon chưa chấp nhận, phần giải phẫu chưa gán hoặc cuống thiếu nhãn."); return renderStatus();
    }
    if (v64 && checked && id==="reviewed") {
      const submitted=JSON.stringify(row);
      try {
        const result=await getJSON("/v64-check/"+row.id,{method:"POST",headers:{"Content-Type":"application/json"},body:submitted});
        if (item()!==row || JSON.stringify(row)!==submitted) return renderStatus();
        if (result.errors.length) { notify(result.errors.join(" · ")); return renderStatus(); }
      } catch(e) { notify(e.message); return renderStatus(); }
    }
    const before = snapshot(row);
    row[field] = checked;
    if (id === "reviewed") row.reviewed = checked;
    if (id !== "reviewed" && !checked && row.whole_image_reviewed) row.reviewed = row.whole_image_reviewed = false;
    if (id === "linksVerified" && checked) row.links = row.links.map(l => l.status === "HUMAN_VERIFIED" || (l.status && !v64) ? l : markLink(l));
    changed(before,"SET_" + field.toUpperCase());
    refreshRow();
  };
  $("index").onchange = () => { if (mayLeave()) { position = Number($("index").value); show(); } else $("index").value=position; };
  $("prev").onclick = () => move(-1);
  $("next").onclick = () => move(1);
  let previousFilter = "all";
  $("split").onchange = () => {
    if (!mayLeave()) {
      $("split").value = rowSplits.get(item().original_name) === "test" ? "test" : "development";
      return;
    }
    $("filter").value = previousFilter = "all";
    populate();
    position = positions[0];
    show();
  };
  $("filter").onchange = () => {
    if (!mayLeave()) { $("filter").value = previousFilter; return; }
    populate();
    if (!positions.length) { $("filter").value = previousFilter; populate(); $("index").value = position; return notify("Không có ảnh khớp bộ lọc."); }
    previousFilter = $("filter").value;
    if (!positions.includes(position)) position = positions[0];
    show();
  };
  async function loadAssistance(batch, interactive) {
    const selectedDoc = doc;
    try {
      if (interactive) $("assistStatus").textContent = "Đang nạp kết quả quét nguồn…";
      const report = await getJSON("/review-assistance");
      if (selectedDoc !== doc || report.source_sha256 !== reviewSourceKey) return;
      auditRows = report.images;
      trainingRows = report.published_training;
      seedAudit = new Map((report.seed_audit || []).map(row => [row.id,row]));
      independentIDs = new Set(report.independent_ids || []);
      maskCounts = report.mask_counts || {};
      assistMethod = report.method;
      batchOn ||= batch;
      const source = report.summary;
      if (interactive && batch) {
        const pool = Object.values(auditRows).filter(row => !seedAudit.has(row.id));
        const count = pool.reduce((n,row) => n + row.proposals.length,0);
        $("assistStatus").textContent = `Đã nạp ${count} đề xuất trong ${pool.length} ảnh ngoài seed. Chỉ xác nhận từng ảnh sau khi xem.`;
      }
      if (interactive && !batch) $("assistStatus").textContent = `Đã quét ${source.images} ảnh nguồn · ${source.images - seedAudit.size} ảnh ngoài seed.`;
      if (bitmap) {
        $("proposalSeen").checked = false;
        renderStatus(); renderReviewDetails(); draw();
      }
    } catch (e) {
      if (selectedDoc === doc && interactive) $("assistStatus").textContent = e.message;
    }
  }
  $("scan").onclick = () => loadAssistance(false,true);
  $("batchSuggest").onclick = () => loadAssistance(true,true);
  $("suggest").onclick = async () => {
    if (!bitmap || blindReview() || seedAudit.has(item().id) || pending.length) return;
    const row = item(), selectedDoc = doc;
    const snapshot = {objects:structuredClone(geometry(row)),links:decisionLinks(row)};
    $("suggest").disabled = true;
    $("assistStatus").textContent = "Đang kiểm tra hình học ảnh hiện tại…";
    try {
      const result = await getJSON((v64 ? "/v64-assist/" : "/review-suggest/") + encodeURIComponent(row.id), {
        method:"POST", headers:{"Content-Type":"application/json"},
        body:JSON.stringify({...snapshot,mode:"association",image_sha256:row.image_sha256})
      });
      if (selectedDoc !== doc || result.id !== row.id || result.image_sha256 !== row.image_sha256) return;
      latestSuggestions.set(row.id,{...snapshot,result});
      if (item() === row) {
        $("proposalSeen").checked = false;
        $("assistStatus").textContent = `Ảnh hiện tại · ${blindReview() ? 0 : availableProposals(row).length} đề xuất có thể xem.`;
        renderProposals(); draw();
      }
    } catch (e) { if (selectedDoc === doc && item() === row) $("assistStatus").textContent = e.message; }
    finally { if (selectedDoc === doc) $("suggest").disabled = blindReview() || seedAudit.has(item().id); }
  };
  $("proposalSeen").onchange = () => $("acceptProposals").disabled = !$("proposalSeen").checked;
  $("acceptProposals").onclick = () => {
    if (!$("proposalSeen").checked || blindReview() || !requireReviewer() || pending.length) return;
    const row = item(), candidates = availableProposals(row);
    const occupied = new Set(row.links.flatMap(l => [l.fruit,l.calyx,l.pedicel]).filter(Boolean));
    const proposals = candidates.filter(p => {
      const keys = [p.fruit,p.calyx,p.pedicel];
      if (keys.some(key => occupied.has(key))) return false;
      keys.forEach(key => occupied.add(key));
      return true;
    });
    if (!proposals.length) return;
    const before = snapshot(row);
    for (const {fruit,calyx,pedicel,visibility,...proposal} of proposals) {
      row.links.push(markLink({fruit,calyx,pedicel,visibility,proposal:{...proposal,method:assistMethod || "/review-suggest"}}));
    }
    $("proposalSeen").checked = false;
    changed(before,"ACCEPT_ASSOCIATION_PROPOSALS",["reviewed","links_verified"]);
    refreshRow();
  };
  $("acceptPolygons").onclick = () => {
    if (!requireReviewer() || pending.length) return;
    if ($("maskLayer").value !== "edited") return notify("Chuyển về Bản đang duyệt trước khi chấp nhận polygon.");
    const row = item(), before = snapshot(row);
    for (const object of row.objects) {
      if (object.review_decision === "accepted") continue;
      object.review_decision = "accepted";
      object.reviewed_by = row.reviewer;
    }
    row.polygons_reviewed = true;
    changed(before,"ACCEPT_VISIBLE_POLYGONS",["reviewed"]);
    renderLists();
  };
  $("nextHard").onclick = () => {
    if (!mayLeave()) return;
    const active = positions.indexOf(position);
    const ordered = [...positions.slice(active+1),...positions.slice(0,active)];
    if (v64) {
      const pending=ordered.filter(i=>!complete(doc.images[i]) && !seedAudit.has(doc.images[i].id) &&
        (!independentIDs.has(doc.images[i].id) || $("filter").value==="independent"));
      const rank = i => { const r=doc.images[i];return (r.notes ? 20 : 0) + Math.min(10,riskOf(r)) + (isMissing(r)?2:0); };
      skippedPriority.add(item().id);
      if (pending.length && pending.every(i=>skippedPriority.has(doc.images[i].id))) skippedPriority.clear();
      pending.sort((a,b)=>Number(skippedPriority.has(doc.images[a].id))-Number(skippedPriority.has(doc.images[b].id)) || rank(b)-rank(a));
      if (!pending.length) return notify("Đã hết ảnh ưu tiên trong bộ lọc.");
      position=pending[0];show();return;
    }
    const next = ordered.find(i => !complete(doc.images[i]) && !seedAudit.has(doc.images[i].id) && (blindReview() ||
      riskOf(doc.images[i]) >= 3 || issues.has(doc.images[i].id) || isMissing(doc.images[i]) || isCompeting(doc.images[i])) && (!v64 || blindReview() || !independentIDs.has(doc.images[i].id)));
    if (next === undefined) return notify("Không còn ca khó tiếp theo trong bộ lọc này.");
    position = next;
    show();
  };
  function describeMaskLayer() {
    const active = maskProposals.filter(p => p.method === $("maskMethod").value);
    $("maskStatus").textContent = active.length ? `${active.length} mask đề xuất · Nét tím đứt${active.some(p => p.prompt_origin === "seed") ? " · Một số prompt lấy từ polygon đã sửa trong seed" : ""}.` : "Ảnh này chưa có mask AI để so sánh.";
  }
  async function loadMasks() {
    const id = generation, row = item();
    if (!serverAssistance || blindReview()) {
      describeMaskLayer();
      return;
    }
    try {
      const {proposals} = await getJSON("/review-masks/" + encodeURIComponent(row.id));
      if (id !== generation || row.id !== item().id || !["ai","compare"].includes($("maskLayer").value)) return;
      maskProposals = proposals.filter(p => p.image_sha256 === row.image_sha256);
      const previous = $("maskMethod").value;
      const methods = [...new Set(maskProposals.map(p => p.method))];
      options($("maskMethod"),methods.map(m => [m,m]));
      if (methods.includes(previous)) $("maskMethod").value = previous;
      $("maskMethodField").hidden = !methods.length;
      describeMaskLayer(); draw();
    } catch (e) { if (id === generation) $("maskStatus").textContent = e.message; }
  }
  $("maskLayer").onchange = () => {
    $("maskMethodField").hidden = true;
    $("maskStatus").textContent = "";
    if (["ai","compare"].includes($("maskLayer").value)) loadMasks();
    draw();
  };
  $("maskMethod").onchange = () => { describeMaskLayer(); draw(); };
  $("showLinks").onchange = draw;
  $("undoEdit").onclick = () => restoreEdit(false);
  $("redoEdit").onclick = () => restoreEdit(true);
  $("zoom").oninput = zoom;
  $("label").onchange = draw;
  function xy(event) {
    const rect = canvas.getBoundingClientRect();
    return [Math.min(canvas.width, Math.max(0, (event.clientX-rect.left)*canvas.width/rect.width)),
            Math.min(canvas.height, Math.max(0, (event.clientY-rect.top)*canvas.height/rect.height))];
  }
  canvas.onpointerdown = event => {
    if (!bitmap) return;
    const [x,y] = xy(event), tool = $("tool").value;
    if (v64 && capturePrompt(x,y)) return;
    canvas.setPointerCapture(event.pointerId);
    if (tool === "pan") { traceDrag = {pan:true, x:event.clientX, y:event.clientY, left:$("viewport").scrollLeft, top:$("viewport").scrollTop}; return; }
    if (tool !== "pan" && $("maskLayer").value !== "edited") return notify("Chuyển về Bản đang duyệt để chọn hoặc sửa polygon.");
    if (tool === "draw") { pending.push([x,y]); draw(); return; }
    if (tool === "vertex") {
      const obj = item().objects.find(o => o.id === selected);
      if (!obj) return notify("Chọn polygon trong danh sách trước khi dời đỉnh.");
      const vertices = outlines(obj).flatMap(ring => ring.map((p,i)=>({ring,i,p})));
      const distances = vertices.map(({p:[u,v]}) => Math.hypot(u-x,v-y));
      const distance = Math.min(...distances);
      if (distance <= 10 * canvas.width / canvas.clientWidth) traceDrag = {obj,...vertices[distances.indexOf(distance)], before:snapshot(item())};
      return;
    }
    const hits = item().objects.filter(o => {
      return outlines(o).some(r => {const p = new Path2D(); r.forEach(([u,v],i) => i ? p.lineTo(u,v) : p.moveTo(u,v)); p.closePath(); return ctx.isPointInPath(p,x,y);});
    });
    selected = hits.length ? hits[(hits.findIndex(o => o.id === selected)+1)%hits.length].id : "";
    renderLists(); draw();
  };
  canvas.onpointermove = event => {
    if (!traceDrag) return;
    if (traceDrag.pan) {
      $("viewport").scrollTo(traceDrag.left + traceDrag.x-event.clientX, traceDrag.top + traceDrag.y-event.clientY);
    } else {
      traceDrag.ring[traceDrag.i] = xy(event); delete traceDrag.obj.review_decision; delete traceDrag.obj.reviewed_by;
      traceDrag.edited = true; draw();
    }
  };
  canvas.onlostpointercapture = () => {
    if (traceDrag?.edited) {
      const row = item(), objectId = traceDrag.obj.id;
      row.links = row.links.map(link => {
        if (![link.fruit,link.calyx,link.pedicel].includes(objectId)) return link;
        (row.superseded_links ||= []).push(link);
        const {status, proposal, verified_by, verified_at, ...draft} = link;
        return draft;
      });
      changed(traceDrag.before,"MOVE_POLYGON_VERTEX",["reviewed","polygons_reviewed","links_verified"]);
      $("proposalSeen").checked = false;
      refreshRow();
    }
    traceDrag = null;
  };
  $("tool").onchange = draw;
  window.addEventListener("unhandledrejection", e => notify(e.reason?.message || "Lỗi đọc dữ liệu."));
  window.addEventListener("resize", zoom);
  document.onkeydown = e => {
    if (!doc) return;
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "s") { e.preventDefault(); $("save").click(); return; }
    if (!e.target.matches("input,textarea") && (e.ctrlKey || e.metaKey)) {
      if (e.key.toLowerCase() === "z") { e.preventDefault(); restoreEdit(e.shiftKey); }
      if (e.key.toLowerCase() === "y") { e.preventDefault(); restoreEdit(true); }
      return;
    }
    if (e.target.matches("input,select,textarea") || e.altKey || e.ctrlKey || e.metaKey) return;
    const keys = {ArrowLeft:"prev", ArrowRight:"next", j:"nextHard", Escape:"clear"};
    if (!e.target.matches("button")) keys.Enter = "finish";
    const tools = {v:"select",e:"vertex",d:"draw",h:"pan"};
    if (keys[e.key]) { e.preventDefault(); $(keys[e.key]).click(); }
    if (tools[e.key]) { $("tool").value = tools[e.key]; draw(); }
  };
  $("finish").onclick = () => {
    if (pending.length < 3) return notify("Cần ít nhất ba đỉnh.");
    if (v64 && !requireReviewer()) return;
    const row = item(), before = snapshot(row);
    row.objects.push({id:"o-" + crypto.randomUUID().slice(0, 8), label:$("label").value, points:pending,
      drawn_by:row.reviewer || null, drawn_at:new Date().toISOString()});
    changed(before,"DRAW_POLYGON",["reviewed","polygons_reviewed","links_verified"]);
    pending = []; $("proposalSeen").checked = false; refreshRow();
  };
  $("undo").onclick = () => { pending.pop(); draw(); };
  $("clear").onclick = () => { pending = []; draw(); };
  $("save").onclick = () => {
    if (pending.length) return notify("Đóng hoặc bỏ nét đang vẽ trước khi xuất JSON.");
    const href = URL.createObjectURL(new Blob([JSON.stringify(doc, null, 2) + "\n"], {type:"application/json"}));
    const a = create("a");
    a.href = href;
    a.download = "reviewed.json";
    a.click();
    setTimeout(() => URL.revokeObjectURL(href), 1000);
  };
  if (location.protocol === "http:" && (location.pathname === "/review" || v64)) window.addEventListener("DOMContentLoaded",async () => {
    notify("Đang tải polygon nguồn…");
    try {
      const {invalid_objects, flags, splits, assistance_available, seed_available} = await getJSON("/review-audit");
      for (const r of invalid_objects) issues.set(r.image,[...(issues.get(r.image)||[]),r.annotation + " · " + r.error]);
      rowFlags = new Map(Object.entries(flags));
      rowSplits = new Map(Object.entries(splits || {}));
      $("splitField").hidden = !new Set(rowSplits.values()).has("test");
      for (const flag of new Set([...rowFlags.values()].flat())) $("filter").add(new Option(flag,"flag:"+flag));
      if (v64) { $("split").value="development"; $("splitField").hidden=true; independentIDs = new Set((await getJSON("/review-assistance")).independent_ids || []); }
      serverImages = true;
      serverAssistance = Boolean(assistance_available);
      $("assistanceControls").hidden = !serverAssistance;
      $("mergeSeed").hidden = !seed_available;
      await openDoc(await getBlob("/review-doc"));
      if (serverAssistance) await loadAssistance(false,false);
    } catch (e) { notify(e.message); }
  });
