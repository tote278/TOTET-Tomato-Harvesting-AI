/* Explicit human choices only. No caption/model/ratio -> verdict mapping. */
((root,factory)=>{const api=factory();root.DomainTools=api;if(typeof module==='object')module.exports=api;})(globalThis,()=>{
  const stable=v=>JSON.stringify(v,(_,x)=>x&&typeof x==='object'&&!Array.isArray(x)?Object.fromEntries(Object.keys(x).sort().map(k=>[k,x[k]])):x);
  const text=v=>typeof v==='string'&&v.trim().length>0;
  const hash=async v=>[...new Uint8Array(await crypto.subtle.digest('SHA-256',new TextEncoder().encode(stable(v))))].map(v=>v.toString(16).padStart(2,'0')).join('');
  async function makeEvent(context,form,supersedes=null){
    if(!text(form.reviewer)||!text(form.notes)||!text(form.evidence)||form.attested!==true)throw Error('Nhập reviewer, notes, evidence và xác nhận đã tự xem.');
    if(!['FRUIT','IMAGE_OVERVIEW'].includes(form.scope)||!['ELONGATED_CANDIDATE','ROUND_OR_OTHER','UNCLEAR','OUT_OF_SCOPE'].includes(form.morphology)||
       !['YES','NO','UNKNOWN'].includes(form.size)||!['YES','NO','UNKNOWN'].includes(form.reference)||!['YES','NO','UNKNOWN'].includes(form.research)||!['REVIEWED','NEEDS_RECHECK'].includes(form.review_status))throw Error('Chọn tường minh mọi trạng thái; không có verdict mặc định.');
    if(!text(form.description))throw Error('Mô tả đối tượng/vùng review.');
    const roi=form.scope==='FRUIT'?form.roi:null,[w,h]=context.case.oriented_dimensions;
    if(form.scope==='FRUIT'&&(!Array.isArray(roi)||roi.length!==4||!roi.every(Number.isFinite)||!(0<=roi[0]&&roi[0]<roi[2]&&roi[2]<=w&&0<=roi[1]&&roi[1]<roi[3]&&roi[3]<=h)||form.one_fruit!==true||stable(roi)===stable([0,0,w,h])))throw Error('Khoanh và xác nhận đúng MỘT quả, không dùng toàn ảnh.');
    if(form.scope==='IMAGE_OVERVIEW'&&(!['UNCLEAR','OUT_OF_SCOPE'].includes(form.morphology)||form.size!=='UNKNOWN'||form.reference==='YES'))throw Error('Overview không kết luận morphology/kích thước cho các quả trong ảnh.');
    if(form.morphology==='ELONGATED_CANDIDATE'&&!text(form.morphology_evidence))throw Error('Cần evidence contour/hình thái thực sự nhìn thấy.');
    if(form.size==='YES'&&(!form.size_evidence?.artifact_sha256||!text(form.size_evidence.target_link)))throw Error('Size YES cần artifact thật đã upload/hash và giải thích gắn đúng quả.');
    const target_id=await hash({scope:form.scope,roi_xyxy_px:roi,source_sha256:context.binding.source_sha256});
    return {schema:'totet.v2.elongated_domain_observation_v1',event_id:crypto.randomUUID(),reviewed_utc:new Date().toISOString(),reviewer:form.reviewer.trim(),
      case_id:context.case_id,case_sha256:context.case_sha256,scope:form.scope,target:{target_id,roi_xyxy_px:roi,description:form.description.trim()},binding:context.binding,
      decision:{morphology:form.morphology,size_confirmation:form.size,morphology_evidence:form.morphology_evidence||'',size_evidence:form.size_evidence||null,
        reference_assessment:form.reference,research_interest:form.research},review_status:form.review_status,notes:form.notes,evidence:form.evidence,manual_inspection:true,
      single_fruit_confirmed:form.scope==='FRUIT',supersedes,training_authorized:false,coverage_approval:false,PROTOCOL_PENDING:true,READY_FOR_CUT:false};
  }
  async function importEnvelope(value,session,api,progress=()=>{}){
    const keys=['schema','gallery_sha256','synthetic_fixture','exported_utc','events','artifacts','training_authorized','PROTOCOL_PENDING','READY_FOR_CUT'];
    if(!value||stable(Object.keys(value).sort())!==stable(keys.sort())||value.schema!=='totet.v2.elongated_domain_export_v1'||value.gallery_sha256!==session.gallery_sha256||value.synthetic_fixture!==session.synthetic_fixture||value.training_authorized!==false||value.PROTOCOL_PENDING!==true||value.READY_FOR_CUT!==false||!Array.isArray(value.events)||!Array.isArray(value.artifacts)||value.artifacts.length>2000)throw Error('Export khác source/environment hoặc schema; chưa import.');
    const envelope={...value,artifacts:[]};if(new TextEncoder().encode(JSON.stringify(envelope)).length>16*1024*1024)throw Error('Decision payload quá lớn cho browser; dùng CLI --import-json.');
    for(let i=0;i<value.artifacts.length;i++){const a=value.artifacts[i];if(!a||a.schema!=='totet.v2.domain_evidence_artifact_v1'||a.synthetic_fixture!==session.synthetic_fixture||typeof a.data_base64!=='string'||a.data_base64.length>3*1024*1024)throw Error('Artifact sai environment/size.');
      const bytes=Uint8Array.from(atob(a.data_base64),c=>c.charCodeAt(0));const digest=[...new Uint8Array(await crypto.subtle.digest('SHA-256',bytes))].map(v=>v.toString(16).padStart(2,'0')).join('');if(digest!==a.sha256)throw Error('Artifact SHA mismatch.');
      progress(`Import artifact ${i+1}/${value.artifacts.length}; chưa commit observations.`);const stored=await api('/api/evidence',{filename:a.filename,data_base64:a.data_base64});if(stored.sha256!==a.sha256)throw Error('Stored artifact SHA mismatch.');}
    return api('/api/import',envelope);
  }
  return {makeEvent,importEnvelope,stable,accept:(filter,status)=>!filter||filter==='ALL'||filter===status};
});
