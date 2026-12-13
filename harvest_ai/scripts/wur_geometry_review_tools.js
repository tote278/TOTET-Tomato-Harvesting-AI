/* Pure focused-review operations. No sample approval, coverage or source edits. */
((root,factory)=>{const api=factory();root.WurGeometryReviewTools=api;if(typeof module==='object')module.exports=api;})(globalThis,()=>{
  const schema='wur_geometry_keypoint_reviews_v1';
  const verdicts=['GT_CORRECT','GT_INCORRECT','AMBIGUOUS','UNCLEAR'];
  const clone=value=>JSON.parse(JSON.stringify(value));
  const stable=value=>JSON.stringify(value,(_,v)=>v&&typeof v==='object'&&!Array.isArray(v)?Object.fromEntries(Object.keys(v).sort().map(k=>[k,v[k]])):v);
  const uuid=value=>typeof value==='string'&&/^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i.test(value);
  const timestamp=value=>typeof value==='string'&&/(Z|[+-]\d{2}:\d{2})$/.test(value)&&Number.isFinite(Date.parse(value));
  function resolve(manifest,query){
    if(manifest.schema!=='wur_geometry_focus_manifest_v1')throw Error('Unsupported focused bundle');
    const params=typeof query==='string'?new URLSearchParams(query):query;
    let cases=params.get('priority')==='1'?manifest.priority_case_ids.map(id=>manifest.cases.find(c=>c.case_id===id)):manifest.cases;
    const id=params.get('case');let selected=id?cases.find(c=>c.case_id===id):cases.find(c=>
      (!params.has('image_id')||String(c.source_image_id)===params.get('image_id'))&&
      (!params.has('annotation_id')||String(c.source_annotation_id??'none')===params.get('annotation_id')));
    if(!selected)throw Error('Deep link does not identify a case in this queue');
    for(const [key,value] of [['image_id',selected.source_image_id],['annotation_id',selected.source_annotation_id??'none'],['task',selected.task]])
      if(params.has(key)&&params.get(key)!==String(value))throw Error(`Deep link ${key} differs from frozen case`);
    const point=params.get('keypoint')||selected.default_keypoint;
    if(point!=='annotation'&&!selected.keypoint_names.includes(point))throw Error('Unknown keypoint for this task');
    return {cases,selected,keypoint:point,index:cases.indexOf(selected)};
  }
  function annotations(caseData,neighbors){return caseData.gt_annotation?[caseData.gt_annotation,...(neighbors?caseData.neighbors:[])]:[];}
  function prediction(caseData,kind){
    const region=kind==='e2e'?caseData.predicted_region:caseData.oracle_region;
    return region&&region.selected_index!==null?region.candidates[region.selected_index]:null;
  }
  function pointInfo(caseData,name,kind){
    if(name==='annotation')return {index:null,name,gt:null,prediction:null,visibility:null,confidence:null,error_px:null};
    const index=caseData.keypoint_names.indexOf(name);if(index<0)throw Error('Keypoint schema mismatch');
    const values=caseData.gt_annotation?.keypoints||[],visibility=values[index*3+2]??null;
    const gt=visibility===1||visibility===2?values.slice(index*3,index*3+2):null;
    const point=prediction(caseData,kind)?.keypoints[index];const xy=point?.xy_source_px||null;
    return {index,name,gt,prediction:xy,visibility,confidence:point?.confidence??null,
      error_px:gt&&xy?Math.hypot(gt[0]-xy[0],gt[1]-xy[1]):null};
  }
  function fit(bounds,width,height){const scale=Math.min(width/(bounds[2]-bounds[0]),height/(bounds[3]-bounds[1]));
    return {scale,tx:width/2-(bounds[0]+bounds[2])*scale/2,ty:height/2-(bounds[1]+bounds[3])*scale/2};}
  function zoomAt(view,factor,x,y){const scale=Math.max(.01,Math.min(60,view.scale*factor));
    return {scale,tx:x-(x-view.tx)*scale/view.scale,ty:y-(y-view.ty)*scale/view.scale};}
  function pan(view,dx,dy){return {...view,tx:view.tx+dx,ty:view.ty+dy};}
  function targetKey(record){const t=record.target;return [t.dataset_manifest_sha256,t.task,t.source_image_id,t.source_annotation_id,t.scope,t.keypoint_index??'all',record.reviewer].join('|');}
  // An explicit leading image/annotation identity is a claim about this form's target.
  // Later comparative mentions are allowed. No anatomical/semantic truth is inferred.
  function leadingIdentity(text){
    const image=/^\s*image[_\s:#=-]*(\d+)\b/i.exec(text);let annotation;
    if(image){annotation=/^\s*(?:[/,;|:-]\s*)?(?:annotation|ann)[_\s:#=-]*(\d+)\b/i.exec(text.slice(image[0].length));
      return {image_id:Number(image[1]),annotation_id:annotation?Number(annotation[1]):null};}
    annotation=/^\s*(?:annotation|ann)[_\s:#=-]*(\d+)\b/i.exec(text);
    return annotation?{image_id:null,annotation_id:Number(annotation[1])}:null;
  }
  function assertEvidenceIdentity(c,notes,evidence){
    for(const [field,text] of [['notes',notes],['evidence',evidence]]){const identity=leadingIdentity(text);
      if(identity&&((identity.image_id!==null&&identity.image_id!==c.source_image_id)||(identity.annotation_id!==null&&identity.annotation_id!==c.source_annotation_id)))
        throw Error(`Evidence target identity mismatch in ${field}: review image${c.source_image_id}/ann${c.source_annotation_id}; the text starts with another target. Correct the text before saving.`);}
  }
  function validateDecision(record,manifest){
    if(!record||!verdicts.includes(record.verdict))throw Error('Unsupported geometry verdict');
    const c=manifest.cases.find(c=>c.case_id===record.case_id);if(!c||c.case_sha256!==record.case_sha256)throw Error('Case fingerprint differs');
    if(c.source_annotation_id===null)throw Error('No GT annotation: cannot record a GT verdict');
    const t=record.target;
    if(!t||t.dataset_manifest_sha256!==manifest.dataset_manifest_sha256||t.task!==c.task||t.source_image_id!==c.source_image_id||t.source_annotation_id!==c.source_annotation_id)throw Error('Geometry target identity differs');
    if(!['annotation','keypoint'].includes(t.scope))throw Error('Invalid review scope');
    if(t.scope==='keypoint'&&(!Number.isInteger(t.keypoint_index)||c.keypoint_names[t.keypoint_index]!==t.keypoint_name))throw Error('Keypoint order/name differs');
    if(t.scope==='annotation'&&(t.keypoint_index!==null||t.keypoint_name!==null))throw Error('Annotation verdict must not pretend to target one point');
    if(typeof record.reviewer!=='string'||!record.reviewer.trim()||typeof record.notes!=='string'||!record.notes.trim()||typeof record.evidence!=='string'||!record.evidence.trim())throw Error('Reviewer, notes and explicit evidence are required');
    if(!uuid(record.review_id)||!timestamp(record.reviewed_utc))throw Error('UUID review ID and timezone-aware timestamp required');
    if(record.manual_inspection!==true||!Array.isArray(record.observed_views)||!record.observed_views.includes('source')||(c.gt_roi&&!record.observed_views.includes('gt_roi')))throw Error('Inspect loaded source/GT ROI and explicitly attest');
    if(record.coverage_complete!==false||record.annotations_verified!==false||record.sample_review_status!=='UNCHANGED'||record.READY_FOR_CUT!==false)throw Error('Geometry verdict cannot approve samples, coverage or cutting');
    if(!['e2e','oracle'].includes(record.prediction_kind))throw Error('Unknown prediction provenance');
    const expected=pointInfo(c,t.scope==='annotation'?'annotation':t.keypoint_name,record.prediction_kind),snapshot=record.coordinate_snapshot;
    if(!snapshot||['index','name','gt','prediction','visibility','confidence'].some(k=>stable(snapshot[k])!==stable(expected[k]))||
       (expected.error_px===null?snapshot.error_px!==null:!Number.isFinite(snapshot.error_px)||Math.abs(expected.error_px-snapshot.error_px)>1e-7))throw Error('Coordinate evidence snapshot differs');
    return record;
  }
  function makeDecision(c,name,kind,options,manifest){
    if(!verdicts.includes(options.verdict))throw Error('Choose an explicit verdict');
    assertEvidenceIdentity(c,options.notes,options.evidence);
    const info=pointInfo(c,name,kind);
    const record={review_id:options.review_id,case_id:c.case_id,case_sha256:c.case_sha256,
      target:{dataset_manifest_sha256:manifest.dataset_manifest_sha256,task:c.task,source_image_id:c.source_image_id,
        source_annotation_id:c.source_annotation_id,scope:name==='annotation'?'annotation':'keypoint',
        keypoint_index:info.index,keypoint_name:name==='annotation'?null:name},
      verdict:options.verdict,reviewer:options.reviewer.trim(),reviewed_utc:options.reviewed_utc,
      notes:options.notes.trim(),evidence:options.evidence.trim(),manual_inspection:options.attested===true,
      observed_views:[...options.observed_views].sort(),viewports:clone(options.viewports||{}),prediction_kind:kind,
      coordinate_snapshot:info,coverage_complete:false,annotations_verified:false,sample_review_status:'UNCHANGED',READY_FOR_CUT:false};
    return validateDecision(record,manifest);
  }
  function envelope(records,manifest,exportId,utc){return {schema,bundle_fingerprint:manifest.bundle_fingerprint,
    dataset_manifest_sha256:manifest.dataset_manifest_sha256,source_coco_sha256:manifest.source_coco_sha256,
    export_id:exportId,exported_utc:utc,review_scope:'annotation/keypoint only',decisions:records.map(r=>clone(validateDecision(r,manifest))),
    coverage_complete:false,sample_review_status:'UNCHANGED',READY_FOR_CUT:false};}
  function merge(current,value,manifest){
    if(value.schema!==schema||value.bundle_fingerprint!==manifest.bundle_fingerprint||value.dataset_manifest_sha256!==manifest.dataset_manifest_sha256||value.source_coco_sha256!==manifest.source_coco_sha256)throw Error('Geometry review provenance differs');
    if(value.coverage_complete!==false||value.sample_review_status!=='UNCHANGED'||value.READY_FOR_CUT!==false||!Array.isArray(value.decisions))throw Error('Wrong review scope or coverage escalation');
    if(!uuid(value.export_id)||!timestamp(value.exported_utc))throw Error('Export UUID/timezone-aware timestamp required');
    const records=new Map(current.map(r=>[r.review_id,r]));
    for(const incoming of value.decisions){validateDecision(incoming,manifest);const old=records.get(incoming.review_id);
      if(old&&stable(old)!==stable(incoming))throw Error('Immutable review ID conflict; import rejected');records.set(incoming.review_id,clone(incoming));}
    return [...records.values()];
  }
  return {schema,verdicts,resolve,annotations,prediction,pointInfo,fit,zoomAt,pan,targetKey,leadingIdentity,assertEvidenceIdentity,validateDecision,makeDecision,envelope,merge};
});
