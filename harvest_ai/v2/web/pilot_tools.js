/* Pure drafting operations. No protocol approval, cut generation, or model calls. */
((root,factory)=>{const api=factory();root.PilotV2=api;if(typeof module==='object')module.exports=api;})(globalThis,()=>{
  const clone=value=>JSON.parse(JSON.stringify(value));
  function identity(options){if(!options.reviewer?.trim()||!options.notes?.trim())throw Error('Explicit reviewer and notes/evidence required');}
  function event(bundle,collection,id,verdict,options,evidenceId,uuid,utc){return {review_id:uuid(),target:{collection,id,field_path:''},verdict,reviewer:options.reviewer.trim(),reviewed_utc:utc,notes:options.notes.trim(),evidence_ids:[evidenceId],protocol_sha256:bundle.protocol.source?.sha256||null,supersedes_event_id:null};}
  function newEvidence(bundle,options,uuid,utc,observationIds=[]){const f=bundle.frames.find(f=>f.frame_id===options.frame_id);if(!f)throw Error('Unknown frame target');return {evidence_id:'evidence-'+uuid(),frame_ids:[f.frame_id],observation_ids:observationIds,source_hashes:{[f.frame_id]:f.rgb.sha256},kind:'direct_rgb',annotator:options.reviewer.trim(),recorded_utc:utc,notes:options.notes.trim()};}
  function observationDraft(bundle,options,uuid,utc){
    identity(options);if(bundle.protocol.status==='PROTOCOL_PENDING'&&['GT_CORRECT','GT_INCORRECT'].includes(options.verdict))throw Error('PROTOCOL_PENDING cannot approve anatomical GT');
    const draft=clone(bundle),old=draft.observations.find(o=>o.observation_id===options.observation_id),entity=draft.entities.find(e=>e.entity_id===options.entity_id);
    if(old&&(old.frame_id!==options.frame_id||old.entity_id!==options.entity_id))throw Error('Existing observation identity differs from current form target');
    if(entity&&entity.entity_type!==options.entity_type)throw Error('Entity type cannot silently change');
    const hidden=['out_of_frame','fully_occluded','unknown'].includes(options.visibility)||options.presence!=='present';
    const geometry=options.bbox_xyxy_px!==null||options.visible_polygons.length||options.visible_segments.length;
    if(hidden&&geometry)throw Error('Invisible/out-of-frame target must have null geometry');
    const evidence=newEvidence(draft,options,uuid,utc,[options.observation_id]);draft.evidence.push(evidence);
    if(!entity)draft.entities.push({entity_id:options.entity_id,entity_type:options.entity_type,identity_evidence_ids:[evidence.evidence_id]});
    const observation={observation_id:options.observation_id,frame_id:options.frame_id,entity_id:options.entity_id,presence:options.presence,visibility:options.visibility,
      localization_status:geometry?'observed':options.presence==='absent_confirmed'?'not_applicable':'unlocalized',evidence_basis:geometry?'direct_rgb':null,
      bbox_xyxy_px:options.bbox_xyxy_px,visible_polygons:clone(options.visible_polygons),visible_segments:clone(options.visible_segments),landmarks:clone(options.landmarks).map(k=>({...k,evidence_ids:[...(k.evidence_ids||[]),evidence.evidence_id]})),
      occlusion_causes:clone(options.occlusion_causes),ripeness:options.entity_type==='fruit'?options.ripeness:null,morphology:options.entity_type==='fruit'?options.morphology:null,
      evidence_ids:[...(old?.evidence_ids||[]),evidence.evidence_id],annotation_status:draft.protocol.status==='PROTOCOL_PENDING'?'PROTOCOL_PENDING':'PROTOCOL_CONFIRMED'};
    if(old)draft.observations[draft.observations.indexOf(old)]=observation;else draft.observations.push(observation);
    draft.review_events.push(event(draft,'observations',observation.observation_id,options.verdict||'DRAFT_SAVED',options,evidence.evidence_id,uuid,utc));return draft;
  }
  function associationDraft(bundle,options,uuid,utc){
    identity(options);if(bundle.protocol.status==='PROTOCOL_PENDING'&&options.status==='verified')throw Error('PROTOCOL_PENDING cannot verify association');
    const draft=clone(bundle),fruit=draft.entities.find(e=>e.entity_id===options.fruit_id),candidates=options.candidate_pedicel_ids|| (options.pedicel_id?[options.pedicel_id]:[]);
    if(fruit?.entity_type!=='fruit'||candidates.some(id=>draft.entities.find(e=>e.entity_id===id)?.entity_type!=='individual_pedicel'))throw Error('Association must use exact fruit and individual_pedicel IDs');
    if(options.status==='verified'&&candidates.length!==1)throw Error('Verified association requires exactly1pedicel');
    const observations=draft.observations.filter(o=>[options.fruit_id,...candidates].includes(o.entity_id)&&o.frame_id===options.frame_id).map(o=>o.observation_id);
    const evidence=newEvidence(draft,options,uuid,utc,observations);draft.evidence.push(evidence);
    const record={association_id:options.association_id,fruit_id:options.fruit_id,pedicel_id:options.status==='verified'?candidates[0]:null,
      candidate_pedicel_ids:candidates,status:options.status,evidence_ids:[evidence.evidence_id],reason:options.notes.trim()};
    const index=draft.associations.findIndex(a=>a.association_id===record.association_id);if(index>=0)draft.associations[index]=record;else draft.associations.push(record);
    draft.review_events.push(event(draft,'associations',record.association_id,options.status==='verified'?'GT_CORRECT':options.status==='ambiguous'?'AMBIGUOUS':'UNKNOWN',options,evidence.evidence_id,uuid,utc));return draft;
  }
  return {clone,observationDraft,associationDraft};
});
