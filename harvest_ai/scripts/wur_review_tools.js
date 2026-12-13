/* Review operations require explicit human input. This module never runs training. */
((root,factory)=>{const api=factory();root.WurReviewTools=api;if(typeof module==='object')module.exports=api;})(globalThis,()=>{
  const reasons={accepted:'Accepted after inspection',bbox_wrong:'Wrong bbox',missing_annotation:'Missing annotation',
    wrong_category:'Wrong category',keypoint_position:'Wrong keypoint position',keypoint_visibility:'Wrong keypoint visibility',
    keypoint_order:'Wrong keypoint order',crop_geometry_wrong:'Wrong crop geometry',duplicate:'Duplicate/redundant sample',
    insufficient_context:'Insufficient ROI context',image_quality:'Image quality',coverage_unknown:'Coverage unknown',other:'Other / specify notes',uncertain:'Uncertain'};
  const annotationErrors=new Set(['bbox_wrong','missing_annotation','wrong_category','keypoint_position','keypoint_visibility','keypoint_order','crop_geometry_wrong']);
  const eligible=s=>s.format_eligible===true;
  function canApprove(sample,seen){
    if(!eligible(sample))throw Error('quarantine/diagnostic items cannot be approved');
    const views=seen.get(sample.sample_id)||new Set();
    if(sample.task.endsWith('_pose')){if(!views.has('source')||!views.has('crop'))throw Error('inspect both source and crop before approval');}
    else if(!views.has('source'))throw Error('inspect the source image before approval');
  }
  function makeDecisions(ids,status,byid,seen,options){
    if(!ids.length)throw Error('select at least one sample');
    if(!['UNKNOWN','REVIEWED','REJECTED'].includes(status))throw Error('unsupported status');
    for(const id of ids)if(!byid.has(id))throw Error('unknown sample ID');
    if(!String(options.reviewer||'').trim())throw Error('enter reviewer identity');
    if(options.batch && !options.attestation)throw Error('manual batch attestation is required');
    if(status==='REVIEWED' && (!options.coverage||!options.annotations))throw Error('explicit coverage and annotation checks are required');
    if(status==='REJECTED' && (!options.reason||!reasons[options.reason]||options.reason==='accepted'))throw Error('choose an explicit rejection reason');
    if(status==='REVIEWED' && annotationErrors.has(options.reason))throw Error('approval conflicts with annotation-error reason');
    return ids.map(id=>{
      const sample=byid.get(id);
      if(status==='REVIEWED')canApprove(sample,seen);
      const affected=options.batch?[]:(options.affected||[]);
      if(affected.some(n=>!sample.source_annotation_ids.includes(n)))throw Error('affected annotation IDs must belong to this sample');
      return {sample_id:id,status,reviewer:String(options.reviewer).trim(),reviewed_utc:new Date().toISOString(),
        coverage_complete:options.coverage===true,annotations_verified:options.annotations===true,
        reason_code:options.reason||(status==='REVIEWED'?'accepted':null),notes:options.notes||'',affected_annotation_ids:affected,
        review_method:options.batch?'manual_batch':'manual_single',observed_views:[...(seen.get(id)||[])].sort()};
    });
  }
  function makePairDecision(pair,verdict,options){
    if(!options.seenA||!options.seenB)throw Error('load both source images before a pair verdict');
    const observed=options.viewedImageIds;
    if(!Array.isArray(observed)||observed.length!==2||new Set(observed.map(String)).size!==2||
       ![pair.image_a,pair.image_b].every(id=>observed.some(value=>String(value)===String(id))))throw Error('both actual source identities must match the pair');
    if(typeof options.reviewer!=='string'||!options.reviewer.trim())throw Error('enter pair reviewer identity');
    if(!['SAME_SCENE_OR_DUPLICATE','DIFFERENT_CONTENT','UNSURE'].includes(verdict))throw Error('unsupported pair verdict');
    return {pair_id:pair.pair_id,image_ids:[pair.image_a,pair.image_b],verdict,reviewer:String(options.reviewer).trim(),
      reviewed_utc:new Date().toISOString(),notes:options.notes||'',viewed_both:true,observed_image_ids:[...observed],scene_independence:'UNKNOWN'};
  }
  function peerSampleId(pair,sample){
    if(String(sample.source_image_id)===String(pair.image_a))return pair.sample_b;
    if(String(sample.source_image_id)===String(pair.image_b))return pair.sample_a;
    throw Error('current source image is not an endpoint of this pair');
  }
  function stable(value){
    if(Array.isArray(value))return value.map(stable);
    if(value&&typeof value==='object')return Object.fromEntries(Object.keys(value).sort().map(k=>[k,stable(value[k])]));
    return value;
  }
  function timestamp(value){
    if(typeof value!=='string'||!/(Z|[+-]\d\d:\d\d)$/.test(value)||!Number.isFinite(Date.parse(value)))throw Error('review timestamp requires valid ISO time with timezone');
    return Date.parse(value);
  }
  function mergeReviewImport(value,current,currentPairs,byid,pairs){
    if(value.synthetic_fixture===true)throw Error('synthetic fixture exports are not reviewer evidence');
    const incoming=value.decisions||[],incomingPairs=value.pair_decisions||[];
    if(!Array.isArray(incoming)||!Array.isArray(incomingPairs))throw Error('review decision arrays required');
    for(const d of incoming){
      const sample=byid.get(d.sample_id);if(!sample)throw Error('unknown sample ID');
      if(d.synthetic_fixture===true)throw Error('synthetic fixture decision is not reviewer evidence');
      if(!['UNKNOWN','REVIEWED','REJECTED'].includes(d.status))throw Error('unsupported review status');
      if(typeof d.reviewer!=='string'||!d.reviewer.trim())throw Error('reviewer identity required');timestamp(d.reviewed_utc);
      if(d.reason_code&&!reasons[d.reason_code])throw Error('unknown review reason');
      if(d.status==='REVIEWED'&&(!eligible(sample)||d.coverage_complete!==true||d.annotations_verified!==true||annotationErrors.has(d.reason_code)))throw Error('imported approval lacks valid explicit attestations');
      if(d.status==='REJECTED'&&d.reason_code==='accepted')throw Error('rejection contradicts accepted reason');
      if(d.affected_annotation_ids&&(!Array.isArray(d.affected_annotation_ids)||d.affected_annotation_ids.some(id=>!sample.source_annotation_ids.includes(id))))throw Error('affected annotation IDs differ from sample');
    }
    for(const d of incomingPairs){
      const pair=pairs.get(d.pair_id);if(!pair)throw Error('unknown pHash pair');
      if(d.synthetic_fixture===true)throw Error('synthetic pair decision is not reviewer evidence');
      if(!Array.isArray(d.image_ids)||d.image_ids.length!==2||![pair.image_a,pair.image_b].every(id=>d.image_ids.some(value=>String(value)===String(id))))throw Error('imported pair image identities differ');
      timestamp(d.reviewed_utc);makePairDecision(pair,d.verdict,{reviewer:d.reviewer,seenA:d.viewed_both===true,seenB:d.viewed_both===true,viewedImageIds:d.observed_image_ids});
    }
    function merge(existing,rows,key){
      const result=new Map(existing),seen=new Set();
      for(const d of rows){
        const id=d[key];if(seen.has(id))throw Error('duplicate decision ID in import');seen.add(id);
        const old=result.get(id),time=timestamp(d.reviewed_utc);
        if(old){const before=timestamp(old.reviewed_utc);if(time<before)continue;
          if(time===before&&JSON.stringify(stable(old))!==JSON.stringify(stable(d)))throw Error('conflict: equal timestamps contain different decisions');}
        result.set(id,d);
      }
      return result;
    }
    // Build both maps before returning, so a pair conflict cannot partially replace samples.
    return {decisions:merge(current,incoming,'sample_id'),pairDecisions:merge(currentPairs,incomingPairs,'pair_id')};
  }
  function filterSamples(samples,options,priority,decisions){
    const members=options.panel!=='all'?new Set(priority?.panels?.[options.panel]||[]):null;
    let rows=samples.filter(s=>{
      const meta=priority?.entries?.[s.sample_id],status=decisions.get(s.sample_id)?.status||'UNKNOWN';
      return (options.task==='all'||s.task===options.task)&&(!members||members.has(s.sample_id))&&
        (options.group==='all'||(meta?.group_id||s.group_id||'quarantine')===options.group)&&
        (options.status==='all'||options.status===status);
    });
    if(options.panel==='seeded_random'){
      const rank=new Map((priority?.panels?.seeded_random||[]).map((id,i)=>[id,i]));rows.sort((a,b)=>rank.get(a.sample_id)-rank.get(b.sample_id));
    }else if(options.sort==='priority')rows.sort((a,b)=>(priority?.entries?.[b.sample_id]?.score||0)-(priority?.entries?.[a.sample_id]?.score||0)||a.sample_id.localeCompare(b.sample_id));
    return rows;
  }
  return {reasons,makeDecisions,makePairDecision,peerSampleId,mergeReviewImport,canApprove,filterSamples};
});
