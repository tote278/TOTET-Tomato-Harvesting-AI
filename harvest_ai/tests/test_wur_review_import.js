const test=require('node:test');const assert=require('node:assert/strict');const tools=require('../scripts/wur_review_tools.js');
const pair={pair_id:'p',image_a:308,image_b:134,sample_a:'detect:image308',sample_b:'detect:image134'};
const sample={sample_id:'petiole_pose:ann22022',source_image_id:308,task:'petiole_pose',format_eligible:true,source_annotation_ids:[22022]};
const byid=new Map([[sample.sample_id,sample]]),pairs=new Map([['p',pair]]);
const decision=(time,status='REVIEWED')=>({sample_id:sample.sample_id,status,reviewer:'human',reviewed_utc:time,coverage_complete:true,annotations_verified:true,reason_code:'accepted'});
test('pose source chooses the other source image, never itself',()=>{
  assert.equal(tools.peerSampleId(pair,sample),'detect:image134');
});
test('pair evidence rejects observing the same source twice',()=>{
  assert.throws(()=>tools.makePairDecision(pair,'DIFFERENT_CONTENT',{reviewer:'human',seenA:true,seenB:true,viewedImageIds:[308,308]}),/identit|both/);
});
test('import merges subsets and preserves newer local review',()=>{
  const current=new Map([[sample.sample_id,decision('2026-10-30T12:00:00Z')],['unexported',{sample_id:'unexported'}]]);
  const result=tools.mergeReviewImport({decisions:[decision('2026-10-29T12:00:00Z')]},current,new Map(),byid,pairs);
  assert.equal(result.decisions.size,2);assert.equal(result.decisions.get(sample.sample_id).reviewed_utc,'2026-10-30T12:00:00Z');
  assert.equal(current.size,2);
});
test('equal-time conflict and synthetic fixture cannot mutate local review',()=>{
  const current=new Map([[sample.sample_id,decision('2026-10-30T12:00:00Z')]]);
  const conflict=decision('2026-10-30T12:00:00Z');conflict.notes='different';
  assert.throws(()=>tools.mergeReviewImport({decisions:[conflict]},current,new Map(),byid,pairs),/conflict/);
  assert.throws(()=>tools.mergeReviewImport({synthetic_fixture:true,decisions:[]},current,new Map(),byid,pairs),/synthetic/);
  assert.equal(current.get(sample.sample_id).notes,undefined);
});
