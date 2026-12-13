const assert=require('node:assert/strict');
const fs=require('node:fs');
const vm=require('node:vm');
const path=require('node:path');

(async()=>{
  const elements={},images=[],storage=new Map();
  const context={drawImage(){},clearRect(){},strokeRect(){},strokeText(){},fillText(){},scale(){},setLineDash(){},measureText:text=>({width:text.length*7})};
  const make=id=>elements[id]||(elements[id]={value:'',checked:false,disabled:false,hidden:false,style:{},textContent:'',
    replaceChildren(){},appendChild(){},after(){},before(){},closest(){return {hidden:false};},getContext(){return context;}});
  make('wurTask').value='all';
  const samples=[1,2].map(n=>({sample_id:`detect:image${n}`,task:'detect',source_image_id:n,source_filename:`image${n}.png`,
    source_annotation_ids:[],annotations:[],image_url:`/image${n}.png`,source_image_url:`/image${n}.png`,format_eligible:true}));
  const doc={getElementById:make,createElement:()=>({style:{},appendChild(){},replaceChildren(){}}),querySelector:s=>s==='section'?{before(){}}:make(s),querySelectorAll:()=>[],addEventListener(){}};
  class MockImage{constructor(){this.complete=false;this.naturalWidth=100;this.naturalHeight=100;images.push(this);}set src(v){this.url=v;}}
  const sandbox={document:doc,Image:MockImage,URLSearchParams,location:{search:''},localStorage:{getItem:k=>storage.get(k),setItem:(k,v)=>storage.set(k,v)},
    fetch:async()=>({ok:true,json:async()=>({schema:'wur_review_queue_v1',derivative_manifest_sha256:'fixture',samples})}),console};
  vm.runInNewContext(fs.readFileSync(path.join(__dirname,'../scripts/wur_review_tools.js'),'utf8'),sandbox);
  vm.runInNewContext(fs.readFileSync(path.join(__dirname,'../scripts/wur_review.js'),'utf8'),sandbox);
  await make('wurLoad').onclick();
  assert.equal(make('wurSave').disabled,true,'cannot save while first image is loading');
  images[0].complete=true;images[0].onload();assert.equal(make('wurSave').disabled,false);
  make('wurNext').onclick();assert.equal(make('wurSave').disabled,true,'next sample resets loading gate');
  images[0].onload();assert.equal(make('wurSave').disabled,true,'stale previous image load cannot approve current sample');
  images[1].complete=true;images[1].onload();assert.equal(make('wurSave').disabled,false);
  make('wurStatus').value='REVIEWED';make('wurReviewer').value='fixture';make('wurCoverage').checked=true;make('wurGeometry').checked=true;
  make('wurSave').onclick();const saved=JSON.parse(storage.get('wur-review-fixture'));
  assert.equal(saved[0].sample_id,'detect:image2');assert.equal(saved[0].status,'REVIEWED');
  console.log('PASS: reviewer loading gate, stale-image race and sample binding');
})().catch(error=>{console.error(error);process.exitCode=1;});
