/* Pure draft/event helpers. A draft is never a committed review decision. */
((root,factory)=>{const api=factory();root.Wur104ManualTools=api;if(typeof module==='object')module.exports=api;})(globalThis,()=>{
  const clone=value=>JSON.parse(JSON.stringify(value));
  const stable=value=>JSON.stringify(value,(_,v)=>v&&typeof v==='object'&&!Array.isArray(v)?Object.fromEntries(Object.keys(v).sort().map(k=>[k,v[k]])):v);
  class DraftBook {
    constructor(storage,queueSHA){this.storage=storage;this.queueSHA=queueSHA;this.namespace='wur104-manual-drafts-v1:'+queueSHA;this.persistent=true;this.data={};this.versions={};this.conflicted=false;this.writer=globalThis.crypto?.randomUUID?.()||String(Date.now())+'-'+Math.random();}
    key(caseId,scope,targetId){return JSON.stringify([caseId,scope,targetId]);}
    storageKey(key){return this.namespace+':'+key;}
    read(key){const text=this.storage.getItem(this.storageKey(key));if(!text)return null;const record=JSON.parse(text);if(!record||record.schema!=='wur104_manual_draft_v1'||!record.value||typeof record.version!=='string')throw Error('Invalid draft record');return record;}
    get(caseId,scope,targetId){const key=this.key(caseId,scope,targetId);if(this.conflicted&&key in this.data)return clone(this.data[key]);
      try{const record=this.read(key);this.versions[key]=record?.version||null;if(record){this.data[key]=clone(record.value);return clone(record.value);}}
      catch(error){this.persistent=false;this.warning='Draft storage unavailable/corrupt; keep tab open and export draft backup.';}return this.data[key]?clone(this.data[key]):null;}
    put(caseId,scope,targetId,value){const key=this.key(caseId,scope,targetId);this.data[key]=clone(value);
      try{const previous=this.read(key),known=Object.prototype.hasOwnProperty.call(this.versions,key)?this.versions[key]:null;
        const record={schema:'wur104_manual_draft_v1',version:globalThis.crypto?.randomUUID?.()||String(Date.now())+Math.random(),writer:this.writer,value:clone(value)};
        if(previous&&previous.version!==known&&stable(previous.value)!==stable(value)){
          this.conflicted=true;this.warning='Draft target changed in another tab. Both copies retained; export draft backup before resolving.';
          this.storage.setItem(this.storageKey(key)+':conflict:'+this.writer,JSON.stringify(record));
        }else{this.storage.setItem(this.storageKey(key),JSON.stringify(record));this.versions[key]=record.version;}
      }catch(error){this.persistent=false;this.warning='Draft storage unavailable/corrupt; keep tab open and export draft backup.';}}
    remove(caseId,scope,targetId){const key=this.key(caseId,scope,targetId);delete this.data[key];
      try{const previous=this.read(key);if(!previous||previous.version===this.versions[key]){this.storage.removeItem(this.storageKey(key));this.versions[key]=null;}}
      catch(error){this.persistent=false;}}
    exportAll(){const records={};try{const keys=typeof this.storage.key==='function'?Array.from({length:this.storage.length},(_,i)=>this.storage.key(i)):Object.keys(this.storage);
        for(const key of keys)if(key?.startsWith(this.namespace+':'))records[key]=this.storage.getItem(key);
      }catch(error){this.persistent=false;}
      return {schema:'wur104_manual_draft_backup_v1',queue_sha256:this.queueSHA,committed_review:false,storage_records:records,in_memory_drafts:clone(this.data)};}
  }
  function heads(events){const ids=new Set();for(const event of events){if(ids.has(event.event_id))throw Error('Duplicate event ID');ids.add(event.event_id);}const superseded=new Set(events.map(e=>e.supersedes).filter(Boolean));return events.filter(e=>!superseded.has(e.event_id));}
  function caseStatus(events,caseId,scope){const active=heads(events).filter(e=>e.case_id===caseId&&e.scope===scope);return active.some(e=>e.review_status==='NEEDS_RECHECK')?'NEEDS_RECHECK':active.length?'REVIEWED':'PENDING_REVIEW';}
  return {DraftBook,stable,clone,heads,caseStatus,hasChanges:(a,b)=>stable(a)!==stable(b)};
});
