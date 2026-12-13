"""Append-only V2 bundle snapshots with optimistic concurrency and immutable event history."""
from __future__ import annotations
import json,os,tempfile
from contextlib import contextmanager
from datetime import datetime,timezone
from pathlib import Path
from uuid import uuid4
from .validator import ROOT,canonical,load_json,sha256,validate_bundle


class SnapshotStore:
    def __init__(self,root,allow_synthetic=False):
        self.root=Path(root).resolve();self.allow_synthetic=allow_synthetic
        if not (ROOT/'pilot/real').resolve().is_relative_to(ROOT):raise ValueError('real pilot namespace redirects outside V2')
        if not allow_synthetic and not self.root.is_relative_to((ROOT/'pilot/real').resolve()):raise ValueError('server only opens V2 real pilot namespace')
        if allow_synthetic and self.root.is_relative_to((ROOT/'pilot/real').resolve()):raise ValueError('test store cannot use real pilot namespace')
        if allow_synthetic and not self.root.is_relative_to(Path(tempfile.gettempdir()).resolve()) and not self.root.is_relative_to((ROOT/'tests/fixtures').resolve()):raise ValueError('synthetic store must stay in system temp or V2 test fixtures')
        base=load_json(self.root/'manifest.json');self._validate(base);self._validate(self.current()['bundle'])

    def _validate(self,bundle):
        result=validate_bundle(bundle,self.root,allow_synthetic=self.allow_synthetic)
        if not result['valid']:raise ValueError('; '.join(result['errors']))

    def current(self):
        base=self.root/'manifest.json';bundle=load_json(base);digest=sha256(base);revision=0;path=base
        if not (self.root/'versions').resolve().is_relative_to(self.root):raise ValueError('snapshot directory escapes bundle')
        for candidate in sorted((self.root/'versions').glob('revision-*.json')):
            record=load_json(candidate)
            if record['snapshot_schema']!='totet.cherry_pedicel.snapshot.v1' or record['revision']!=revision+1 or record['parent_sha256']!=digest:raise ValueError('broken snapshot provenance chain')
            revision+=1;digest=sha256(candidate);bundle=record['bundle'];path=candidate
        return {'bundle':bundle,'sha256':digest,'revision':revision,'path':str(path)}

    @contextmanager
    def _lock(self):
        versions=self.root/'versions';versions.mkdir(exist_ok=True);path=versions/'snapshot.lock'
        if not versions.resolve().is_relative_to(self.root):raise ValueError('snapshot directory escapes bundle')
        try:fd=os.open(path,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
        except FileExistsError as exc:raise ValueError('another save is active (or an interrupted lock needs manual inspection)') from exc
        try:
            os.write(fd,str(os.getpid()).encode());os.close(fd);yield
        finally:path.unlink()

    def save(self,bundle,base_sha256):
        with self._lock():
            current=self.current();old=current['bundle']
            if base_sha256!=current['sha256']:raise ValueError('stale revision; reload/export your draft before retrying')
            self._validate(bundle)
            mutable={'entities','observations','associations','evidence','review_events','coverage','cut_candidates'}
            if {k:v for k,v in old.items() if k not in mutable}!={k:v for k,v in bundle.items() if k not in mutable}:raise ValueError('source identity/protocol/import metadata are immutable')
            history=old['review_events'];new=bundle['review_events']
            if new[:len(history)]!=history:raise ValueError('old review event history cannot be edited/deleted')
            added=new[len(history):]
            if not added:raise ValueError('explicit new attributed review event required')
            if bundle['evidence'][:len(old['evidence'])]!=old['evidence']:raise ValueError('old evidence history cannot be edited/deleted')
            event_targets={(e['target']['collection'],e['target']['id']) for e in added}
            for collection,key in [('observations','observation_id'),('associations','association_id'),('coverage','coverage_id'),('cut_candidates','candidate_id')]:
                previous={r[key]:r for r in old[collection]};updated={r[key]:r for r in bundle[collection]}
                if not set(previous)<=set(updated):raise ValueError('annotation deletion is not supported; keep versioned uncertain/rejected record')
                for rid,r in updated.items():
                    if collection=='observations' and rid in previous and (r['frame_id'],r['entity_id'])!=(previous[rid]['frame_id'],previous[rid]['entity_id']):raise ValueError('existing observation frame/entity identity cannot change')
                    if previous.get(rid)!=r and (collection,rid) not in event_targets:raise ValueError('changed target needs its own explicit review event')
            for e in bundle['entities']:
                if e not in old['entities'] and not any(o['entity_id']==e['entity_id'] and ('observations',o['observation_id']) in event_targets for o in bundle['observations']) and ('entities',e['entity_id']) not in event_targets:raise ValueError('entity changes require attributed target event')
            if not {e['entity_id'] for e in old['entities']}<={e['entity_id'] for e in bundle['entities']}:raise ValueError('old entity identity cannot be deleted')
            record={'snapshot_schema':'totet.cherry_pedicel.snapshot.v1','snapshot_id':str(uuid4()),'revision':current['revision']+1,'parent_sha256':current['sha256'],
                'saved_utc':datetime.now(timezone.utc).isoformat(),'bundle':bundle,'READY_FOR_CUT':False}
            text=json.dumps(record,indent=2,ensure_ascii=False,allow_nan=False)+'\n';path=self.root/'versions'/f'revision-{record["revision"]:06d}-{uuid4().hex}.json'
            with path.open('x',encoding='utf-8') as stream:stream.write(text)
            return {'status':'SAVED','path':str(path),'sha256':sha256(path),'revision':record['revision'],'READY_FOR_CUT':False}
