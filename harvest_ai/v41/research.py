"""Pinned public-source RGB research bridge to the unchanged V4 reviewer.

Metadata selection only: no dataset scan, inference, labels or capture fabrication.
The local source metadata remains an explicit dependency of every review save/load.
"""
from __future__ import annotations
from copy import deepcopy
import json
from pathlib import Path
import re
import shutil
import tempfile
from uuid import uuid4

from harvest_ai.v2.validator import canonical, load_json
from harvest_ai.v4.catalog import Catalog, ROOT, PROTOCOL, digest, write_json, local_path, require_keys, identifier
from harvest_ai.v4.store import PairStore

FLAGS='RESEARCH_ONLY | ANNOTATION_UNVERIFIED | TRAINING_NOT_APPROVED | DOMAIN_NOT_VERIFIED'
REAL_ROOT=ROOT/'harvest_ai/v41/workspaces'
KINDS={'EC':('cases','case_id'), 'RS':('records','shortlist_id'), 'WUR':('images','id')}
METRICS=('fruit_detection_and_maturity','fruit_identity','pedicel_segmentation_centerline',
         'attachment_localization','fruit_pedicel_association','wrong_association_rate','abstention')


def evaluation_status():
    return dict(schema='totet.v41.evaluation_readiness_v1',metrics=[dict(name=n,status='NOT_EVALUATED',value=None,
        reason='No released verified GT/protocol or target-domain evaluation cohort') for n in METRICS],
        verified_gt_count=0,training_authorized=False,PROTOCOL_PENDING=True,READY_FOR_CUT=False,execution_authorized=False)


def _environment(plan,source_root,allow_synthetic):
    kind=plan.get('data_kind'); root=Path(source_root).absolute()
    if root.resolve()!=root:raise ValueError('Redirected source root')
    synthetic=kind=='SYNTHETIC_TEST'
    if kind not in ('REAL_OFFLINE','SYNTHETIC_TEST'):raise ValueError('Explicit real/synthetic separation required')
    if synthetic:
        if not allow_synthetic or not root.is_relative_to(Path(tempfile.gettempdir()).resolve()):
            raise ValueError('Synthetic research only in explicitly enabled temporary namespace')
    elif allow_synthetic or root!=ROOT:raise ValueError('Real research source root must be the laptop workspace')
    return root,synthetic


def _records(plan,source_root,allow_synthetic=False):
    require_keys(plan,'schema data_kind metadata selections','research plan')
    if plan['schema']!='totet.v41.research_plan_v1':raise ValueError('Research schema mismatch')
    root,synthetic=_environment(plan,source_root,allow_synthetic)
    if not isinstance(plan['metadata'],list) or not 1<=len(plan['metadata'])<=20:raise ValueError('Metadata pins required')
    metadata={}
    for pin in plan['metadata']:
        require_keys(pin,'path sha256','metadata pin')
        path=local_path(root,pin['path'])
        if pin['path'] in metadata or digest(path)!=pin['sha256']:raise ValueError('Metadata SHA mismatch or duplicate')
        if path.stat().st_size>32*1024*1024:raise ValueError('Metadata limit 32MiB')
        metadata[pin['path']]=load_json(path)
    if not isinstance(plan['selections'],list) or not 1<=len(plan['selections'])<=100:raise ValueError('Select 1..100 explicit existing records')
    rows=[]; ids=set(); hashes=set(); families=set()
    for select in plan['selections']:
        require_keys(select,'metadata kind id','selection')
        if select['kind'] not in KINDS or not identifier(select['id']):raise ValueError('Unknown selection kind/ID')
        collection,key=KINDS[select['kind']]
        matches=[r for r in metadata.get(select['metadata'],{}).get(collection,[]) if r.get(key)==select['id']]
        if len(matches)!=1 or select['id'] in ids:raise ValueError('Missing/duplicate selected metadata record')
        row=deepcopy(matches[0]);ids.add(select['id'])
        if select['kind']=='WUR':
            path=row['raw_source_path']; sha=row['raw_source_sha256']; license=row['license']
            current=row['current_memberships'];historical=row['historical_split']
            attribution=dict(title='WUR Tomato Greenhouse Dataset',creator='Akshay Kumar Burusa / source contributors',
                url='https://github.com/akshaykburusa/tomato_greenhouse_dataset/tree/23aaed91f04daf6871b145f25635e08ce9312710',
                license=license,license_url='https://creativecommons.org/licenses/by/4.0/')
            group='WUR_UNVERIFIED_CAPTURE_LINEAGE'
        else:
            path=row['source_path'];sha=row['source_sha256'];attribution=row['attribution'];license=attribution['license']
            current=row.get('current_memberships',row.get('existing_derivative_memberships',[]))
            historical=row.get('historical_memberships',row.get('historical_derivative_memberships',[]))
            group=row.get('expanded_conservative_group','PUBLIC_SOURCE_UNVERIFIED_LINEAGE:'+row['source_id'])
        if synthetic:
            if license!='SYNTHETIC_NOT_A_DATASET':raise ValueError('Synthetic rights marker required')
        elif license not in ('CC BY 4.0','CC BY-NC-SA 4.0','CC BY4.0; WUR source provenance'):
            raise ValueError('Rights UNKNOWN or unsupported: block import, no implied permission')
        if not all(isinstance(attribution.get(k),str) and attribution[k].strip() for k in ('title','creator','url','license','license_url')):
            raise ValueError('Attribution and license source required')
        # Two Mendeley archives/variants are quarantined together, never independent views.
        if 'mendeley' in path.lower():
            group='MENDELEY_BOTH_ARCHIVES_UNVERIFIED_LINEAGE'
            match=re.fullmatch(r'img \((\d+)\)(?:_\d+)?',Path(path).stem)
            if not match:raise ValueError('Mendeley family metadata UNKNOWN')
            if match[1] in families:raise ValueError('Duplicate Mendeley family/near-copy is not a new view')
            families.add(match[1])
        if sha in hashes:raise ValueError('Duplicate source SHA is not independent data')
        hashes.add(sha)
        original=local_path(root,path)
        if not synthetic and any('synthetic' in p.lower() for p in original.parts):raise ValueError('Synthetic source cannot enter real research')
        if digest(original)!=sha:raise ValueError('Original source SHA mismatch')
        splits={m['split'] for m in current}
        if len(splits)>1:raise ValueError('Conflicting current task splits: quarantine rather than choose one')
        current_split=next(iter(splits),row['source_split'])
        history=sorted({m['split'] for m in historical})
        rows.append(dict(id=select['id'],path=path,sha256=sha,bytes=original.stat().st_size,
            dimensions=row['oriented_dimensions'],source_split=row['source_split'],current_split=current_split,
            historical_splits=history,attribution=attribution,group_id=group,source_record=row,
            source_metadata=select['metadata'],metadata_kind=select['kind'],
            holdout_policy='ALL_QUARANTINED_NO_TRAINING_OR_THRESHOLD_SELECTION',
            timestamp_status='UNKNOWN_NO_CAPTURE_UTC_ESTABLISHED',physical_identity='UNKNOWN_NO_CROSS_VIEW_LINK'))
    return rows


def _catalog_value(plan,rows,manifest_sha):
    frames=[]
    for r in rows:
        frames.append(dict(frame_id=r['id'],view_id='independent-review-'+r['id'],captured_utc=None,
            width=r['dimensions'][0],height=r['dimensions'][1],predictions=[],
            source=dict(path='images/'+r['id']+Path(r['path']).suffix.lower(),sha256=r['sha256'],bytes=r['bytes'],
                source_ref=FLAGS+' | research_manifest_sha256='+manifest_sha+' | '+r['path']+
                    ' | attribution='+json.dumps(r['attribution'],ensure_ascii=False)+
                    ' | NO CROSS-VIEW IDENTITY; ALL QUARANTINED; no training/threshold selection',
                source_split=r['source_split'],current_split=r['current_split'],historical_splits=r['historical_splits'],
                license=r['attribution']['license'],group_id=r['group_id'])))
    return dict(schema='totet.v4.fruit_first_catalog_v1',data_kind=plan['data_kind'],protocol_sha256=digest(PROTOCOL),parent_v2=None,frames=frames)


def prepare(plan,output,*,source_root=ROOT,allow_synthetic=False):
    root,synthetic=_environment(plan,source_root,allow_synthetic)
    output=Path(output).absolute()
    if output.resolve()!=output or output.exists():raise ValueError('Refusing existing or redirected research output')
    if synthetic:
        if not output.is_relative_to(Path(tempfile.gettempdir()).resolve()):raise ValueError('Synthetic output must stay temporary')
    elif not output.is_relative_to(REAL_ROOT):raise ValueError('Real research output must stay in v41/workspaces')
    rows=_records(plan,root,allow_synthetic)
    manifest=dict(schema='totet.v41.research_manifest_v1',flags=FLAGS,plan=plan,records=rows,
        evaluation=evaluation_status(),source_modification='NONE; byte-identical copies; EXIF applied only for display')
    output.parent.mkdir(parents=True,exist_ok=True);stage=output.parent/('.pending-'+str(uuid4()));stage.mkdir()
    write_json(stage/'research.json',manifest)
    value=_catalog_value(plan,rows,digest(stage/'research.json'))
    (stage/'images').mkdir()
    for r,f in zip(rows,value['frames']):
        with local_path(root,r['path']).open('rb') as src, (stage/f['source']['path']).open('xb') as dst:shutil.copyfileobj(src,dst)
    write_json(stage/'catalog.json',value)
    ResearchCatalog(stage/'catalog.json',source_root=root,allow_synthetic=allow_synthetic)
    if output.exists():raise ValueError('Output appeared during staging; no overwrite')
    stage.rename(output)
    return output/'catalog.json'


class ResearchCatalog(Catalog):
    def __init__(self,path,*,source_root=ROOT,allow_synthetic=False):
        self.source_root=Path(source_root).absolute();self._allow_synthetic=allow_synthetic
        self.research_path=Path(path).absolute().parent/'research.json'
        if self.research_path.stat().st_size>16*1024*1024:raise ValueError('Research manifest limit 16MiB')
        self.research_sha=digest(self.research_path);self.research=load_json(self.research_path)
        require_keys(self.research,'schema flags plan records evaluation source_modification','research manifest')
        if self.research['schema']!='totet.v41.research_manifest_v1' or self.research['flags']!=FLAGS or self.research['evaluation']!=evaluation_status():
            raise ValueError('Research-only contract required')
        self._research_canonical=canonical(self.research)
        super().__init__(path,allow_synthetic=allow_synthetic)

    def assert_unchanged(self):
        if self.research_path.resolve()!=self.research_path or digest(self.research_path)!=self.research_sha or canonical(self.research)!=self._research_canonical:
            raise ValueError('Research manifest source binding changed')
        rows=_records(self.research['plan'],self.source_root,self._allow_synthetic)
        if canonical(rows)!=canonical(self.research['records']):raise ValueError('Research provenance/source metadata mismatch')
        if canonical(self.value)!=canonical(_catalog_value(self.research['plan'],rows,self.research_sha)):
            raise ValueError('Catalog split/license/source binding differs from pinned research manifest')
        super().assert_unchanged()


class ResearchStore(PairStore):
    """No public-source cross-view identity inferred from filename/scene similarity."""
    def history(self,events):
        ordered,heads=super().history(events);frame_for_episode={};pedicel_owner={};fruit_frames={};pedicel_frames={}
        for e in ordered:
            if fruit_frames.setdefault(e['fruit_id'],e['frame_id'])!=e['frame_id']:
                raise ValueError('Research fruit ID cannot imply cross-view physical identity; use frame-scoped IDs')
            previous=frame_for_episode.setdefault(e['review_episode_id'],e['frame_id'])
            if previous!=e['frame_id'] or e['previous_event_id'] is not None:
                raise ValueError('Research frames have independent review episodes; cross-view physical identity UNKNOWN')
            if e['pedicel_id'] is not None:
                if pedicel_frames.setdefault(e['pedicel_id'],e['frame_id'])!=e['frame_id']:
                    raise ValueError('Research pedicel ID cannot imply cross-view physical identity')
                key=(e['frame_id'],e['pedicel_id']);owner=pedicel_owner.setdefault(key,e['fruit_id'])
                if owner!=e['fruit_id']:raise ValueError('A recorded pedicel cannot be reassigned to a neighboring fruit')
        return ordered,heads
