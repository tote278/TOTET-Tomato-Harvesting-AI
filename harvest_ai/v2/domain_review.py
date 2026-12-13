"""Manual domain observations, stored separately from sources/GT/capture bundles.

Reuses the existing immutable batch/locking/supersession engine without editing it.
An evidence artifact proves bytes are present, not the truth of a size assertion.
"""
from __future__ import annotations

import base64
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import io
import math
import os
from pathlib import Path
import re
import tempfile
from uuid import uuid4

from jsonschema import Draft202012Validator
from PIL import Image, ImageOps
from harvest_ai.scripts import wur104_manual_store as engine
from .validator import safe_path

ROOT=Path(__file__).resolve().parents[2]
GALLERY=ROOT/'harvest_ai/reports/V2-ELONGATED-20261102-130802/gallery/candidates.json'
GALLERY_SHA='b5eacd0c4ef60012d0560a50666420b0ef866968d377f4bae494b63267a85216'
PROTOCOL=ROOT/'harvest_ai/v2/docs/ELONGATED_PEDICEL_PROTOCOL_PROPOSED.md'
PREVIOUS=GALLERY.parent.parent
REVIEW_ROOT=ROOT/'harvest_ai/reviews/v2_elongated_domain_v1'
EVENT_SCHEMA='totet.v2.elongated_domain_observation_v1'
EXPORT_SCHEMA='totet.v2.elongated_domain_export_v1'
SCHEMA_PATH=Path(__file__).resolve().parent/'schemas/domain_review_event.schema.json'
encoded=engine.encoded
strict_json=engine.strict_json
fingerprint=engine.fingerprint
sha=engine.sha


def make_target(scope,roi,description,source_sha256):
    if scope not in ('FRUIT','IMAGE_OVERVIEW'):
        raise ValueError('Unknown domain scope')
    normalized=[int(v) if type(v) is float and math.isfinite(v) and v.is_integer() else v for v in roi] if isinstance(roi,list) else roi
    value=dict(scope=scope,roi_xyxy_px=normalized,source_sha256=source_sha256)
    return dict(target_id=fingerprint(value),roi_xyxy_px=roi,description=description)


def _plain_text(value,maximum=12000):
    return isinstance(value,str) and bool(value.strip()) and len(value)<=maximum


class DomainCatalog:
    def __init__(self,path=GALLERY,*,fixture=False):
        self.path=Path(path).resolve();self.fixture=fixture
        if fixture:
            if not self.path.is_relative_to(Path(tempfile.gettempdir()).resolve()):
                raise ValueError('Synthetic catalogs must stay in system temp')
        elif self.path!=GALLERY.resolve() or sha(self.path)!=GALLERY_SHA:
            raise ValueError('Real domain review must bind the sealed26-case gallery')
        self.queue_sha=sha(self.path)
        self.queue=strict_json(self.path.read_text(encoding='utf-8'))
        if not isinstance(self.queue,dict):raise ValueError('Gallery must be a JSON object')
        if self.queue.get('synthetic_fixture',False) is not fixture:
            raise ValueError('Fixture environment mismatch')
        if self.queue.get('schema')!='totet.v2.elongated_candidate_gallery_v1':
            raise ValueError('Gallery schema mismatch')
        self.cases={};self.sources={};self.case_shas={};self.groups={};self.blockers={}
        self.pins={str(self.path):self.queue_sha}
        self.source_root=self.path.parent if fixture else ROOT
        self.protocol_sha='SYNTHETIC_PROTOCOL_PENDING' if fixture else sha(PROTOCOL)
        if not fixture:self.pins[str(PROTOCOL)]=self.protocol_sha
        inventory=[]
        if not fixture:
            for name in ('image_inventory.json','exact_duplicates.json','mendeley_cross_archive_similarity.json'):
                path=PREVIOUS/name;self.pins[str(path)]=sha(path)
            inventory=strict_json((PREVIOUS/'image_inventory.json').read_text(encoding='utf-8'))['images']
        held={r['source_sha256'] for r in inventory if r['source_split'] in ('val','test') or any(
            s['split'] in ('val','test') for s in r['existing_derivative_memberships'])}
        for case in self.queue['cases']:
            ident=case['case_id']
            if not isinstance(ident,str) or not re.fullmatch(r'[A-Za-z0-9-]{1,80}',ident) or ident in self.cases:
                raise ValueError('Case ID duplicate or malformed')
            path=safe_path(self.source_root,case['source_path'])
            if sha(path)!=case['source_sha256']:raise ValueError('Source SHA mismatch')
            with Image.open(path) as image:
                if list(ImageOps.exif_transpose(image).size)!=case['oriented_dimensions']:
                    raise ValueError('Oriented image dimensions differ')
            self.cases[ident]=case;self.case_shas[ident]=fingerprint(case);self.sources[ident]=path
            family=re.fullmatch(r'img \((\d+)\)(?:_\d+)?',path.stem)
            self.groups[ident]=('mendeley-family-proxy:'+family[1] if case['source_id'].startswith('mendeley') and family
                                else 'source-image:'+case['source_sha256'])
            reasons=[]
            if case['source_split'] in ('val','test'):reasons.append('SOURCE_HOLDOUT')
            if any(s['split'] in ('val','test') for s in case['existing_derivative_memberships']):reasons.append('CURRENT_HOLDOUT')
            if any(s['split'] in ('val','test') for s in case.get('historical_derivative_memberships',[])):reasons.append('HISTORICAL_HOLDOUT')
            if case['source_sha256'] in held:reasons.append('KNOWN_HOLDOUT_OR_EXACT_CROSS_SPLIT')
            self.blockers[ident]=reasons
        if not fixture and set(self.cases)!={f'EC-{n:03d}' for n in range(1,27)}:
            raise ValueError('Expected sealed EC-001..026')
        # Conservative components from published metadata, never physical identity.
        population=inventory+list(self.cases.values());parents={r['source_sha256']:r['source_sha256'] for r in population}
        families={};held_roots=set()
        def root(digest):
            while parents[digest]!=digest:
                parents[digest]=parents[parents[digest]];digest=parents[digest]
            return digest
        for row in population:
            match=re.fullmatch(r'img \((\d+)\)(?:_\d+)?',Path(row['source_path']).stem)
            if row['source_id'].startswith('mendeley') and match:
                previous=families.setdefault(match[1],row['source_sha256'])
                left,right=root(previous),root(row['source_sha256']);parents[max(left,right)]=min(left,right)
        for row in population:
            if row['source_split'] in ('val','test') or any(s['split'] in ('val','test') for s in
                row['existing_derivative_memberships']+row.get('historical_derivative_memberships',[])):
                held_roots.add(root(row['source_sha256']))
        for ident,case in self.cases.items():
            component=root(case['source_sha256']);self.groups[ident]='PROXY_COMPONENT:'+component
            if component in held_roots:self.blockers[ident].append('GROUP_HOLDOUT')
        self.binding_pins={Path(path).name:digest for path,digest in self.pins.items()}

    def assert_unchanged(self):
        for path,digest in self.pins.items():
            if sha(Path(path))!=digest:raise ValueError('Catalog/protocol binding changed')
        for ident,path in self.sources.items():
            if sha(path)!=self.cases[ident]['source_sha256']:raise ValueError('Source SHA changed')

    def binding(self,case_id):
        case=self.cases[case_id]
        return dict(gallery_sha256=self.queue_sha,protocol_sha256=self.protocol_sha,source_id=case['source_id'],
            source_path=case['source_path'],source_sha256=case['source_sha256'],source_split=case['source_split'],
            existing_derivative_memberships=case['existing_derivative_memberships'],
            historical_derivative_memberships=case.get('historical_derivative_memberships',[]),
            attribution=case['attribution'],group_proxy=self.groups[case_id],synthetic_fixture=self.fixture,
            inventory_pins=self.binding_pins,independence_verified=False)

    def context(self,case_id):
        if case_id not in self.cases:raise ValueError('Unknown case ID')
        return dict(case=self.cases[case_id],case_id=case_id,case_sha256=self.case_shas[case_id],binding=self.binding(case_id),
                    research_blockers=self.blockers[case_id],priority=case_id in ('EC-001','EC-003'),
                    related_proxy_cases=[ident for ident in self.cases if ident!=case_id and self.groups[ident]==self.groups[case_id]],
                    caution='User flags round/other fruit in this image; no positive default.' if case_id in ('EC-019','EC-020') else '')

    def image(self,case_id):
        self.assert_unchanged()
        if case_id not in self.sources:raise ValueError('Unknown case ID')
        with Image.open(self.sources[case_id]) as raw:
            image=ImageOps.exif_transpose(raw).convert('RGB');stream=io.BytesIO();image.save(stream,format='PNG')
        return stream.getvalue()


class DomainStore(engine.ReviewStore):
    """The inherited batch envelope is transport-only; events use a new domain schema."""
    def __init__(self,catalog,root=REVIEW_ROOT):
        self.catalog=catalog;self.root=Path(os.path.abspath(root))
        if self.root.resolve()!=self.root:raise ValueError('Redirected review root/ancestor')
        if catalog.fixture:
            if not self.root.is_relative_to(Path(tempfile.gettempdir()).resolve()):raise ValueError('Synthetic store must remain temporary')
        elif self.root!=Path(os.path.abspath(REVIEW_ROOT)):
            raise ValueError('Real domain review directory is fixed')
        self.directory=self.root/'events';self._resolved_directory=self.directory
        self._schema=Draft202012Validator(strict_json(SCHEMA_PATH.read_text(encoding='utf-8')))
        self._guard_directory()

    def _guard_directory(self):
        if self.root.resolve()!=self.root or (self.root/'evidence').resolve()!=self.root/'evidence':
            raise ValueError('Redirected domain root/evidence')
        super()._guard_directory()

    def add_evidence(self,filename,data_base64):
        self._guard_directory()
        if not _plain_text(filename,240) or not isinstance(data_base64,str) or len(data_base64)>3*1024*1024:
            raise ValueError('Bounded filename/base64 evidence required')
        try:data=base64.b64decode(data_base64,validate=True)
        except (ValueError,TypeError) as exc:raise ValueError('Evidence base64 invalid') from exc
        if not 0<len(data)<=2*1024*1024:raise ValueError('Evidence size must be1byte..2MiB')
        digest=hashlib.sha256(data).hexdigest();directory=self.root/'evidence'
        # Filename is display-only, never used as a filesystem path.
        value=dict(schema='totet.v2.domain_evidence_artifact_v1',sha256=digest,filename=filename,data_base64=data_base64,
                   synthetic_fixture=self.catalog.fixture)
        payload=encoded(value)  # validate Unicode/JSON before any mutation
        with self.lock():
            directory.mkdir(exist_ok=True);path=directory/(digest+'.json')
            if path.exists():self.evidence(digest)
            else:
                stage=directory/('.pending-'+str(uuid4())+'.json')
                with stage.open('xb') as stream:stream.write(payload);stream.flush();os.fsync(stream.fileno())
                os.rename(stage,path)
        return dict(sha256=digest,filename=filename,bytes=len(data),evidence_truth='ARTIFACT_BYTES_ONLY_NOT_PHYSICAL_VERIFICATION')

    def evidence(self,digest):
        self._guard_directory()
        if not isinstance(digest,str) or not re.fullmatch(r'[a-f0-9]{64}',digest):raise ValueError('Evidence SHA required')
        path=self.root/'evidence'/(digest+'.json')
        if path.is_symlink():raise ValueError('Redirected evidence')
        try:
            if path.stat().st_size>3*1024*1024+4096:raise ValueError('Evidence artifact too large')
            record=strict_json(path.read_text(encoding='utf-8'))
            if not isinstance(record,dict) or record.keys()!={'schema','sha256','filename','data_base64','synthetic_fixture'} or record['schema']!='totet.v2.domain_evidence_artifact_v1' or record['synthetic_fixture'] is not self.catalog.fixture or not _plain_text(record['filename'],240) or not isinstance(record['data_base64'],str):
                raise ValueError('Evidence artifact schema/environment mismatch')
            data=base64.b64decode(record['data_base64'],validate=True)
            if not 0<len(data)<=2*1024*1024 or record['sha256']!=digest or hashlib.sha256(data).hexdigest()!=digest:raise ValueError('Evidence SHA mismatch')
            return record
        except (OSError,KeyError,TypeError) as exc:raise ValueError('Missing/corrupt evidence artifact') from exc

    def validate_event(self,event):
        errors=list(self._schema.iter_errors(event))
        if errors:raise ValueError('Strict domain event: '+errors[0].message)
        engine.uuid(event['event_id']);engine.utc(event['reviewed_utc'])
        if event['supersedes'] is not None:engine.uuid(event['supersedes'])
        case_id=event['case_id'];case=self.catalog.cases.get(case_id)
        if case is None or event['case_sha256']!=self.catalog.case_shas[case_id]:raise ValueError('Case SHA mismatch')
        if encoded(event['binding'])!=encoded(self.catalog.binding(case_id)):raise ValueError('Source/protocol binding mismatch')
        for key,maximum in (('reviewer',160),('notes',12000),('evidence',12000)):
            if not _plain_text(event[key],maximum):raise ValueError('Explicit '+key+' required')
        target=event['target'];scope=event['scope'];roi=target['roi_xyxy_px'];decision=event['decision']
        if not _plain_text(target['description'],1600):raise ValueError('Explicit target description required')
        if scope=='FRUIT':
            width,height=case['oriented_dimensions']
            if not isinstance(roi,list) or len(roi)!=4 or not all(type(v) in (int,float) and 0<=v<=max(width,height) and math.isfinite(v) for v in roi) or not (0<=roi[0]<roi[2]<=width and 0<=roi[1]<roi[3]<=height):
                raise ValueError('Explicit bounded oriented fruit ROI required')
            if event['single_fruit_confirmed'] is not True or roi==[0,0,width,height]:
                raise ValueError('Select and attest one specific fruit, not a whole-frame ROI')
        elif roi is not None or decision['morphology'] not in ('UNCLEAR','OUT_OF_SCOPE') or decision['size_confirmation']!='UNKNOWN' or decision['reference_assessment']=='YES':
            raise ValueError('Image overview cannot classify/approve an individual fruit or all fruits')
        elif event['single_fruit_confirmed'] is not False:raise ValueError('Overview cannot attest individual fruit scope')
        expected=make_target(scope,roi,target['description'],case['source_sha256'])
        if encoded(expected)!=encoded(target):raise ValueError('Target SHA/ROI binding mismatch')
        if decision['morphology']=='ELONGATED_CANDIDATE' and not _plain_text(decision['morphology_evidence']):
            raise ValueError('Elongated morphology requires explicit observed evidence')
        size=decision['size_evidence']
        if decision['size_confirmation']=='YES' and (scope!='FRUIT' or size is None):raise ValueError('Size YES requires fruit-specific evidence artifact')
        if size is not None:
            if not _plain_text(size['target_link']):raise ValueError('Size artifact must explain linkage to selected fruit')
            self.evidence(size['artifact_sha256'])
        if decision['reference_assessment']=='YES' and not (scope=='FRUIT' and decision['morphology']=='ELONGATED_CANDIDATE' and decision['size_confirmation']=='YES'):
            raise ValueError('Reference suitability needs explicit elongated morphology and cherry/grape size evidence')
        encoded(event)

    def export(self):
        events=self.events();digests={e['decision']['size_evidence']['artifact_sha256'] for e in events if e['decision']['size_evidence']}
        return dict(schema=EXPORT_SCHEMA,gallery_sha256=self.catalog.queue_sha,synthetic_fixture=self.catalog.fixture,
            exported_utc=datetime.now(timezone.utc).isoformat().replace('+00:00','Z'),events=events,
            artifacts=[self.evidence(d) for d in sorted(digests)],training_authorized=False,PROTOCOL_PENDING=True,READY_FOR_CUT=False)

    def import_events(self,value):
        keys={'schema','gallery_sha256','synthetic_fixture','exported_utc','events','artifacts','training_authorized','PROTOCOL_PENDING','READY_FOR_CUT'}
        if not isinstance(value,dict) or value.keys()!=keys or value['schema']!=EXPORT_SCHEMA or value['gallery_sha256']!=self.catalog.queue_sha or value['synthetic_fixture'] is not self.catalog.fixture or value['training_authorized'] is not False or value['PROTOCOL_PENDING'] is not True or value['READY_FOR_CUT'] is not False:
            raise ValueError('Export environment/binding mismatch')
        engine.utc(value['exported_utc'])
        if not isinstance(value['artifacts'],list) or len(value['artifacts'])>2000:raise ValueError('Bounded artifacts list required')
        # Artifact uploads are not decisions. Invalid import may retain unreferenced immutable artifacts.
        for artifact in value['artifacts']:
            if not isinstance(artifact,dict) or artifact.keys()!={'schema','sha256','filename','data_base64','synthetic_fixture'} or artifact['schema']!='totet.v2.domain_evidence_artifact_v1' or artifact['synthetic_fixture'] is not self.catalog.fixture:
                raise ValueError('Artifact environment/schema mismatch')
            if not isinstance(artifact['data_base64'],str) or len(artifact['data_base64'])>3*1024*1024:
                raise ValueError('Bounded evidence base64 string required')
            data=base64.b64decode(artifact['data_base64'],validate=True)
            if hashlib.sha256(data).hexdigest()!=artifact['sha256']:raise ValueError('Import artifact SHA mismatch')
            self.add_evidence(artifact['filename'],artifact['data_base64'])
        if value['events']==[]:self.events();return dict(status='UNCHANGED_EMPTY_EXPORT',created=0)
        return self.commit(value['events'],allow_replay=True)

    def progress(self,events=None):
        events=self.events() if events is None else events;_,heads=self.history(events)
        fruit=[e for e in heads if e['scope']=='FRUIT'];image=[e for e in heads if e['scope']=='IMAGE_OVERVIEW' and e['review_status']=='REVIEWED']
        reviewed=[e for e in fruit if e['review_status']=='REVIEWED']
        elongated=[e for e in reviewed if e['decision']['morphology']=='ELONGATED_CANDIDATE']
        size=[e for e in reviewed if e['decision']['size_confirmation']=='YES']
        reference=[e for e in elongated if e['decision']['size_confirmation']=='YES' and e['decision']['reference_assessment']=='YES']
        shortlist=[e for e in reference if e['decision']['research_interest']=='YES' and not self.catalog.blockers[e['case_id']]]
        states={}
        for case_id in self.catalog.cases:
            relevant=[e for e in heads if e['case_id']==case_id]
            states[case_id]=('NEEDS_RECHECK' if any(e['review_status']=='NEEDS_RECHECK' for e in relevant) else
                'IMAGE_OVERVIEW_REVIEWED' if any(e['scope']=='IMAGE_OVERVIEW' for e in relevant) else
                'PARTIALLY_REVIEWED' if relevant else 'PENDING_REVIEW')
        return dict(event_count=len(events),active_target_observations=len(heads),case_status=states,cases_seen=len({e['case_id'] for e in heads}),
            ai_candidate_cases=sum(c['purpose']=='MORPHOLOGY_CANDIDATE' for c in self.catalog.cases.values()),
            fruit_targets_reviewed=len(reviewed),image_overviews_reviewed=len(image),morphology_heads=dict(Counter(e['decision']['morphology'] for e in fruit)),
            elongated_targets_with_evidence=len(elongated),size_yes_targets_with_artifact=len(size),reference_targets=len(reference),
            derivative_research_shortlist_targets=len(shortlist),independent_fruits_verified=None,multiview_verified=False,
            distinct_proxy_groups_seen=len({self.catalog.groups[e['case_id']] for e in heads}),
            distinct_proxy_reference_groups=len({self.catalog.groups[e['case_id']] for e in reference}),
            scene_independence='UNKNOWN',training_authorized=False,PROTOCOL_PENDING=True,READY_FOR_CUT=False,
            meaning='Scoped human observations only; shortlist is feasibility review, not GT, independent samples or training permission')

    def csv_export(self):
        stream=io.StringIO(newline='');fields=['event_id','supersedes','reviewer','reviewed_utc','case_id','scope','target_id','roi_xyxy_px','target_description','single_fruit_confirmed',
            'morphology','size_confirmation','reference_assessment','research_interest','review_status','notes','evidence','binding_json','decision_json','training_authorized']
        writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader()
        for e in self.events():
            row={k:e[k] for k in ('event_id','supersedes','reviewer','reviewed_utc','case_id','scope','review_status','notes','evidence','training_authorized')}
            row.update(target_id=e['target']['target_id'],roi_xyxy_px=encoded(e['target']['roi_xyxy_px']).decode().strip(),
                target_description=e['target']['description'],single_fruit_confirmed=e['single_fruit_confirmed'],
                binding_json=encoded(e['binding']).decode().strip(),decision_json=encoded(e['decision']).decode().strip())
            row.update({k:e['decision'][k] for k in ('morphology','size_confirmation','reference_assessment','research_interest')})
            writer.writerow({k:("'"+str(v) if isinstance(v,str) and v.lstrip().startswith(('=','+','-','@','\t','\r')) else v) for k,v in row.items()})
        return stream.getvalue()
