"""SYNTHETIC_TEST ONLY: fixtures create pixels exclusively in test TemporaryDirectory."""
from copy import deepcopy
from pathlib import Path
from uuid import uuid4
from PIL import Image


def imported(root,orientation=1):
    from harvest_ai.v2.import_rgb import import_images
    root=Path(root);source=root/'SYNTHETIC-input';source.mkdir()
    image=Image.new('RGB',(40,20),(30,170,80));exif=Image.Exif();exif[274]=orientation
    exif[36867]='2026:10:31 10:20:30'  # No offset: capture UTC must stay UNKNOWN.
    image.save(source/'SYNTHETIC.jpg',exif=exif)
    output=root/'SYNTHETIC-bundle'
    import_images(source,output,data_kind='SYNTHETIC_TEST')
    import json
    return json.loads((output/'manifest.json').read_text(encoding='utf-8')),output


def annotated(bundle):
    b=deepcopy(bundle);frame=b['frames'][0]['frame_id'];sha=b['frames'][0]['rgb']['sha256']
    b['entities']=[{'entity_id':'F1','entity_type':'fruit','identity_evidence_ids':['E1']},
        {'entity_id':'P1','entity_type':'individual_pedicel','identity_evidence_ids':['E1']}]
    b['evidence']=[{'evidence_id':'E1','frame_ids':[frame],'observation_ids':['O1','O2'],
        'source_hashes':{frame:sha},'kind':'direct_rgb','annotator':'SYNTHETIC TEST ONLY',
        'recorded_utc':'2026-10-31T01:00:00Z','notes':'Synthetic pixels; no biological GT'}]
    b['observations']=[{'observation_id':'O1','frame_id':frame,'entity_id':'F1','presence':'present',
        'visibility':'visible','localization_status':'observed','evidence_basis':'direct_rgb',
        'bbox_xyxy_px':[1,1,10,10],'visible_polygons':[],'visible_segments':[],'landmarks':[],
        'occlusion_causes':[],'ripeness':'unknown','morphology':'unknown','evidence_ids':['E1'],
        'annotation_status':'PROTOCOL_PENDING'}]
    other=deepcopy(b['observations'][0]);other.update(observation_id='O2',entity_id='P1',visibility='unknown',localization_status='unlocalized',evidence_basis=None,bbox_xyxy_px=None,ripeness=None,morphology=None)
    b['observations'].append(other)
    b['associations']=[{'association_id':'A1','fruit_id':'F1','pedicel_id':None,
        'candidate_pedicel_ids':['P1'],'status':'ambiguous','evidence_ids':['E1'],'reason':'Synthetic unclear connection'}]
    b['review_events']=[{'review_id':str(uuid4()),'target':{'collection':'observations','id':'O1','field_path':''},
        'verdict':'DRAFT_SAVED','reviewer':'SYNTHETIC TEST ONLY','reviewed_utc':'2026-10-31T01:00:00Z',
        'notes':'Temporary fixture, not approval','evidence_ids':['E1'],'protocol_sha256':None,'supersedes_event_id':None}]
    b['review_events'].append({'review_id':str(uuid4()),'target':{'collection':'associations','id':'A1','field_path':''},
        'verdict':'AMBIGUOUS','reviewer':'SYNTHETIC TEST ONLY','reviewed_utc':'2026-10-31T01:00:00Z',
        'notes':'Temporary ambiguous association, not a real review','evidence_ids':['E1'],'protocol_sha256':None,'supersedes_event_id':None})
    other_event=deepcopy(b['review_events'][0]);other_event.update(review_id=str(uuid4()),target={'collection':'observations','id':'O2','field_path':''})
    b['review_events'].append(other_event)
    return b


def confirmed(bundle,root):
    """Simulate an EXTERNAL protocol artifact for structural tests, never biological approval."""
    from harvest_ai.v2.validator import sha256,object_hash
    b=deepcopy(bundle);path=Path(root)/'SYNTHETIC-PROTOCOL.txt';path.write_text('SYNTHETIC TEST ONLY: no anatomical protocol approved',encoding='utf-8');digest=sha256(path)
    b['source_files'].append({'path':path.name,'sha256':digest,'bytes':path.stat().st_size,'role':'PROTOCOL'});b['source_manifest_sha256']=object_hash(b['source_files'])
    b['protocol']={'status':'EXTERNALLY_CONFIRMED','protocol_id':'SYNTHETIC-EXTERNAL-PROTOCOL','source':{'path':path.name,'sha256':digest},
        'approval':{'reviewer':'SYNTHETIC TEST ONLY','approved_utc':'2026-10-31T00:00:00Z','evidence_ids':['E1']}}
    for e in b['review_events']:e['protocol_sha256']=digest
    return b
