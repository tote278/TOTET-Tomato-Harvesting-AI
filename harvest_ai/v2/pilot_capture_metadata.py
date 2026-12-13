"""Validate a28-slot RGB capture plan/log. Never imports, labels or creates a real bundle."""
from __future__ import annotations
import argparse,json,re
from collections import Counter,defaultdict
from pathlib import Path
from PIL import Image,ImageOps
from .active_vision import parse_utc
from .offline_output import new_offline_output_path
from .validator import load_json,safe_path,sha256

V2=Path(__file__).resolve().parent
SCHEMA='totet.v2.rgb_pilot_capture_plan_v1'
TOP={'schema','plan_only','data_kind','plan_id','description','captures','READY_FOR_CUT'}
ROW={'capture_id','frame_id','plant_id','session_id','fruit_id','view_id','capture_role','split_group_id','dataset_split',
     'capture_status','image_path','source_sha256','oriented_width','oriented_height','captured_utc','timestamp_reason','identity_evidence_note'}


def capture_plan_template():
    rows=[]
    for plant in ('P001','P002'):
        session='S001'
        for context in ('CONTEXT_WIDE','CONTEXT_TRUSS'):
            ident=f'{plant}-{session}-{context}'
            rows.append(dict(capture_id=ident,frame_id=ident,plant_id=plant,session_id=session,fruit_id=None,view_id=ident,
                capture_role=context,split_group_id='GROUP-'+plant,dataset_split='UNASSIGNED'))
        for n in range(1,4):
            fruit=f'{plant}-F{n:02d}'
            for view in range(1,5):
                ident=f'{plant}-{session}-F{n:02d}-V{view:02d}'
                rows.append(dict(capture_id=ident,frame_id=ident,plant_id=plant,session_id=session,fruit_id=fruit,view_id=ident,
                    capture_role='TARGET_VIEW',split_group_id='GROUP-'+plant,dataset_split='UNASSIGNED'))
    for row in rows:
        row.update(capture_status='PLANNED',image_path=None,source_sha256=None,oriented_width=None,oriented_height=None,
                   captured_utc=None,timestamp_reason='PLANNED: no capture time recorded',identity_evidence_note=None)
    return dict(schema=SCHEMA,plan_only=True,data_kind='CAPTURE_PLAN_NOT_DATASET',plan_id='TOTET-V2-GATEA-28-PLAN',
        description='PROPOSED IDs and28capture slots only:2plants x3fruits x4views plus4contexts. No actual image, identity, annotation or approval claimed.',
        captures=rows,READY_FOR_CUT=False)


def validate_capture_plan(value,*,images_root=None,require_captured=False):
    errors=[];warnings=[];verified=0
    def fail(reason):errors.append(reason)
    if not isinstance(value,dict) or value.keys()!=TOP or value.get('schema')!=SCHEMA or value.get('plan_only') is not True or value.get('data_kind')!='CAPTURE_PLAN_NOT_DATASET' or value.get('READY_FOR_CUT') is not False:
        fail('STRICT_CAPTURE_PLAN_SCHEMA_REQUIRED');rows=[]
    else:
        rows=value['captures']
        if not isinstance(value['plan_id'],str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.:-]{0,159}',value['plan_id']):fail('PLAN_ID_INVALID')
        if not isinstance(value['description'],str) or not value['description'].strip():fail('DESCRIPTION_REQUIRED')
    if not isinstance(rows,list):fail('CAPTURES_ARRAY_REQUIRED');rows=[]
    if len(rows)!=28:fail('EXPECTED_28_CAPTURE_SLOTS')
    seen={key:set() for key in ('capture_id','frame_id','view_id')};plant_groups=defaultdict(set);plant_splits=defaultdict(set)
    fruit_plants=defaultdict(set);fruit_splits=defaultdict(set);fruit_counts=Counter();roles=Counter();plants=set();sources=set()
    group_splits=defaultdict(set);plant_fruits=defaultdict(set);plant_roles=defaultdict(Counter)
    for index,row in enumerate(rows):
        if not isinstance(row,dict) or row.keys()!=ROW:fail(f'ROW_{index}:STRICT_FIELDS_REQUIRED');continue
        if not all(isinstance(row[k],str) and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.:-]{0,159}',row[k]) for k in ('capture_id','frame_id','plant_id','session_id','view_id','split_group_id')):
            fail(f'ROW_{index}:IDENTIFIER_INVALID');continue
        if not all(isinstance(row[k],str) for k in ('capture_role','dataset_split','capture_status')):
            fail(f'ROW_{index}:STRING_ENUM_REQUIRED');continue
        for key in seen:
            if row[key] in seen[key]:fail(f'ROW_{index}:DUPLICATE_{key}')
            seen[key].add(row[key])
        plant=row['plant_id'];fruit=row['fruit_id'];plants.add(plant);roles[row['capture_role']]+=1
        plant_roles[plant][row['capture_role']]+=1;group_splits[row['split_group_id']].add(row['dataset_split'])
        plant_groups[plant].add(row['split_group_id']);plant_splits[plant].add(row['dataset_split'])
        if row['dataset_split'] not in ('UNASSIGNED','train','val','test'):fail(f'ROW_{index}:DATASET_SPLIT_INVALID')
        if row['capture_role']=='TARGET_VIEW':
            if not isinstance(fruit,str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.:-]{0,159}',fruit):fail(f'ROW_{index}:FRUIT_ID_REQUIRED');continue
            fruit_counts[fruit]+=1;fruit_plants[fruit].add(plant);fruit_splits[fruit].add(row['dataset_split'])
            plant_fruits[plant].add(fruit)
        elif row['capture_role'] not in ('CONTEXT_WIDE','CONTEXT_TRUSS') or fruit is not None:fail(f'ROW_{index}:CONTEXT_ROLE_OR_FRUIT_INVALID')
        if not isinstance(row['timestamp_reason'],str) or not row['timestamp_reason'].strip():fail(f'ROW_{index}:TIMESTAMP_REASON_REQUIRED')
        captured=row['capture_status']=='CAPTURED'
        if not captured:
            if row['capture_status']!='PLANNED':fail(f'ROW_{index}:CAPTURE_STATUS_INVALID')
            if any(row[k] is not None for k in ('image_path','source_sha256','oriented_width','oriented_height','captured_utc','identity_evidence_note')):
                fail(f'ROW_{index}:PLANNED_SLOT_CANNOT_CLAIM_SOURCE_OR_IDENTITY')
            continue
        if row['captured_utc'] is not None:
            try:parse_utc(row['captured_utc'])
            except (ValueError,TypeError):fail(f'ROW_{index}:UTC_TIMESTAMP_INVALID')
        else:warnings.append(f'ROW_{index}:CAPTURE_TIME_UNKNOWN_NOT_REPLAY_READY')
        if row['identity_evidence_note'] is not None and not isinstance(row['identity_evidence_note'],str):fail(f'ROW_{index}:IDENTITY_NOTE_INVALID')
        if images_root is None:fail(f'ROW_{index}:EXPLICIT_IMAGES_ROOT_REQUIRED');continue
        try:
            path=safe_path(images_root,row['image_path'])
            if not isinstance(row['source_sha256'],str) or not re.fullmatch(r'[a-f0-9]{64}',row['source_sha256']) or sha256(path)!=row['source_sha256']:
                raise ValueError('SOURCE_SHA_MISMATCH')
            if row['source_sha256'] in sources:raise ValueError('DUPLICATE_SOURCE_FILE')
            sources.add(row['source_sha256'])
            with Image.open(path) as raw:
                if getattr(raw,'n_frames',1)!=1:raise ValueError('MULTIFRAME_IMAGE_UNSUPPORTED')
                image=ImageOps.exif_transpose(raw)
                if type(row['oriented_width']) is not int or type(row['oriented_height']) is not int or image.size!=(row['oriented_width'],row['oriented_height']):
                    raise ValueError('ORIENTED_DIMENSIONS_MISMATCH')
                image.load()
            verified+=1
        except (ValueError,OSError,TypeError) as exc:fail(f'ROW_{index}:{exc}')
    if len(plants)!=2 or roles!={'CONTEXT_WIDE':2,'CONTEXT_TRUSS':2,'TARGET_VIEW':24} or len(fruit_counts)!=6 or any(n!=4 for n in fruit_counts.values()):
        fail('EXPECTED_2_PLANTS_6_FRUITS_4_VIEWS_AND_4_CONTEXTS')
    if any(len(plant_fruits[p])!=3 or plant_roles[p]!={'CONTEXT_WIDE':1,'CONTEXT_TRUSS':1,'TARGET_VIEW':12} for p in plants):
        fail('EXPECTED_3_FRUITS_4_VIEWS_2_CONTEXTS_PER_PLANT')
    if any(len(g)!=1 for g in plant_groups.values()) or any(len(s)!=1 for s in plant_splits.values()) or any(len(s)!=1 for s in fruit_splits.values()) or any(len(p)!=1 for p in fruit_plants.values()) or any(len(s)!=1 for s in group_splits.values()):
        fail('SPLIT_GROUP_OR_FRUIT_PLANT_LEAKAGE')
    if require_captured and verified!=28:fail('MISSING_REAL_CAPTURES:all28slots must reference verified source files')
    return dict(schema='totet.v2.rgb_pilot_metadata_check_v1',valid=not errors,errors=errors,warnings=warnings,
        capture_slots=len(rows),captured_verified=verified,plan_only=True,metadata_only=True,
        dataset_ready_for_training=False,biological_protocol='PROTOCOL_PENDING',real_capture_bundle_created=False,READY_FOR_CUT=False)


def write_template(path):
    path=new_offline_output_path(path,v2_root=V2)
    with path.open('x',encoding='utf-8') as stream:json.dump(capture_plan_template(),stream,indent=2);stream.write('\n')


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('manifest',type=Path,nargs='?')
    parser.add_argument('--images-root',type=Path);parser.add_argument('--require-captured',action='store_true')
    parser.add_argument('--write-template',type=Path)
    args=parser.parse_args()
    if args.write_template:
        if args.manifest or args.images_root or args.require_captured:parser.error('Template creation cannot also validate capture data')
        write_template(args.write_template);print(f'PASS plan-only template: {args.write_template};0images/0real bundles created');return 0
    if not args.manifest:parser.error('Supply a capture-plan/log JSON or --write-template')
    try:result=validate_capture_plan(load_json(args.manifest),images_root=args.images_root,require_captured=args.require_captured)
    except (ValueError,OSError,TypeError) as exc:result=dict(valid=False,errors=[str(exc)],READY_FOR_CUT=False)
    print(json.dumps(result,indent=2,ensure_ascii=False));return 0 if result['valid'] else 2


if __name__=='__main__':raise SystemExit(main())
