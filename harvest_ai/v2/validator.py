"""Draft2020-12 plus source/graph/provenance checks. Never a biological approval."""
from __future__ import annotations
import argparse,hashlib,json,math,re
from pathlib import Path
from datetime import datetime,timezone
from PIL import Image,ImageOps
try:
    from jsonschema import Draft202012Validator,FormatChecker
except ImportError as exc:
    raise ImportError('V2 requires jsonschema; use base Python with harvest_ai/v2/requirements.txt. No auto-install.') from exc

ROOT=Path(__file__).resolve().parent
SCHEMA_PATH=ROOT/'schemas/capture_bundle.schema.json'


def sha256(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def canonical(value):return json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False)
def object_hash(value):return hashlib.sha256(canonical(value).encode('utf-8')).hexdigest()


def load_json(path):
    def pairs(items):
        result={}
        for key,value in items:
            if key in result:raise ValueError(f'duplicate JSON key: {key}')
            result[key]=value
        return result
    def nonfinite(value):raise ValueError(f'nonfinite JSON value: {value}')
    return json.loads(Path(path).read_text(encoding='utf-8'),object_pairs_hook=pairs,parse_constant=nonfinite)


def safe_path(root,relative):
    if not isinstance(relative,str) or not relative or '\\' in relative or ':' in relative or Path(relative).is_absolute() or '..' in Path(relative).parts:
        raise ValueError('unsafe relative source path')
    path=(Path(root)/relative).resolve()
    if not path.is_relative_to(Path(root).resolve()):raise ValueError('source path escapes bundle')
    return path


def orientation_matrix(code,width,height):
    values={1:[[1,0,0],[0,1,0],[0,0,1]],2:[[-1,0,width-1],[0,1,0],[0,0,1]],
        3:[[-1,0,width-1],[0,-1,height-1],[0,0,1]],4:[[1,0,0],[0,-1,height-1],[0,0,1]],
        5:[[0,1,0],[1,0,0],[0,0,1]],6:[[0,-1,height-1],[1,0,0],[0,0,1]],
        7:[[0,-1,height-1],[-1,0,width-1],[0,0,1]],8:[[0,1,0],[-1,0,width-1],[0,0,1]]}
    if code not in values:raise ValueError('unsupported EXIF orientation')
    return values[code]


def capture_time(exif):
    original=exif.get(36867);raw=original or exif.get(306);offset=exif.get(36881)
    if original and offset:
        try:
            parsed=datetime.strptime(str(raw),'%Y:%m:%d %H:%M:%S')
            parsed=datetime.fromisoformat(parsed.isoformat()+str(offset))
            return parsed.astimezone(timezone.utc).isoformat(),str(raw),'EXIF_WITH_OFFSET','Explicit EXIF timestamp and timezone offset'
        except (ValueError,TypeError):pass
    reason='EXIF DateTime is not DateTimeOriginal; capture time remains UNKNOWN' if raw and not original else 'No valid timezone-aware EXIF DateTimeOriginal; file mtime is not capture time'
    return None,str(raw) if raw else None,'UNKNOWN',reason


def validate_bundle(bundle,root,allow_synthetic=False):
    errors=[];warnings=['PROTOCOL_PENDING is not biological approval; READY_FOR_CUT=false.']
    try:canonical(bundle)
    except (TypeError,ValueError) as exc:return {'valid':False,'errors':[str(exc)],'warnings':warnings,'READY_FOR_CUT':False}
    schema=load_json(SCHEMA_PATH);checker=Draft202012Validator(schema,format_checker=FormatChecker())
    for error in checker.iter_errors(bundle):errors.append(f"/{'/'.join(map(str,error.absolute_path))}: {error.message}")
    if errors:return {'valid':False,'errors':errors,'warnings':warnings,'READY_FOR_CUT':False}
    def fail(message):errors.append(message)
    if bundle['data_kind']=='SYNTHETIC_TEST' and not allow_synthetic:fail('synthetic fixture cannot enter real pilot validation')
    if bundle['synthetic_fixture']!=(bundle['data_kind']=='SYNTHETIC_TEST'):fail('synthetic marker/data_kind mismatch')
    if bundle['data_kind']=='SYNTHETIC_TEST' and Path(root).resolve().is_relative_to((ROOT/'pilot/real').resolve()):fail('synthetic data forbidden in real pilot namespace')
    collections={'frames':'frame_id','entities':'entity_id','observations':'observation_id','associations':'association_id',
        'evidence':'evidence_id','review_events':'review_id','coverage':'coverage_id','cut_candidates':'candidate_id'}
    indices={};all_ids=set()
    for name,key in collections.items():
        indices[name]={}
        for record in bundle[name]:
            identifier=record[key]
            if identifier in all_ids:fail(f'duplicate/global ID: {identifier}')
            all_ids.add(identifier);indices[name][identifier]=record
    frames,entities,observations,evidence=map(indices.get,['frames','entities','observations','evidence'])
    pending=bundle['protocol']['status']=='PROTOCOL_PENDING'
    def refs(ids,table,context):
        if len(ids)!=len(set(ids)):fail(f'{context}: duplicate references')
        for identifier in ids:
            if identifier not in table:fail(f'{context}: missing reference {identifier}')
    def point(xy,frame,context):
        if xy is None:return
        if not all(isinstance(n,(int,float)) and not isinstance(n,bool) and math.isfinite(n) for n in xy):fail(f'{context}: nonfinite point');return
        if not (0<=xy[0]<=frame['width']-1 and 0<=xy[1]<=frame['height']-1):fail(f'{context}: point bounds')
    def box(b,frame,context):
        if b is not None and not (0<=b[0]<b[2]<=frame['width'] and 0<=b[1]<b[3]<=frame['height']):fail(f'{context}: bbox bounds/order')
    def attributed(ids,context):
        refs(ids,evidence,context)
        if not ids:fail(f'{context}: human evidence required')
    def bound_evidence(ids,fid,observation_ids,context):
        for eid in ids:
            e=evidence.get(eid)
            if e and (fid not in e['frame_ids'] or e['kind']!='direct_rgb' or not set(observation_ids)<=set(e['observation_ids'])):fail(f'{context}: evidence kind/frame/observation target mismatch')
    def latest_root(collection,identifier):
        values=[e for e in bundle['review_events'] if e['target']=={'collection':collection,'id':identifier,'field_path':''}]
        if not values:return None
        clock=lambda e:datetime.fromisoformat(e['reviewed_utc'].replace('Z','+00:00'))
        latest=max(map(clock,values));last=[e for e in values if clock(e)==latest]
        if len({e['verdict'] for e in last})>1:fail('equal-time review conflict; cannot select latest verdict');return None
        return last[-1]['verdict']
    def geometry(record,frame,context,landmark=False):
        hidden=record['visibility'] in ('fully_occluded','out_of_frame','unknown') or record['presence']!='present'
        localized=record['localization_status']=='observed'
        if record['localization_status']=='cross_view_measured':fail(f'{context}: cross-view measured geometry not implemented in RGB pilot')
        has_geometry=record.get('xy_px') is not None if landmark else record['bbox_xyxy_px'] is not None or bool(record['visible_polygons'] or record['visible_segments'])
        if hidden and (has_geometry or localized):fail(f'{context}: invisible/unconfirmed presence must have null geometry and unlocalized status')
        if localized and (not has_geometry or record['evidence_basis']!='direct_rgb'):fail(f'{context}: observed requires visible geometry/direct_rgb evidence')
        if has_geometry and not localized:fail(f'{context}: geometry without observed localization')
        if not has_geometry and record['evidence_basis'] is not None:fail(f'{context}: unlocalized geometry must not claim measured evidence_basis')
        if record['presence']=='absent_confirmed' and record['localization_status']!='not_applicable':fail(f'{context}: confirmed absence requires not_applicable localization')
        if landmark:point(record['xy_px'],frame,context)
        else:
            box(record['bbox_xyxy_px'],frame,context)
            for polygon in record['visible_polygons']:
                for xy in polygon:point(xy,frame,context)
            for segment in record['visible_segments']:
                for xy in segment:point(xy,frame,context)
        if has_geometry:attributed(record['evidence_ids'],context)
    files={}
    if bundle['source_manifest_sha256']!=object_hash(bundle['source_files']):fail('source manifest digest mismatch')
    for row in bundle['source_files']:
        if row['path'] in files:fail('duplicate source file path')
        files[row['path']]=row
        try:
            path=safe_path(root,row['path'])
            if not path.is_file() or path.stat().st_size!=row['bytes'] or sha256(path)!=row['sha256']:fail(f'source checksum/size mismatch: {row["path"]}')
        except (ValueError,OSError) as exc:fail(f'source path: {exc}')
    for f in frames.values():
        for key,role in [('raw','RAW_RGB'),('rgb','ORIENTED_RGB')]:
            ref=f[key];registered=files.get(ref['path'])
            if not registered or registered['sha256']!=ref['sha256'] or registered['role']!=role:fail(f'{f["frame_id"]}: unregistered/mismatched {key} hash')
        try:
            with Image.open(safe_path(root,f['raw']['path'])) as raw:
                if list(raw.size)!=[f['raw']['width'],f['raw']['height']]:fail('raw frame dimensions mismatch')
                code=raw.getexif().get(274,1)
                if code!=f['raw']['exif_orientation']:fail('EXIF orientation mismatch')
                exif=raw.getexif()
                try:details={**dict(exif),**dict(exif.get_ifd(34665))}
                except (KeyError,TypeError,ValueError):details=dict(exif)
                actual_time=capture_time(details)
                if (f['captured_utc'],f['timestamp_raw'],f['timestamp_status'])!=actual_time[:3]:fail('capture timestamp provenance differs from raw EXIF')
                if f['raw']['exif_orientation_present']!=(274 in exif):fail('EXIF orientation presence differs')
                if (f['camera_make'],f['camera_model'])!=(str(exif[271]) if exif.get(271) else None,str(exif[272]) if exif.get(272) else None):fail('camera make/model differ from recorded EXIF')
                expected=ImageOps.exif_transpose(raw).convert('RGB')
                with Image.open(safe_path(root,f['rgb']['path'])) as rgb:
                    if rgb.mode!='RGB' or rgb.size!=expected.size or list(rgb.size)!=[f['width'],f['height']] or rgb.tobytes()!=expected.tobytes():fail('oriented RGB pixels/dimensions differ from raw source')
                if f['raw_to_oriented']!=orientation_matrix(code,raw.width,raw.height):fail('raw-to-oriented transform mismatch')
        except (OSError,ValueError,KeyError) as exc:fail(f'frame image invalid: {exc}')
        if (f['captured_utc'] is None)!=(f['timestamp_status']=='UNKNOWN'):fail('capture timestamp must keep explicit UNKNOWN when no timezone')
    protocol=bundle['protocol']
    if pending:
        if any(protocol[key] is not None for key in ['protocol_id','source','approval']):fail('pending protocol cannot contain approval claims')
    else:
        if not protocol['protocol_id'] or not protocol['source'] or not protocol['approval']:fail('externally confirmed protocol lacks source and attributed approval')
        else:
            ref=protocol['source'];registered=files.get(ref['path'])
            if not registered or registered['sha256']!=ref['sha256'] or registered['role']!='PROTOCOL':fail('protocol source not hash-bound')
            attributed(protocol['approval']['evidence_ids'],'protocol approval')
    for key,value in bundle['capture'].items():
        if key!='unknown_reasons' and value is None and not bundle['capture']['unknown_reasons'].get(key):fail(f'capture {key}: UNKNOWN reason required')
    for e in evidence.values():
        refs(e['frame_ids'],frames,'evidence frames');refs(e['observation_ids'],observations,'evidence observations')
        if set(e['source_hashes'])!=set(e['frame_ids']):fail('evidence source hashes must bind all exact frame IDs')
        for fid,h in e['source_hashes'].items():
            if fid in frames and h!=frames[fid]['rgb']['sha256']:fail('evidence source hash mismatch')
        for oid in e['observation_ids']:
            if oid in observations and observations[oid]['frame_id'] not in e['frame_ids']:fail('evidence observation belongs to another frame')
    for e in entities.values():refs(e['identity_evidence_ids'],evidence,'entity identity')
    for o in observations.values():
        refs([o['frame_id']],frames,'observation frame');refs([o['entity_id']],entities,'observation entity');refs(o['evidence_ids'],evidence,'observation evidence')
        frame=frames.get(o['frame_id']);entity=entities.get(o['entity_id'])
        if frame:geometry(o,frame,o['observation_id'])
        bound_evidence(o['evidence_ids'],o['frame_id'],[o['observation_id']],'observation')
        if o['presence']=='absent_confirmed':
            attributed(o['evidence_ids'],'confirmed absence')
            if pending or latest_root('observations',o['observation_id'])!='GT_CORRECT':fail('confirmed absence needs external protocol and independent root review')
        if pending and o['annotation_status']!='PROTOCOL_PENDING':fail('pending observation cannot be protocol-confirmed')
        if entity and entity['entity_type']!='fruit' and (o['ripeness'] is not None or o['morphology'] is not None):fail('ripeness/morphology apply only to fruit')
        if entity and entity['entity_type']=='fruit' and (o['ripeness'] is None or o['morphology'] is None):fail('fruit requires explicit unknown or observed ripeness/morphology')
        for eid in o['evidence_ids']:
            if eid in evidence and o['frame_id'] not in evidence[eid]['frame_ids']:fail('observation evidence belongs to another frame')
        names=[k['name'] for k in o['landmarks']]
        if len(names)!=len(set(names)):fail('duplicate landmark names')
        for k in o['landmarks']:
            refs(k['evidence_ids'],evidence,'landmark evidence')
            bound_evidence(k['evidence_ids'],o['frame_id'],[o['observation_id']],'landmark')
            if frame:geometry(k,frame,'landmark '+k['name'],True)
            if k['presence']=='absent_confirmed':
                attributed(k['evidence_ids'],'confirmed landmark absence')
                if pending or latest_root('observations',o['observation_id'])!='GT_CORRECT':fail('confirmed landmark absence needs external protocol and independent root review')
    verified_fruits=set();verified_pedicels=set()
    for a in bundle['associations']:
        fruit=entities.get(a['fruit_id']);pedicel=entities.get(a['pedicel_id'])
        if not fruit or fruit['entity_type']!='fruit':fail('association fruit must reference fruit entity')
        refs(a['candidate_pedicel_ids'],entities,'association candidates');refs(a['evidence_ids'],evidence,'association evidence')
        for identifier in a['candidate_pedicel_ids']:
            if identifier in entities and entities[identifier]['entity_type']!='individual_pedicel':fail('candidate must be individual_pedicel, not WUR peduncle/petiole')
        if a['pedicel_id'] is not None and (not pedicel or pedicel['entity_type']!='individual_pedicel'):fail('association requires individual_pedicel entity')
        if a['status']=='verified':
            if pending:fail('PROTOCOL_PENDING cannot verify anatomical association')
            if pedicel is None:fail('verified association needs pedicel')
            attributed(a['evidence_ids'],'verified association')
            if a['fruit_id'] in verified_fruits or a['pedicel_id'] in verified_pedicels:fail('verified association cardinality must be1:1')
            verified_fruits.add(a['fruit_id']);verified_pedicels.add(a['pedicel_id'])
            if latest_root('associations',a['association_id'])!='GT_CORRECT':fail('verified association needs latest independent root review')
        targets={a['fruit_id'],*a['candidate_pedicel_ids'],*([a['pedicel_id']] if a['pedicel_id'] else [])}
        for eid in a['evidence_ids']:
            e=evidence.get(eid)
            if e and (e['kind']!='direct_rgb' or not all(any(o['entity_id']==entity_id and o['observation_id'] in e['observation_ids'] and o['frame_id'] in e['frame_ids'] for o in observations.values()) for entity_id in targets)):fail('association evidence does not bind exact fruit/pedicel observations')
    review_ids=set(indices['review_events'])
    for e in bundle['review_events']:
        target=e['target'];table=indices.get(target['collection'],{})
        if target['id'] not in table:fail('review event target reference mismatch')
        else:
            node=table[target['id']]
            try:
                for token in target['field_path'].split('/')[1:]:node=node[int(token)] if isinstance(node,list) else node[token.replace('~1','/').replace('~0','~')]
            except (KeyError,IndexError,ValueError,TypeError):fail('review field path does not exist on target')
        attributed(e['evidence_ids'],'review event')
        if e['supersedes_event_id'] is not None and e['supersedes_event_id'] not in review_ids:fail('supersedes unknown event')
        if e['supersedes_event_id']==e['review_id']:fail('review cannot supersede itself')
        previous=indices['review_events'].get(e['supersedes_event_id'])
        if previous and (previous['target']!=e['target'] or datetime.fromisoformat(previous['reviewed_utc'].replace('Z','+00:00'))>=datetime.fromisoformat(e['reviewed_utc'].replace('Z','+00:00'))):fail('supersedes requires same target/scope and later timestamp')
        expected_hash=None if pending else protocol['source']['sha256'] if protocol['source'] else None
        if e['protocol_sha256']!=expected_hash:fail('review protocol provenance mismatch')
        if pending and e['verdict'] in ('GT_CORRECT','GT_INCORRECT'):fail('PROTOCOL_PENDING cannot approve/reject anatomical GT')
        for eid in e['evidence_ids']:
            if eid in evidence and target['collection']=='observations':
                observation=observations.get(target['id'])
                if observation and observation['frame_id'] not in evidence[eid]['frame_ids']:fail('review evidence frame differs from target')
                if observation:bound_evidence([eid],observation['frame_id'],[observation['observation_id']],'review')
            if eid in evidence and target['collection']=='associations':
                association=indices['associations'].get(target['id'])
                root_events=[v for v in bundle['review_events'] if v['target']=={'collection':'associations','id':target['id'],'field_path':''}]
                current_time=max((datetime.fromisoformat(v['reviewed_utc'].replace('Z','+00:00')) for v in root_events),default=None)
                is_current=target['field_path']=='' and datetime.fromisoformat(e['reviewed_utc'].replace('Z','+00:00'))==current_time
                if is_current and association and eid not in association['evidence_ids']:fail('current association review evidence differs from current target evidence')
    for c in bundle['coverage']:
        refs([c['frame_id']],frames,'coverage frame');refs(c['evidence_ids'],evidence,'coverage evidence')
        if c['region_xyxy_px'] is not None and c['frame_id'] in frames:box(c['region_xyxy_px'],frames[c['frame_id']],'coverage region')
        if c['status']=='complete':
            if pending:fail('PROTOCOL_PENDING cannot certify coverage')
            attributed(c['evidence_ids'],'coverage')
            if latest_root('coverage',c['coverage_id'])!='GT_CORRECT':fail('coverage complete needs separate latest root review')
        bound_evidence(c['evidence_ids'],c['frame_id'],[],'coverage')
        if c['status']!='unknown':attributed(c['evidence_ids'],'partial/complete coverage')
    for c in bundle['cut_candidates']:
        a=indices['associations'].get(c['association_id'])
        if pending or not a or a['status']!='verified' or (c['fruit_id'],c['pedicel_id'])!=(a['fruit_id'],a['pedicel_id']):fail('offline cut candidate needs separately verified exact fruit/pedicel association and protocol')
        refs([c['frame_id']],frames,'candidate frame');attributed(c['evidence_ids'],'offline candidate')
        bound_evidence(c['evidence_ids'],c['frame_id'],[],'offline candidate')
        if c['status']=='ASSESSED_OFFLINE' and latest_root('cut_candidates',c['candidate_id'])!='GT_CORRECT':fail('assessed offline candidate needs separate latest root review')
        if c['frame_id'] in frames:point(c['xy_px'],frames[c['frame_id']],'candidate')
    return {'valid':not errors,'errors':errors,'warnings':warnings,'biological_protocol':protocol['status'],'READY_FOR_CUT':False}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('manifest',type=Path);p.add_argument('--allow-synthetic-tests',action='store_true');a=p.parse_args()
    try:
        value=load_json(a.manifest)
        if not isinstance(value,dict):raise ValueError('bundle must be a JSON object')
        bundle=value['bundle'] if value.get('snapshot_schema')=='totet.cherry_pedicel.snapshot.v1' else value
        root=a.manifest.parent.parent if value.get('snapshot_schema') else a.manifest.parent
        result=validate_bundle(bundle,root,allow_synthetic=a.allow_synthetic_tests)
    except (ValueError,OSError) as exc:result={'valid':False,'errors':[str(exc)],'READY_FOR_CUT':False}
    print(json.dumps(result,indent=2,ensure_ascii=False));return 0 if result['valid'] else 1


if __name__=='__main__':raise SystemExit(main())
