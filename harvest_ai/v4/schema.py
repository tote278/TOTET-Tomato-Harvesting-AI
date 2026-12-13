"""Versioned strict human-observation contract. No VERIFIED/GT approval enum."""
from copy import deepcopy
from jsonschema import Draft202012Validator, FormatChecker

TEXT={'type':'string','minLength':1,'maxLength':12000,'pattern':r'\S'}
ID={'type':'string','pattern':r'^[A-Za-z0-9][A-Za-z0-9_.:-]{0,159}$'}
SHA={'type':'string','pattern':'^[a-f0-9]{64}$'}
UUID={'type':'string','format':'uuid','pattern':'^[0-9a-f-]{36}$'}
POINT={'type':'array','items':{'type':'number'},'minItems':2,'maxItems':2}
BOX={'type':'array','items':{'type':'number'},'minItems':4,'maxItems':4}


def nullable(value):return {'anyOf':[deepcopy(value),{'type':'null'}]}
def enum(*values):return {'enum':list(values)}
def obj(properties):return {'type':'object','additionalProperties':False,'properties':properties,'required':list(properties)}


EVENT_SCHEMA={'$schema':'https://json-schema.org/draft/2020-12/schema',
    '$id':'urn:totet:v4:pair_observation_v1',**obj(dict(
    schema={'const':'totet.v4.pair_observation_v1'},event_id=UUID,
    reviewed_utc={'type':'string','format':'date-time','pattern':'Z$'},reviewer={**TEXT,'maxLength':160},
    review_episode_id=UUID,catalog_sha256=SHA,protocol_sha256=SHA,frame_id=ID,source_sha256=SHA,
    fruit_id=ID,pedicel_id=nullable(ID),prediction_id=nullable(ID),fruit_bbox=BOX,
    identity=enum('SAME_TARGET','LOST','DIFFERENT_TARGET','UNKNOWN'),previous_event_id=nullable(UUID),identity_evidence=TEXT,
    ripeness=enum('FULLY_RIPE_OBSERVED','HALF_RIPE_OBSERVED','UNRIPE_OBSERVED','UNKNOWN'),
    morphology=enum('ELONGATED_OBSERVED','ROUND_OR_OTHER','UNKNOWN'),fruit_evidence=TEXT,
    attachment=obj(dict(status=enum('VISIBLE','OCCLUDED','UNKNOWN'),xy=nullable(POINT),evidence=TEXT)),
    pedicel=obj(dict(part_type=enum('individual_pedicel','peduncle','petiole','unresolved'),
        visibility=enum('VISIBLE','PARTIAL','OCCLUDED','UNKNOWN'),
        segments={'type':'array','maxItems':64,'items':{'type':'array','minItems':2,'maxItems':1000,'items':POINT}},evidence=TEXT)),
    association=enum('OBSERVED_CONTINUOUS','UNKNOWN','AMBIGUOUS','NEIGHBOR_PEDICEL'),association_evidence=TEXT,
    difficulties={'type':'array','uniqueItems':True,'items':enum('Y_CROSSING','LEAF_OCCLUSION','NEIGHBOR_FRUIT','BLUR','OTHER')},
    notes=TEXT,evidence=TEXT,manual_inspection={'const':True},single_fruit_attestation={'const':True},review_status=enum('REVIEWED','NEEDS_RECHECK'),
    supersedes=nullable(UUID),annotation_status={'const':'PROTOCOL_PENDING'},gt_status={'const':'UNVERIFIED'},
    execution_authorized={'const':False},READY_FOR_CUT={'const':False}))}
CHECKER=Draft202012Validator(EVENT_SCHEMA,format_checker=FormatChecker())

SOURCE_SCHEMA=obj(dict(path=TEXT,sha256=SHA,bytes={'type':'integer','minimum':1,'maximum':32*1024*1024},
    source_ref=TEXT,source_split=enum('train','val','test','UNASSIGNED','UNKNOWN'),
    current_split=enum('train','val','test','UNASSIGNED','UNKNOWN'),
    historical_splits={'type':'array','uniqueItems':True,'items':enum('train','val','test','UNASSIGNED','UNKNOWN')},license=TEXT,group_id=TEXT))
PREDICTION_SCHEMA=obj(dict(prediction_id=ID,candidate_id=ID,bbox=BOX,
    class_name=enum('l_fully_ripened','l_half_ripened','l_green','tomato'),
    confidence={'type':'number','minimum':0,'maximum':1},model_sha256=SHA))
CATALOG_SCHEMA={'$schema':'https://json-schema.org/draft/2020-12/schema','$id':'urn:totet:v4:fruit_first_catalog_v1',
    **obj(dict(schema={'const':'totet.v4.fruit_first_catalog_v1'},data_kind=enum('REAL_OFFLINE','SYNTHETIC_TEST'),
    protocol_sha256=SHA,parent_v2=nullable(obj(dict(bundle_id=TEXT,snapshot_sha256=SHA,source_manifest_sha256=SHA,predictions_sha256=nullable(SHA)))),
    frames={'type':'array','minItems':1,'maxItems':2000,'items':obj(dict(frame_id=ID,view_id=ID,
        captured_utc=nullable({'type':'string','format':'date-time'}),width={'type':'integer','minimum':1,'maximum':30000},
        height={'type':'integer','minimum':1,'maximum':30000},source=SOURCE_SCHEMA,
        predictions={'type':'array','maxItems':1000,'items':PREDICTION_SCHEMA}))}))}
CACHE_SCHEMA={'$schema':'https://json-schema.org/draft/2020-12/schema','$id':'urn:totet:v4:cached_fruit_predictions_v1',
    **obj(dict(schema={'const':'totet.v4.cached_fruit_predictions_v1'},frames={'type':'array','maxItems':2000,
        'items':obj(dict(frame_id=ID,source_sha256=SHA,predictions={'type':'array','maxItems':1000,'items':PREDICTION_SCHEMA}))}))}
CATALOG_CHECKER=Draft202012Validator(CATALOG_SCHEMA,format_checker=FormatChecker())


def validate_shape(event):
    errors=list(CHECKER.iter_errors(event))
    if errors:raise ValueError('Event schema: '+errors[0].message)
