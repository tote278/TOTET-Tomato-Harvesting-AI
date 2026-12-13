"""Draft schema checks; synthetic dictionaries are not experimental annotations."""
import json
from pathlib import Path
from copy import deepcopy
import pytest
from jsonschema import Draft202012Validator

SCHEMA=json.loads((Path(__file__).parents[1]/'schemas/model_io.schema.json').read_text())
CHECK=Draft202012Validator(SCHEMA)


def sample():
    return dict(schema='totet.v41.model_io_proposed_v1',artifact_kind='HUMAN_OBSERVATION',
        frame_id='SYNTHETIC',source_sha256='1'*64,model_sha256=None,entities=[dict(
        observation_id='SYNTHETIC-junction',role='support_junction',visibility='UNKNOWN',bbox=None,
        xy=None,visible_segments=[],mask_sha256=None,evidence_refs=[],morphology=None,maturity=None)],
        associations=[],annotation_status='UNVERIFIED',PROTOCOL_PENDING=True,training_authorized=False,
        execution_authorized=False,READY_FOR_CUT=False)


def test_proposed_schema_valid_and_unknown_has_no_geometry():
    Draft202012Validator.check_schema(SCHEMA);CHECK.validate(sample())
    x=sample();x['entities'][0]['xy']=[1,2];assert list(CHECK.iter_errors(x))


@pytest.mark.parametrize('change',[{'annotation_status':'VERIFIED_GT'},{'training_authorized':True},
    {'execution_authorized':True},{'artifact_kind':'PREDICTION'}])
def test_no_gt_execution_or_unbound_prediction(change):
    x=sample();x.update(change);assert list(CHECK.iter_errors(x))


def test_eight_distinct_roles_and_visible_landmark():
    roles=SCHEMA['properties']['entities']['items']['properties']['role']['enum']
    assert len(roles)==8 and all(n in roles for n in ('individual_pedicel','peduncle','petiole','calyx','fruit_attachment','support_junction'))
    x=sample();x['entities'][0]['visibility']='VISIBLE';assert list(CHECK.iter_errors(x))
    x['entities'][0]['xy']=[11,20];CHECK.validate(x)


def test_prediction_requires_its_model_fingerprint():
    x=sample();x.update(artifact_kind='PREDICTION',model_sha256='2'*64);CHECK.validate(x)
