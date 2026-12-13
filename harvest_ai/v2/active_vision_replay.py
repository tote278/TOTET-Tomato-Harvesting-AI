"""Deterministic synthetic QA scenarios only. Does not read camera/model/robot data."""
from __future__ import annotations
import argparse,hashlib,json
from datetime import datetime,timedelta,timezone
from pathlib import Path
from .active_vision import ActiveVisionEpisode,AssociationEvidence,EvidenceRef,IdentityEvidence,Observation
from .offline_output import new_offline_output_path

SCENARIOS=('target-change','caller-zero-counter','capture-timeout','missing-calibration')
V2=Path(__file__).resolve().parent


class VirtualClock:
    def __init__(self):self.seconds=0.
    def __call__(self):return self.seconds


def run_scenario(name):
    if name not in SCENARIOS:raise ValueError('Unknown synthetic QA scenario')
    clock=VirtualClock();origin=datetime(2026,11,2,tzinfo=timezone.utc)
    episode=ActiveVisionEpisode('SYNTHETIC-FRUIT-A',reference_utc=origin.isoformat().replace('+00:00','Z'),clock=clock,data_kind='SYNTHETIC_TEST')
    decision=episode.begin()
    def observation(index,fruit=None,verified=False):
        fruit=fruit or episode.selected_fruit_entity_id;frame='SYNTHETIC-FRAME-'+str(index)
        source=hashlib.sha256(('SYNTHETIC-NO-IMAGE-'+str(index)).encode()).hexdigest()
        def ref(kind):return EvidenceRef('SYNTHETIC-'+kind+'-'+str(index),'c'*64,episode.episode_id,fruit,frame,source)
        return Observation(data_kind='SYNTHETIC_TEST',episode_id=episode.episode_id,fruit_id=fruit,frame_id=frame,
            view_id='SYNTHETIC-VIEW-'+str(index),captured_utc=(origin+timedelta(seconds=index)).isoformat().replace('+00:00','Z'),source_sha256=source,
            identity=IdentityEvidence('VERIFIED','REVIEWED_IDENTITY',ref('IDENTITY')),
            association=AssociationEvidence('VERIFIED' if verified else 'UNKNOWN',fruit,'SYNTHETIC-PEDICEL' if verified else None,'individual_pedicel',ref('ASSOCIATION') if verified else None),
            camera_id='SYNTHETIC-CAMERA',stream_profile_id='SYNTHETIC-PROFILE',coordinate_frame='camera_optical',uses_3d=verified,
            calibration_id=None,calibration_sha256=None)
    if name=='target-change':
        clock.seconds=1;decision=episode.observe(decision.request_id,observation(1),observation_count=0)
        clock.seconds=2;episode.observe(decision.request_id,observation(2,fruit='SYNTHETIC-FRUIT-B'),observation_count=0)
    elif name=='caller-zero-counter':
        for index in range(1,5):
            clock.seconds=index;decision=episode.observe(decision.request_id,observation(index),observation_count=0)
    elif name=='capture-timeout':clock.seconds=10;episode.poll()
    else:clock.seconds=1;episode.observe(decision.request_id,observation(1,verified=True))
    return dict(schema='totet.v2.active_vision_synthetic_qa_v1',scenario=name,data_kind='SYNTHETIC_TEST',
        empirical_camera_or_robot_result=False,images_or_xyz_created=0,READY_FOR_CUT=False,
        decisions=[d.payload() for d in episode.history])


def write_trace(path,text):
    path=new_offline_output_path(path,v2_root=V2)
    with path.open('x',encoding='utf-8') as stream:stream.write(text)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--scenario',choices=(*SCENARIOS,'all'),default='all')
    parser.add_argument('--output',type=Path,help='Optional NEW JSON trace, exclusive creation; never a capture bundle')
    args=parser.parse_args();result=[run_scenario(s) for s in SCENARIOS] if args.scenario=='all' else run_scenario(args.scenario)
    text=json.dumps(result,indent=2,allow_nan=False)+'\n'
    if args.output:
        write_trace(args.output,text)
        print(f'PASS synthetic software QA trace: {args.output}; no camera experiment; READY_FOR_CUT=false')
    else:print(text)


if __name__=='__main__':main()
