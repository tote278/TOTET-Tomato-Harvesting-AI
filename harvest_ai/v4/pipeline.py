"""Human-observation adapter around the unchanged V2 safety state machine.

No pixel detector/tracker, depth reconstruction, device API or robot output.
V2 VERIFIED identity means a bound reviewed caller record, never verified GT.
PROTOCOL_PENDING observations are never promoted to V2 VERIFIED association.
"""
from __future__ import annotations
from copy import deepcopy
import hashlib
import time

from harvest_ai.v2.active_vision import (ActiveVisionEpisode, Observation, EvidenceRef,
    IdentityEvidence, AssociationEvidence, parse_utc)
from .store import PairStore, encoded

REQUIRED_3D_INPUTS=('raw_depth','depth_units_and_invalid_mask','intrinsics_and_distortion',
    'rgb_depth_extrinsics_alignment','timestamp_sync','camera_stream_identity','frame_transforms',
    'hand_eye_calibration','thin_pedicel_depth_validity','uncertainty','multiview_consistency',
    'workspace_collision_reachability','tool_envelope','independent_execution_approval')


class ReplayClock:
    """Explicit simulation time only. Never used for live capture or human form timing."""
    def __init__(self):self.value=0.0
    def __call__(self):return self.value
    def advance(self,seconds=1):self.value+=seconds


def geometry_interface(depth_status='UNKNOWN'):
    return dict(schema='totet.v4.geometry_feasibility_request_v1',
        status='BLOCKED_DEPTH_INVALID' if depth_status=='INVALID' else 'BLOCKED_DATA_CALIBRATION_AND_GEOMETRY_SOLVER',
        reported_depth_status=depth_status,depth_independently_validated=False,required_inputs=list(REQUIRED_3D_INPUTS),
        proposed_pose=None,cut_feasibility='UNKNOWN',execution_authorized=False,READY_FOR_CUT=False)


def event_digest(event):
    """Hash the exact UTF-8 bytes the inherited exclusive-create writer commits."""
    return hashlib.sha256(encoded(event)).hexdigest()


class FruitFirstEpisode:
    def __init__(self,catalog,selected_fruit_entity_id,review_episode_id,*,reference_utc,clock=time.monotonic):
        from uuid import UUID
        UUID(review_episode_id)
        self.catalog=catalog; self.review_episode_id=review_episode_id
        self._validator=PairStore(catalog,catalog.root.parent/'v4-validation-read-only' if catalog.fixture else None)
        self._core=ActiveVisionEpisode(selected_fruit_entity_id,reference_utc=reference_utc,clock=clock,
            data_kind='SYNTHETIC_TEST' if catalog.fixture else 'OFFLINE_METADATA_REPLAY')
        self._history=[]; self._last_decision=None; self._seen_events=set(); self._seen_frames=set()

    @property
    def history(self):return tuple(deepcopy(self._history))
    @property
    def episode_id(self):return self._core.episode_id
    @property
    def selected_fruit_entity_id(self):return self._core.selected_fruit_entity_id

    def _output(self,decision,*,event=None,pair='UNKNOWN',reasons=(),depth_status='UNKNOWN'):
        if decision is self._last_decision:return deepcopy(self._history[-1])
        if decision.state in ('STOP','BLOCKED_DATA_OR_CALIBRATION'):pair='UNKNOWN'
        value=decision.payload(); value.update(schema='totet.v4.fruit_first_decision_v1',
            review_episode_id=self.review_episode_id,pair_status=pair,gt_status='UNVERIFIED',
            annotation_status='PROTOCOL_PENDING',PROTOCOL_PENDING=True,v4_reasons=list(reasons),
            geometry_interface=geometry_interface(depth_status),
            observation_event_id=event['event_id'] if event else None,
            observation_artifact_sha256=event_digest(event) if event else None,
            observation_binding=dict(frame_id=event['frame_id'],view_id=self.catalog.frames[event['frame_id']]['view_id'],
                source_sha256=event['source_sha256'],captured_utc=self.catalog.frames[event['frame_id']]['captured_utc'],
                fruit_id=event['fruit_id'],pedicel_id=event['pedicel_id'],catalog_sha256=event['catalog_sha256'],
                protocol_sha256=event['protocol_sha256']) if event else None,
            next_view_objective='REVIEW_SAVED_CONTEXT_ATTACHMENT_AND_NEIGHBOR_PEDICELS' if decision.state=='REQUEST_NEW_OBSERVATION' else None,
            view_proposal=dict(mode='SYMBOLIC_OFFLINE_ONLY',camera_pose=None,distance_m=None,motion_command=None),
            human_pair_is_not_verified_gt=True)
        self._history.append(deepcopy(value)); self._last_decision=decision; return value

    def begin(self):return self._output(self._core.begin())
    def poll(self):return self._output(self._core.poll())
    def request_observation(self):return self._output(self._core.request_observation())
    def capture_failed(self,request_id,reason):return self._output(self._core.capture_failed(request_id,reason))

    def observe(self,request_id,event,*,observation_count=None,depth_status='UNKNOWN',prior_aliases=()):
        self.catalog.assert_unchanged()
        reasons=[]; pair='UNKNOWN'
        try:
            self._validator.validate_event(event)
            if event['review_episode_id']!=self.review_episode_id:raise ValueError('Review episode binding mismatch')
        except (ValueError,TypeError,KeyError) as exc:
            return self._output(self._core.observe(request_id,None),reasons=('INVALID_REVIEW_RECORD: '+str(exc),))
        frame=self.catalog.frames[event['frame_id']]
        ref=EvidenceRef(event['event_id'],event_digest(event),self.episode_id,
            self.selected_fruit_entity_id,frame['frame_id'],frame['source']['sha256'])
        identity_ok=event['identity']=='SAME_TARGET'
        if self._seen_events and event['previous_event_id'] not in self._seen_events:
            identity_ok=False; reasons.append('CROSS_VIEW_IDENTITY_EVIDENCE_MISSING')
        if not self._seen_events and event['previous_event_id'] is not None:
            identity_ok=False; reasons.append('INITIAL_VIEW_LINEAGE_NOT_AVAILABLE')
        status='UNKNOWN'; part=event['pedicel']['part_type']
        if event['association'] in ('AMBIGUOUS','NEIGHBOR_PEDICEL') or 'Y_CROSSING' in event['difficulties']:
            status='AMBIGUOUS'; reasons.append('ASSOCIATION_AMBIGUOUS_OR_NEIGHBOR_ROUTE')
        elif part in ('peduncle','petiole'):
            status='AMBIGUOUS'; reasons.append('WUR_SUPPORT_STRUCTURE_IS_NOT_INDIVIDUAL_PEDICEL')
        elif event['association']=='OBSERVED_CONTINUOUS':
            if part=='individual_pedicel' and event['attachment']['status']=='VISIBLE':
                pair='HUMAN_OBSERVED_PROTOCOL_PENDING'; reasons.append('PROTOCOL_PENDING_NO_VERIFIED_ASSOCIATION')
            else:status='AMBIGUOUS'; reasons.append('INDIVIDUAL_PEDICEL_NOT_ESTABLISHED')
        else:reasons.append('ATTACHMENT_OR_INDIVIDUAL_PEDICEL_UNKNOWN')
        if event['review_status']=='NEEDS_RECHECK':
            pair='UNKNOWN'; reasons.append('HUMAN_RECHECK_REQUIRED')
            if status!='AMBIGUOUS':status='UNKNOWN'
        if event['ripeness']!='FULLY_RIPE_OBSERVED':
            pair='UNKNOWN'; reasons.append('MATURITY_RECHECK_REQUIRED')
            if event['ripeness']!='UNKNOWN':status='AMBIGUOUS'; reasons.append('MATURITY_OUTSIDE_RIPE_TARGET')
        if event['morphology']=='ROUND_OR_OTHER':
            status='AMBIGUOUS'; pair='UNKNOWN'; reasons.append('MORPHOLOGY_OUTSIDE_ELONGATED_TARGET')
        elif event['morphology']=='UNKNOWN':reasons.append('ELONGATED_DOMAIN_UNKNOWN')
        # NO conversion from a pending human pair into a V2 VERIFIED association.
        identity=IdentityEvidence('VERIFIED' if identity_ok else 'UNKNOWN','REVIEWED_IDENTITY',ref)
        association=AssociationEvidence(status,event['fruit_id'],event['pedicel_id'],part,None)
        observation=Observation(data_kind='SYNTHETIC_TEST' if self.catalog.fixture else 'OFFLINE_METADATA_REPLAY',
            episode_id=self.episode_id,fruit_id=None if event['identity']=='LOST' else event['fruit_id'],
            frame_id=frame['frame_id'],view_id=frame['view_id'],captured_utc=frame['captured_utc'],
            source_sha256=frame['source']['sha256'],identity=identity,association=association,
            camera_id='OFFLINE_CAMERA_UNKNOWN',stream_profile_id='OFFLINE_PROFILE_UNKNOWN',coordinate_frame='oriented_rgb',
            uses_3d=False,depth_status='UNKNOWN')
        decision=self._core.observe(request_id,observation,observation_count=observation_count)
        if decision.state!='STOP':
            self._seen_events.add(event['event_id']); self._seen_events.update(prior_aliases)
            self._seen_frames.add(frame['frame_id'])
        return self._output(decision,event=event,pair=pair,reasons=reasons,depth_status=depth_status)


def replay(store,review_episode_id):
    """Fresh replay from committed heads. No running episode survives a process restart."""
    all_events=store.events(); heads=store.history(all_events)[1]
    values=[e for e in heads if e['review_episode_id']==review_episode_id]
    if not values:raise ValueError('No committed observations for this review episode')
    frames=store.catalog.frames
    flags=dict(PROTOCOL_PENDING=True,execution_authorized=False,motion_command_issued=False,proposed_pose=None,READY_FOR_CUT=False)
    if any(frames[e['frame_id']]['captured_utc'] is None for e in values):
        return dict(schema='totet.v4.fruit_first_replay_v1',state='BLOCKED_DATA_OR_CALIBRATION',
            reasons=['CAPTURE_TIMESTAMP_UNKNOWN_NO_CLOCK_INVENTED'],episode_id=None,observations=[],**flags)
    values.sort(key=lambda e:parse_utc(frames[e['frame_id']]['captured_utc']))
    reference=frames[values[0]['frame_id']]['captured_utc']; clock=ReplayClock()
    run=FruitFirstEpisode(store.catalog,values[0]['fruit_id'],review_episode_id,reference_utc=reference,clock=clock)
    request=run.begin(); observations=[]
    for event in values:
        clock.value=(parse_utc(frames[event['frame_id']]['captured_utc'])-parse_utc(reference)).total_seconds()
        aliases=[e['event_id'] for e in all_events if store.key(e)==store.key(event)]
        request=run.observe(request['request_id'],event,prior_aliases=aliases); observations.append(request)
        if request['state']=='STOP':break
    return dict(schema='totet.v4.fruit_first_replay_v1',state=request['state'],reasons=request['reasons'],
        episode_id=run.episode_id,review_episode_id=review_episode_id,selected_fruit_entity_id=run.selected_fruit_entity_id,
        observations=observations,history=list(run.history),
        summary=dict(replayed_views=len(observations),human_pending_pairs=sum(e['pair_status']=='HUMAN_OBSERVED_PROTOCOL_PENDING' for e in observations),
            verified_gt_count=0,verified_association_count=0,real_camera_experiments=0),**flags)
