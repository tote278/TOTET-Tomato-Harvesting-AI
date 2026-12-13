"""SYNTHETIC contract tests only: no image/model/controller/camera experiments."""
import hashlib
import importlib
import unittest
from dataclasses import FrozenInstanceError, replace
from datetime import datetime,timedelta,timezone

REFERENCE='2026-11-02T00:00:00Z'
def stamp(seconds):return (datetime(2026,11,2,tzinfo=timezone.utc)+timedelta(seconds=seconds)).isoformat().replace('+00:00','Z')

class Clock:
    def __init__(self):self.value=0.
    def __call__(self):return self.value
    def advance(self,seconds=1):self.value+=seconds


class ActiveVisionTests(unittest.TestCase):
    def api(self):return importlib.import_module('harvest_ai.v2.active_vision')

    def episode(self,*,calibration=True,envelope=True,calibration_until=3600):
        a=self.api();clock=Clock()
        bindings=(a.CalibrationBinding('CAL-SYNTHETIC','a'*64,'CAM-SYNTHETIC','PROFILE-SYNTHETIC','camera_optical',REFERENCE,stamp(calibration_until)),) if calibration else ()
        bound=a.ObservationEnvelope('ENV-SYNTHETIC','b'*64,'CAM-SYNTHETIC','CAL-SYNTHETIC',.2,1.0) if envelope else None
        return a.ActiveVisionEpisode('FRUIT-A',clock=clock,reference_utc=REFERENCE,
            calibration_bindings=bindings,envelope=bound,data_kind='SYNTHETIC_TEST'),clock

    def observation(self,episode,index=1,**updates):
        a=self.api();frame=updates.pop('frame_id',f'FRAME-SYNTHETIC-{index}');source=updates.pop('source_sha256',hashlib.sha256(f'SYNTHETIC-source-{index}'.encode()).hexdigest())
        fruit=updates.pop('fruit_id',episode.selected_fruit_entity_id)
        def ref(kind):return a.EvidenceRef(kind+'-'+frame,'c'*64,episode.episode_id,fruit,frame,source)
        values=dict(data_kind='SYNTHETIC_TEST',episode_id=episode.episode_id,fruit_id=fruit,frame_id=frame,
            view_id=f'VIEW-SYNTHETIC-{index}',captured_utc=stamp(index),source_sha256=source,
            identity=a.IdentityEvidence('VERIFIED','REVIEWED_IDENTITY',ref('identity')),
            association=a.AssociationEvidence('VERIFIED',fruit,'PEDICEL-SYNTHETIC','individual_pedicel',ref('association')),
            camera_id='CAM-SYNTHETIC',stream_profile_id='PROFILE-SYNTHETIC',coordinate_frame='camera_optical',
            uses_3d=True,depth_status='VALID',calibration_id='CAL-SYNTHETIC',calibration_sha256='a'*64,
            geometry_ref=ref('geometry'),scene_motion='RESOLVED',scene_motion_ref=ref('scene'),
            workspace_status='VERIFIED',workspace_ref=ref('workspace'),collision_status='VERIFIED',collision_ref=ref('collision'),
            reachability_status='VERIFIED',reachability_ref=ref('reach'),measured_distance_m=.5)
        values.update(updates);return a.Observation(**values)

    def test_fruit_A_to_B_after_initial_view_stops_and_cannot_succeed(self):
        e,c=self.episode();r=e.begin();c.advance()
        unknown=self.api().AssociationEvidence('UNKNOWN','FRUIT-A',None,'individual_pedicel',None)
        r=e.observe(r.request_id,self.observation(e,association=unknown));self.assertEqual(r.state,'REQUEST_NEW_OBSERVATION')
        c.advance();stopped=e.observe(r.request_id,self.observation(e,2,fruit_id='FRUIT-B'))
        self.assertEqual(stopped.state,'STOP');self.assertIn('TARGET_CHANGED',stopped.reasons)
        before=e.history;c.advance();self.assertEqual(e.observe('ignored',self.observation(e,3)),stopped);self.assertEqual(e.history,before)

    def test_caller_counter_always_zero_cannot_bypass_four_attempts(self):
        e,c=self.episode();r=e.begin()
        unknown=self.api().AssociationEvidence('UNKNOWN','FRUIT-A',None,'individual_pedicel',None)
        for n in range(1,5):
            c.advance();r=e.observe(r.request_id,self.observation(e,n,association=unknown),observation_count=0)
        self.assertEqual(r.state,'STOP');self.assertEqual(r.observation_attempts,4)
        self.assertIn('OBSERVATION_BUDGET_EXHAUSTED',r.reasons)

    def test_capture_failures_count_and_do_not_reset_budget(self):
        e,c=self.episode();r=e.begin()
        for _ in range(4):c.advance();r=e.capture_failed(r.request_id,'SYNTHETIC missing capture')
        self.assertEqual((r.state,r.observation_attempts),('STOP',4))

    def test_duplicate_frame_view_or_source_are_not_new_evidence(self):
        for field,value in [('frame_id','FRAME-SYNTHETIC-1'),('view_id','VIEW-SYNTHETIC-1'),
                            ('source_sha256',hashlib.sha256(b'SYNTHETIC-source-1').hexdigest())]:
            with self.subTest(field=field):
                e,c=self.episode();r=e.begin();c.advance()
                unknown=self.api().AssociationEvidence('UNKNOWN','FRUIT-A',None,'individual_pedicel',None)
                r=e.observe(r.request_id,self.observation(e,association=unknown));c.advance()
                r=e.observe(r.request_id,self.observation(e,2,**{field:value}))
                self.assertEqual(r.state,'BLOCKED_DATA_OR_CALIBRATION');self.assertIn('DUPLICATE_OBSERVATION',r.reasons)
                self.assertEqual(r.observation_attempts,2)

    def test_old_or_future_timestamp_is_rejected(self):
        for timestamp in [stamp(-1),stamp(20)]:
            e,c=self.episode();r=e.begin();c.advance();r=e.observe(r.request_id,self.observation(e,captured_utc=timestamp))
            self.assertEqual(r.state,'BLOCKED_DATA_OR_CALIBRATION');self.assertIn('STALE_OR_FUTURE_TIMESTAMP',r.reasons)

    def test_timestamp_before_current_capture_request_is_stale(self):
        e,c=self.episode(calibration=False);r=e.begin();c.advance()
        e.observe(r.request_id,self.observation(e))
        c.advance(4);r=e.request_observation();c.advance()
        r=e.observe(r.request_id,self.observation(e,2,captured_utc=stamp(2)))
        self.assertEqual(r.state,'BLOCKED_DATA_OR_CALIBRATION')
        self.assertIn('STALE_OR_FUTURE_TIMESTAMP',r.reasons)

    def test_timestamp_must_increase_across_views(self):
        e,c=self.episode();r=e.begin();c.advance()
        unknown=self.api().AssociationEvidence('UNKNOWN','FRUIT-A',None,'individual_pedicel',None)
        r=e.observe(r.request_id,self.observation(e,association=unknown));c.advance()
        r=e.observe(r.request_id,self.observation(e,2,captured_utc=stamp(1)))
        self.assertIn('STALE_OR_FUTURE_TIMESTAMP',r.reasons)

    def test_capture_timeout_is_ten_seconds_and_absorbing(self):
        e,c=self.episode();r=e.begin();c.advance(10);stopped=e.poll()
        self.assertEqual(stopped.state,'STOP');self.assertIn('CAPTURE_TIMEOUT',stopped.reasons)
        self.assertEqual(stopped.observation_attempts,1);before=e.history
        self.assertEqual(e.capture_failed(r.request_id,'late'),stopped);self.assertEqual(e.history,before)

    def test_request_poll_does_not_renew_capture_timeout(self):
        e,c=self.episode();first=e.begin();c.advance(9);again=e.request_observation()
        self.assertEqual(first.request_id,again.request_id);self.assertEqual(again.observation_attempts,1)
        c.advance(1);self.assertIn('CAPTURE_TIMEOUT',e.poll().reasons)

    def test_sixty_second_episode_deadline_and_thirtytwo_evaluations(self):
        e,c=self.episode(calibration=False);r=e.begin();c.advance();r=e.observe(r.request_id,self.observation(e))
        c.value=60;self.assertIn('EPISODE_DEADLINE',e.request_observation().reasons)
        e,c=self.episode();e.begin()
        for _ in range(40):last=e.poll()
        self.assertEqual((last.state,last.transitions),('STOP',32));self.assertEqual(len(e.history),32)

    def test_missing_or_mismatched_calibration_blocks_3D_candidate(self):
        for mode in ('missing','sha','profile','expired'):
            e,c=self.episode(calibration=mode!='missing',calibration_until=0 if mode=='expired' else 3600);r=e.begin();c.advance()
            updates={'calibration_sha256':'d'*64} if mode=='sha' else {'stream_profile_id':'wrong'} if mode=='profile' else {}
            r=e.observe(r.request_id,self.observation(e,**updates))
            self.assertEqual(r.state,'BLOCKED_DATA_OR_CALIBRATION')

    def test_association_ambiguous_or_wrong_part_stops(self):
        for status,part in [('AMBIGUOUS','individual_pedicel'),('VERIFIED','peduncle'),('VERIFIED','petiole')]:
            e,c=self.episode();r=e.begin();c.advance();o=self.observation(e)
            association=replace(o.association,status=status,part_type=part)
            self.assertEqual(e.observe(r.request_id,replace(o,association=association)).state,'STOP')

    def test_unknown_target_or_IoU_only_identity_stops(self):
        for status,method in [('UNKNOWN','REVIEWED_IDENTITY'),('VERIFIED','IOU_ONLY')]:
            e,c=self.episode();r=e.begin();c.advance();o=self.observation(e)
            identity=replace(o.identity,status=status,method=method)
            self.assertEqual(e.observe(r.request_id,replace(o,identity=identity)).state,'STOP')

    def test_depth_motion_workspace_collision_reach_unknown_block(self):
        for fields in [dict(depth_status='INVALID'),dict(scene_motion='UNRESOLVED'),dict(workspace_status='UNKNOWN'),
                       dict(collision_status='UNKNOWN'),dict(reachability_status='UNKNOWN'),dict(geometry_ref=None),dict(uses_3d=False)]:
            e,c=self.episode();r=e.begin();c.advance();r=e.observe(r.request_id,self.observation(e,**fields))
            self.assertEqual(r.state,'BLOCKED_DATA_OR_CALIBRATION',fields)

    def test_no_envelope_or_out_of_range_blocks(self):
        for has_envelope,distance in [(False,.5),(True,.1),(True,2.),(True,float('nan'))]:
            e,c=self.episode(envelope=has_envelope);r=e.begin();c.advance()
            self.assertEqual(e.observe(r.request_id,self.observation(e,measured_distance_m=distance)).state,'BLOCKED_DATA_OR_CALIBRATION')

    def test_evidence_fingerprint_or_episode_mismatch_cannot_pass(self):
        for field in ['identity','association','geometry_ref']:
            e,c=self.episode();r=e.begin();c.advance();o=self.observation(e)
            old=getattr(o,field)
            wrong=replace(old,source_sha256='0'*64) if field=='geometry_ref' else replace(old,reference=replace(old.reference,source_sha256='0'*64))
            r=e.observe(r.request_id,replace(o,**{field:wrong}));self.assertNotEqual(r.state,'OFFLINE_CANDIDATE_FOR_REVIEW')

    def test_only_offline_candidate_and_all_output_flags_are_false(self):
        e,c=self.episode();r=e.begin();c.advance();r=e.observe(r.request_id,self.observation(e))
        self.assertEqual(r.state,'OFFLINE_CANDIDATE_FOR_REVIEW')
        for decision in e.history:
            self.assertFalse(decision.motion_command_issued);self.assertFalse(decision.execution_authorized)
            self.assertFalse(decision.READY_FOR_CUT);self.assertIsNone(decision.proposed_pose)
            self.assertNotEqual(decision.state,'READY_FOR_CUT')
        with self.assertRaises((FrozenInstanceError,AttributeError)):r.execution_authorized=True

    def test_new_episode_cannot_modify_old_history_or_reselect_old_target(self):
        e,c=self.episode();r=e.begin();c.advance();e.observe(r.request_id,self.observation(e,fruit_id='FRUIT-B'))
        old=e.history;another,_=self.episode();another.begin()
        self.assertNotEqual(another.episode_id,e.episode_id);self.assertEqual(e.history,old)
        with self.assertRaises(AttributeError):e.selected_fruit_entity_id='FRUIT-B'
        self.assertEqual(e.begin().state,'STOP');self.assertEqual(e.history,old)

    def test_wrong_capture_token_and_clock_rollback_stop(self):
        e,c=self.episode();e.begin();c.advance();self.assertEqual(e.observe('wrong',self.observation(e)).state,'STOP')
        e,c=self.episode();e.begin();c.value=-1;self.assertIn('CLOCK_INVALID',e.poll().reasons)

    def test_oversized_numbers_produce_bounded_decisions(self):
        e,c=self.episode();r=e.begin();c.advance()
        r=e.observe(r.request_id,self.observation(e,measured_distance_m=10**400))
        self.assertEqual(r.state,'BLOCKED_DATA_OR_CALIBRATION')
        self.assertIn('DISTANCE_OUTSIDE_BOUND_ENVELOPE',r.reasons)
        e,c=self.episode();e.begin();c.value=10**400
        self.assertEqual(e.poll().state,'STOP')
        self.assertIn('CLOCK_INVALID',e.history[-1].reasons)

    def test_lost_fruit_wrong_episode_or_data_kind_stops(self):
        for update in (dict(fruit_id=None),dict(episode_id='OTHER-EPISODE'),dict(data_kind='LIVE')):
            e,c=self.episode();r=e.begin();c.advance()
            self.assertEqual(e.observe(r.request_id,self.observation(e,**update)).state,'STOP')

    def test_fourth_reserved_attempt_can_only_finish_with_valid_evidence(self):
        e,c=self.episode();r=e.begin()
        unknown=self.api().AssociationEvidence('UNKNOWN','FRUIT-A',None,'individual_pedicel',None)
        for index in range(1,4):
            c.advance();r=e.observe(r.request_id,self.observation(e,index,association=unknown))
        c.advance();r=e.observe(r.request_id,self.observation(e,4))
        self.assertEqual((r.state,r.observation_attempts),('OFFLINE_CANDIDATE_FOR_REVIEW',4))

    def test_every_terminal_API_call_preserves_same_result_and_history(self):
        for fruit in ('FRUIT-A','FRUIT-B'):
            e,c=self.episode();r=e.begin();c.advance()
            terminal=e.observe(r.request_id,self.observation(e,fruit_id=fruit));history=e.history
            c.advance(100)
            for action in (e.begin,e.request_observation,e.poll,
                           lambda:e.capture_failed('old','SYNTHETIC'),
                           lambda:e.observe('old',self.observation(e,2))):
                self.assertIs(action(),terminal)
                self.assertEqual(e.history,history)


if __name__=='__main__':unittest.main()
