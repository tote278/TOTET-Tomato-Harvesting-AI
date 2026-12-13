"""V4 observation adapter reusing the unchanged append-only WUR transaction engine."""
from __future__ import annotations
from datetime import datetime, timezone
import os
from pathlib import Path
import tempfile

from harvest_ai.scripts.wur104_manual_store import ReviewStore, strict_json, encoded
from harvest_ai.v2.validator import canonical
from .catalog import ROOT, point, box
from .schema import validate_shape


class PairStore(ReviewStore):
    def __init__(self,catalog,root=None):
        self.catalog=catalog
        fixed=ROOT/'harvest_ai/reviews/v4_fruit_first_v1'/catalog.sha256
        self.root=Path(os.path.abspath(root or fixed))
        if self.root.resolve()!=self.root:raise ValueError('Redirected V4 review root')
        if catalog.fixture:
            if not self.root.is_relative_to(Path(tempfile.gettempdir()).resolve()):raise ValueError('Synthetic review store must stay temporary')
        elif self.root!=fixed:raise ValueError('Real observations use a separate fixed catalog-bound review root')
        if self.root==catalog.root or self.root.is_relative_to(catalog.root):raise ValueError('Reviews must stay separate from source catalog')
        self.directory=self.root/'events'; self._resolved_directory=self.directory
        self._guard_directory()

    def validate_event(self,event):
        # JSON roundtrip rejects NaN, Infinity and non-JSON types before schema/geometry.
        canonical(event); validate_shape(event)
        cat=self.catalog
        if event['catalog_sha256']!=cat.sha256 or event['protocol_sha256']!=cat.value['protocol_sha256']:raise ValueError('Catalog/protocol SHA binding mismatch')
        frame=cat.frames.get(event['frame_id'])
        if frame is None or event['source_sha256']!=frame['source']['sha256']:raise ValueError('Frame/source SHA binding mismatch')
        box(event['fruit_bbox'],frame)
        if event['fruit_bbox']==[0,0,frame['width'],frame['height']]:raise ValueError('Whole-frame ROI cannot identify one fruit in this MVP')
        if event['prediction_id'] is not None and not any(p['prediction_id']==event['prediction_id'] for p in frame['predictions']):raise ValueError('Prediction must bind the exact frame')
        attachment=event['attachment']; pedicel=event['pedicel']
        if attachment['status']=='VISIBLE':
            if attachment['xy'] is None:raise ValueError('Visible attachment requires observed point')
            point(attachment['xy'],frame)
        elif attachment['xy'] is not None:raise ValueError('Hidden attachment cannot have geometry')
        if pedicel['visibility'] in ('OCCLUDED','UNKNOWN') and pedicel['segments']:raise ValueError('Hidden pedicel cannot have geometry')
        if pedicel['visibility'] in ('VISIBLE','PARTIAL') and not pedicel['segments']:raise ValueError('Visible pedicel requires visible segments')
        for segment in pedicel['segments']:
            for xy in segment:point(xy,frame)
        if event['association']=='OBSERVED_CONTINUOUS' and (attachment['status']!='VISIBLE' or not pedicel['segments'] or event['pedicel_id'] is None):
            raise ValueError('Observed route requires attachment, pedicel ID and visible segments; not VERIFIED')
        if event['fruit_id']==event['pedicel_id']:raise ValueError('Fruit and individual pedicel need separate entity IDs')

    @staticmethod
    def key(event):return event['review_episode_id'],event['frame_id'],event['fruit_id']

    def history(self,events):
        ordered,heads=super().history(events); ids={e['event_id']:e for e in ordered}
        targets={}
        for event in ordered:
            episode=event['review_episode_id']; targets.setdefault(episode,event['fruit_id'])
            if targets[episode]!=event['fruit_id']:raise ValueError('Review episode target cannot change; start new episode')
            previous=event['previous_event_id']
            if previous is not None:
                parent=ids.get(previous)
                if parent is None or parent['review_episode_id']!=episode or parent['fruit_id']!=event['fruit_id'] or parent['frame_id']==event['frame_id']:
                    raise ValueError('Cross-view identity requires previous bound event from the same fruit/episode')
                # Explicit cycle detection also covers events imported in arbitrary order.
                trail={event['event_id']}; cursor=parent
                while cursor is not None:
                    if cursor['event_id'] in trail:raise ValueError('Cross-view identity cycle')
                    trail.add(cursor['event_id']); cursor=ids.get(cursor['previous_event_id'])
            if event['supersedes'] is not None:
                old=ids[event['supersedes']]
                if old['previous_event_id']!=previous:raise ValueError('Correction cannot rewrite identity lineage')
        # One selected fruit per episode; later same-target views need explicit identity lineage.
        by_episode={}
        for h in heads:by_episode.setdefault(h['review_episode_id'],[]).append(h)
        for values in by_episode.values():
            if sum(e['previous_event_id'] is None for e in values)!=1:raise ValueError('One initial view required; subsequent views need previous evidence')
        return ordered,heads

    def heads(self):return self.history(self.events())[1]
    def get(self,event_id):
        for event in self.events():
            if event['event_id']==event_id:return event
        raise ValueError('Unknown committed event ID')

    def export(self):
        return dict(schema='totet.v4.pair_observation_export_v1',catalog_sha256=self.catalog.sha256,
            synthetic_fixture=self.catalog.fixture,events=self.events(),PROTOCOL_PENDING=True,execution_authorized=False,READY_FOR_CUT=False)

    def import_events(self,value):
        expected={'schema','catalog_sha256','synthetic_fixture','events','PROTOCOL_PENDING','execution_authorized','READY_FOR_CUT'}
        if not isinstance(value,dict) or set(value)!=expected or value['schema']!='totet.v4.pair_observation_export_v1' or value['catalog_sha256']!=self.catalog.sha256 or value['synthetic_fixture'] is not self.catalog.fixture or value['PROTOCOL_PENDING'] is not True or value['execution_authorized'] is not False or value['READY_FOR_CUT'] is not False:
            raise ValueError('Export schema/catalog/environment binding mismatch')
        if value['events']==[]:self.events(); return dict(created=0,status='UNCHANGED_EMPTY_EXPORT')
        return self.commit(value['events'],allow_replay=True)

    def progress(self):
        heads=self.heads(); status={fid:'PENDING_REVIEW' for fid in self.catalog.frames}
        for e in heads:
            if e['review_status']=='NEEDS_RECHECK':status[e['frame_id']]='NEEDS_RECHECK'
            elif status[e['frame_id']]!='NEEDS_RECHECK':status[e['frame_id']]='SCOPED_OBSERVATION_RECORDED'
        return dict(event_count=len(self.events()),frame_status=status,scoped_target_count=len(heads),
            verified_gt_count=0,verified_associations=0,physical_identity_independently_verified=False,
            PROTOCOL_PENDING=True,execution_authorized=False,READY_FOR_CUT=False)
