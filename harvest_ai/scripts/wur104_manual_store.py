"""Versioned scoped visual observations, separate from immutable WUR104 evidence."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import threading
from collections import Counter, defaultdict, deque
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID, uuid4

ROOT = Path(__file__).resolve().parents[2]
BUNDLE = ROOT / 'harvest_ai/reports/WUR-HUMAN-104-20261101-105054/review'
DIRECTORY = ROOT / 'harvest_ai/reviews/wur104_manual_v1'
QUEUE_SHA = '78211f468d997018504075ce3288e0297b1cc231acce2b758732b77c377e5d5d'
HASH_MAP_SHA = 'c5d5228821327e64cbb97522b4b712baaa9bab5b73f0a7c21887ed1db7f404c2'
EVENT_SCHEMA = 'wur104_manual_observation_event_v1'
EXPORT_SCHEMA = 'wur104_manual_observation_export_v1'
SCOPES = ('BBOX', 'ANNOTATION', 'IMAGE', 'SCENE_MEMBERSHIP')
VISIBILITY = ('VISIBLE', 'NOT_VISIBLE', 'UNKNOWN', 'UNCLEAR')
BBOX_FIT = ('FITS_IMAGE', 'DOES_NOT_FIT_IMAGE', 'AMBIGUOUS', 'UNKNOWN', 'UNCLEAR')
SCENE = ('SAME_SCENE_SUSPECTED', 'DIFFERENT_SCENE_SUSPECTED', 'UNKNOWN', 'UNCLEAR')
EVENT_KEYS = {'schema', 'event_id', 'reviewer', 'reviewed_utc', 'case_id', 'case_sha256', 'image_id',
              'annotation_id', 'scope', 'target', 'binding', 'decision', 'review_status', 'notes', 'evidence',
              'manual_inspection', 'observed_points', 'supersedes', 'annotation_correctness',
              'anatomical_correctness', 'scene_independence', 'coverage_approval', 'READY_FOR_CUT'}
_LOCKS = defaultdict(threading.RLock)


def strict_json(text):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result: raise ValueError(f'Duplicate JSON key: {key}')
            result[key] = value
        return result
    def invalid(value): raise ValueError(f'Nonfinite JSON number: {value}')
    return json.loads(text, object_pairs_hook=pairs, parse_constant=invalid)


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode('utf-8')


def fingerprint(value):
    return hashlib.sha256(encoded(value).rstrip(b'\n')).hexdigest()


def sha(path):
    with Path(path).open('rb') as stream: return hashlib.file_digest(stream, 'sha256').hexdigest()


def uuid(value):
    if not isinstance(value, str) or str(UUID(value)) != value: raise ValueError('Canonical UUID required')
    return value


def utc(value):
    if not isinstance(value, str) or not re.fullmatch(r'\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?Z', value):
        raise ValueError('UTC timestamp YYYY-MM-DDTHH:MM:SS[.ffffff]Z required')
    parsed = datetime.fromisoformat(value[:-1] + '+00:00')
    if parsed.utcoffset().total_seconds() != 0: raise ValueError('UTC timestamp required')


def same(a, b):
    """Exact JSON identity, permitting JSON numeric representation, never bool-as-ID."""
    if isinstance(a, bool) or isinstance(b, bool): return type(a) is type(b) and a == b
    if isinstance(a, (float, int)) and isinstance(b, (float, int)):
        return math.isfinite(a) and math.isfinite(b) and a == b
    if type(a) is not type(b): return False
    if isinstance(a, dict): return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list): return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


class Catalog:
    def __init__(self, queue_path=BUNDLE / 'review_queue.json', *, fixture=False):
        self.path = Path(queue_path).resolve(); self.fixture = fixture
        self.queue_sha = sha(self.path)
        if not fixture and (self.path != (BUNDLE / 'review_queue.json').resolve() or self.queue_sha != QUEUE_SHA):
            raise ValueError('Real reviewer must bind to original immutable queue SHA')
        self.queue = strict_json(self.path.read_text(encoding='utf-8'))
        if self.queue.get('synthetic_fixture', False) is not fixture:
            raise ValueError('Synthetic fixture environment mismatch')
        if self.queue.get('schema') != 'wur104_human_review_queue_v1': raise ValueError('Queue schema mismatch')
        self.cases = {}
        for case in self.queue['cases']:
            value = dict(case); expected = value.pop('case_sha256')
            if fingerprint(value) != expected or case['case_id'] in self.cases: raise ValueError('Case SHA or duplicate case ID mismatch')
            self.cases[case['case_id']] = case
        if not fixture:
            if len(self.cases) != 491: raise ValueError('Expected original491 cases')
            if fingerprint(self.queue['provenance']) != self.queue['provenance_sha256']: raise ValueError('Provenance SHA mismatch')
            if sha(BUNDLE / 'bundle_hashes.json') != HASH_MAP_SHA: raise ValueError('Bundle hash map SHA mismatch')
            self.asset_hashes = strict_json((BUNDLE / 'bundle_hashes.json').read_text())['files']
            for relative, expected in self.asset_hashes.items():
                path = (BUNDLE / relative).resolve()
                if not path.is_relative_to(BUNDLE.resolve()) or sha(path) != expected: raise ValueError('Bundle asset SHA mismatch')
        else:
            self.asset_hashes = {}

    def assert_unchanged(self):
        if sha(self.path) != self.queue_sha: raise ValueError('Queue SHA changed since server startup')
        if not self.fixture and sha(BUNDLE / 'bundle_hashes.json') != HASH_MAP_SHA: raise ValueError('Bundle hash map changed')

    def binding(self, case_id):
        case = self.cases[case_id]; p = self.queue['provenance']
        return dict(queue_sha256=self.queue_sha, provenance_sha256=self.queue['provenance_sha256'],
                    source_coco_sha256=p['source_coco_sha256'], original_protocol_sha256=p['original_protocol_sha256'],
                    paired_protocol_sha256=p['source_artifacts']['protocol.json'], case_provenance=case['provenance'],
                    synthetic_fixture=self.fixture)

    def targets(self, case_id, scope):
        case = self.cases[case_id]; image = self.queue['images'][str(case['image_id'])]; targets = []
        if scope in ('ANNOTATION', 'BBOX') and case['case_type'] == 'PUBLISHED_STRUCTURAL_GT':
            x, y, w, h = case['GT_bbox_xywh']
            targets.append(dict(kind='PUBLISHED_GT', image_id=case['image_id'], annotation_id=case['annotation_id'],
                                bbox_xyxy_source_px=[x, y, x+w, y+h], label=f'GT ann{case["annotation_id"]} · visual observation only'))
        if scope == 'BBOX':
            for system, predictions in image['predictions'].items():
                for pred in predictions:
                    targets.append(dict(kind='PREDICTION', image_id=case['image_id'], system=system,
                                        prediction_index=pred['prediction_index'], class_id=pred['class_id'],
                                        bbox_xyxy_source_px=pred['bbox_xyxy_source_px'],
                                        label=f'{system} P{pred["prediction_index"]} {pred["class_name"]}'))
        elif scope == 'IMAGE': targets.append(dict(kind='IMAGE', image_id=case['image_id'], label='Whole image · visual observation only'))
        elif scope == 'SCENE_MEMBERSHIP': targets.append(dict(kind='SCENE_MEMBERSHIP', image_id=case['image_id'],
            group_proxy=image['group_proxy'], label='Scene membership observation · no independence approval'))
        elif scope != 'ANNOTATION': raise ValueError('Unsupported review scope')
        return [dict(t, target_id=fingerprint(t)) for t in targets]

    def context(self, case_id):
        if case_id not in self.cases: raise ValueError('Unknown case ID')
        case = self.cases[case_id]
        return dict(case_id=case_id, case_sha256=case['case_sha256'], image_id=case['image_id'],
                    annotation_id=case['annotation_id'], binding=self.binding(case_id),
                    targets={scope:self.targets(case_id, scope) for scope in SCOPES})


class ReviewStore:
    def __init__(self, catalog, directory=DIRECTORY):
        self.catalog = catalog; self.directory = Path(os.path.abspath(directory))
        if self.directory.resolve() != self.directory: raise ValueError('Review directory or ancestor redirected by junction/symbolic link')
        if not catalog.fixture and self.directory != Path(os.path.abspath(DIRECTORY)): raise ValueError('Real review store path is fixed')
        if catalog.fixture and (self.directory == DIRECTORY.resolve() or self.directory.is_relative_to((ROOT/'harvest_ai/reviews').resolve())):
            raise ValueError('Synthetic fixtures cannot enter real reviewer directories')
        self._resolved_directory = self.directory

    def _guard_directory(self):
        if self.directory.resolve() != self._resolved_directory or self.directory.is_symlink():
            raise ValueError('Review directory redirected')

    def validate_event(self, event):
        if not isinstance(event, dict) or event.keys() != EVENT_KEYS: raise ValueError('Strict versioned event fields required')
        if event['schema'] != EVENT_SCHEMA: raise ValueError('Event schema mismatch')
        uuid(event['event_id']); utc(event['reviewed_utc'])
        if event['supersedes'] is not None: uuid(event['supersedes'])
        case = self.catalog.cases.get(event['case_id'])
        if case is None or event['case_sha256'] != case['case_sha256']: raise ValueError('Case SHA mismatch')
        if type(event['image_id']) is not int or event['image_id'] != case['image_id'] or not same(event['annotation_id'], case['annotation_id']):
            raise ValueError('Image/annotation binding mismatch')
        if not same(event['binding'], self.catalog.binding(event['case_id'])): raise ValueError('Source/model/protocol binding mismatch')
        scope = event['scope']
        if scope not in SCOPES or not any(same(event['target'], t) for t in self.catalog.targets(event['case_id'], scope)):
            raise ValueError('Scope or exact bbox/annotation/image/scene target mismatch')
        for key, maximum in [('reviewer', 160), ('notes', 12000), ('evidence', 12000)]:
            if not isinstance(event[key], str) or not event[key].strip() or len(event[key]) > maximum:
                raise ValueError(f'Explicit {key} required (max{maximum})')
        if event['manual_inspection'] is not True: raise ValueError('Explicit manual inspection required')
        if event['review_status'] not in ('REVIEWED', 'NEEDS_RECHECK'): raise ValueError('Review progress cannot be APPROVED')
        points = event['observed_points']
        if not isinstance(points, list) or not points or len(set(points)) != len(points) or any(p not in ('A', 'B') for p in points):
            raise ValueError('Explicit observed A/B points required')
        if event['target']['kind'] == 'PREDICTION' and event['target']['system'][-1] not in points:
            raise ValueError('Target prediction point must be explicitly inspected')
        decision = event['decision']
        if not isinstance(decision, dict) or decision.keys() != {'visibility','bbox_fit','scene_membership'}:
            raise ValueError('Strict visual observation decision required')
        if scope == 'SCENE_MEMBERSHIP':
            if decision['visibility'] is not None or decision['bbox_fit'] is not None or decision['scene_membership'] not in SCENE:
                raise ValueError('Scene observation is a separate scope')
        elif decision['visibility'] not in VISIBILITY or decision['scene_membership'] is not None:
            raise ValueError('Explicit visual visibility required')
        if scope in ('BBOX', 'ANNOTATION'):
            if decision['bbox_fit'] not in BBOX_FIT: raise ValueError('Explicit visual bbox fit required')
        elif decision['bbox_fit'] is not None: raise ValueError('Whole image/scene cannot claim specific bbox verdict')
        for field in ('annotation_correctness','anatomical_correctness','scene_independence'):
            if event[field] != 'UNKNOWN': raise ValueError('Visual observations cannot certify anatomy/GT/scene correctness')
        if event['coverage_approval'] is not False or event['READY_FOR_CUT'] is not False: raise ValueError('No implicit coverage/cutting approval')
        encoded(event)  # reject nonfinite and unsupported JSON before any write

    @staticmethod
    def key(event): return event['case_id'], event['scope'], event['target']['target_id']

    def history(self, events):
        by_id = {}; roots = {}; children = {}; indegree = {}
        for event in events:
            self.validate_event(event); ident = event['event_id']
            if ident in by_id: raise ValueError('Duplicate stored event ID')
            by_id[ident] = event
        for ident, event in by_id.items():
            parent = event['supersedes']; indegree[ident] = int(parent is not None)
            if parent is None:
                key = self.key(event)
                if key in roots: raise ValueError('Existing target head requires explicit supersedes revision')
                roots[key] = ident
            else:
                if parent not in by_id or self.key(by_id[parent]) != self.key(event): raise ValueError('Invalid supersedes target or missing parent')
                if parent in children: raise ValueError('Revision fork: supersedes must reference current head')
                children[parent] = ident
        pending = deque(sorted(i for i, n in indegree.items() if not n)); ordered = []
        while pending:
            ident = pending.popleft(); ordered.append(by_id[ident])
            if ident in children: pending.append(children[ident])
        if len(ordered) != len(events): raise ValueError('Supersession cycle')
        return ordered, [e for e in ordered if e['event_id'] not in children]

    def events(self):
        self.catalog.assert_unchanged(); self._guard_directory()
        if not self.directory.exists(): return []
        events = []
        for batch in self.directory.iterdir():
            if batch.name == '.write.lock':
                if batch.is_symlink(): raise ValueError('Redirected lock path')
                continue
            if batch.is_symlink() or batch.resolve().parent != self.directory: raise ValueError('Redirected batch path')
            if re.fullmatch(r'\.pending-[0-9a-f-]{36}', batch.name): continue
            if not re.fullmatch(r'batch-[0-9a-f-]{36}', batch.name) or not batch.is_dir(): raise ValueError('Unexpected review store entry')
            try:
                manifest_path = batch / 'commit.json'
                if manifest_path.is_symlink(): raise ValueError('Redirected commit')
                manifest = strict_json(manifest_path.read_text(encoding='utf-8'))
                if not isinstance(manifest, dict) or manifest.keys() != {'schema','batch_id','events'} or manifest['schema'] != 'wur104_manual_commit_v1' or batch.name != 'batch-'+uuid(manifest['batch_id']):
                    raise ValueError('Commit manifest mismatch')
                if not isinstance(manifest['events'], list) or not 1 <= len(manifest['events']) <= 2000:
                    raise ValueError('Commit event list mismatch')
                names = {'commit.json'}
                for item in manifest['events']:
                    if not isinstance(item, dict) or item.keys() != {'event_id','sha256'}: raise ValueError('Commit event fields mismatch')
                    name = 'event-'+uuid(item['event_id'])+'.json'; path = batch/name
                    if name in names or path.is_symlink() or sha(path) != item['sha256']: raise ValueError('Event file SHA/duplicate mismatch')
                    names.add(name); event = strict_json(path.read_text(encoding='utf-8'))
                    if event['event_id'] != item['event_id']: raise ValueError('Event filename ID mismatch')
                    events.append(event)
                if not manifest['events'] or {p.name for p in batch.iterdir()} != names: raise ValueError('Incomplete or unexpected committed files')
            except (OSError, KeyError, TypeError) as exc: raise ValueError(f'Corrupt committed batch: {batch.name}') from exc
        return self.history(events)[0]

    @contextmanager
    def lock(self):
        with _LOCKS[str(self.directory)]:
            self._guard_directory(); self.directory.mkdir(parents=True, exist_ok=True)
            lock_path = self.directory/'.write.lock'
            if lock_path.is_symlink(): raise ValueError('Redirected lock path')
            with lock_path.open('a+b') as stream:
                # Windows permits locking beyond EOF. Never read/write another
                # process's protected byte before acquiring its byte-range lock.
                stream.seek(0)
                if os.name == 'nt':
                    import msvcrt
                    msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
                else:
                    import fcntl
                    fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
                try: yield
                finally:
                    stream.seek(0)
                    if os.name == 'nt': msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
                    else: fcntl.flock(stream.fileno(), fcntl.LOCK_UN)

    def commit(self, incoming, *, allow_replay=False):
        if not isinstance(incoming, list) or not 1 <= len(incoming) <= 2000: raise ValueError('Expected1..2000 events per commit')
        for event in incoming: self.validate_event(event)
        with self.lock():
            old = self.events(); by_id = {e['event_id']:e for e in old}; new = []; seen = set()
            for event in incoming:
                ident = event['event_id']
                if ident in seen: raise ValueError('Duplicate event ID in batch')
                seen.add(ident)
                if ident in by_id:
                    if not allow_replay or not same(event, by_id[ident]): raise ValueError('Duplicate event ID or conflicting content')
                else: new.append(event)
            self.history(old + new)  # validate entire graph before writing any event
            if not new: return dict(status='UNCHANGED_EXACT_REPLAY', created=0)
            ident = str(uuid4()); pending = self.directory/('.pending-'+ident); pending.mkdir(exist_ok=False)
            manifest = dict(schema='wur104_manual_commit_v1', batch_id=ident, events=[])
            for event in new:
                path = pending/('event-'+event['event_id']+'.json')
                with path.open('xb') as stream:
                    stream.write(encoded(event)); stream.flush(); os.fsync(stream.fileno())
                manifest['events'].append(dict(event_id=event['event_id'], sha256=sha(path)))
            with (pending/'commit.json').open('xb') as stream:
                stream.write(encoded(manifest)); stream.flush(); os.fsync(stream.fileno())
            # Same-volume rename publishes all events together. Failed staging is retained,
            # never counted as a decision; existing committed events are never touched.
            os.rename(pending, self.directory/('batch-'+ident))
            return dict(status='SAVED', created=len(new), batch_id=ident, event_ids=[e['event_id'] for e in new])

    def save(self, event): return self.commit([event])

    def export(self):
        return dict(schema=EXPORT_SCHEMA, queue_sha256=self.catalog.queue_sha,
                    synthetic_fixture=self.catalog.fixture, exported_utc=datetime.now(timezone.utc).isoformat().replace('+00:00','Z'),
                    events=self.events(), READY_FOR_CUT=False)

    def import_events(self, value):
        if not isinstance(value, dict) or value.keys() != {'schema','queue_sha256','synthetic_fixture','exported_utc','events','READY_FOR_CUT'}:
            raise ValueError('Strict export envelope required')
        if value['schema'] != EXPORT_SCHEMA or value['queue_sha256'] != self.catalog.queue_sha or value['synthetic_fixture'] is not self.catalog.fixture or value['READY_FOR_CUT'] is not False:
            raise ValueError('Export binding or synthetic fixture environment mismatch')
        utc(value['exported_utc'])
        if value['events'] == []:
            self.events()  # no-op imports must still fail closed on corrupt history
            return dict(status='UNCHANGED_EMPTY_EXPORT', created=0)
        return self.commit(value['events'], allow_replay=True)

    def progress(self, events=None):
        events = self.events() if events is None else events
        _, heads = self.history(events); statuses = {}; summaries = {}
        for scope in SCOPES:
            states = {}
            for case_id in self.catalog.cases:
                relevant = [e for e in heads if e['case_id'] == case_id and e['scope'] == scope]
                states[case_id] = ('NOT_APPLICABLE' if not self.catalog.targets(case_id, scope) else
                    'NEEDS_RECHECK' if any(e['review_status'] == 'NEEDS_RECHECK' for e in relevant) else
                    'REVIEWED' if relevant else 'PENDING_REVIEW')
            statuses[scope] = states; summaries[scope] = dict(Counter(states.values()))
            summaries[scope]['distinct_target_heads'] = sum(e['scope'] == scope for e in heads)
        return dict(event_count=len(events), synthetic_fixture=self.catalog.fixture, case_status=statuses, by_scope=summaries,
                    unique_images_with_IMAGE_observation=len({e['image_id'] for e in heads if e['scope']=='IMAGE'}),
                    progress_meaning='A scoped observation exists; not all boxes reviewed or coverage/anatomy/scene approval',
                    READY_FOR_CUT=False, ANNOTATION_CORRECTNESS='UNKNOWN', SCENE_INDEPENDENCE='UNKNOWN', INT8_ACCURACY_ACCEPTANCE='UNKNOWN')
