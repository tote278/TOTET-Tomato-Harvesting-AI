"""Focused reviewer persistence/navigation tests: synthetic decisions only in TemporaryDirectory."""
import sys,json,unittest,threading
from copy import deepcopy
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import Request,urlopen
from urllib.error import HTTPError
from http.server import ThreadingHTTPServer
from uuid import uuid4
from html.parser import HTMLParser
from urllib.parse import urlparse,parse_qs
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from wur_geometry_review_store import GeometryReviewStore,validate_envelope,evidence_identity_warnings,leading_identity,SCHEMA
from serve_wur_review import ReviewHandler
from prepare_wur_geometry_focus import DEFAULT_FOCUS,AUDIT
from wur_dataset import load_json,HARVEST,WurError


def fixture():
    manifest=load_json(DEFAULT_FOCUS/'manifest.json');case=next(c for c in manifest['cases'] if c['case_id']==manifest['priority_case_ids'][0])
    i=case['keypoint_names'].index('Pd_end');v=case['gt_annotation']['keypoints'];p=case['oracle_region']['candidates'][case['oracle_region']['selected_index']]['keypoints'][i]
    import math
    gt=v[i*3:i*3+2];xy=p['xy_source_px']
    record={'review_id':str(uuid4()),'case_id':case['case_id'],'case_sha256':case['case_sha256'],
        'target':{'dataset_manifest_sha256':manifest['dataset_manifest_sha256'],'task':case['task'],
            'source_image_id':457,'source_annotation_id':21651,'scope':'keypoint','keypoint_index':i,'keypoint_name':'Pd_end'},
        'verdict':'UNCLEAR','reviewer':'SYNTHETIC UNIT FIXTURE ONLY','reviewed_utc':'2026-10-31T12:00:00Z',
        'notes':'Not a real review','evidence':'Temporary fixture only','manual_inspection':True,
        'observed_views':['source','gt_roi'],'viewports':{},'prediction_kind':'oracle',
        'coordinate_snapshot':{'index':i,'name':'Pd_end','gt':gt,'prediction':xy,'visibility':v[i*3+2],
            'confidence':p['confidence'],'error_px':math.dist(gt,xy)},'coverage_complete':False,'annotations_verified':False,
        'sample_review_status':'UNCHANGED','READY_FOR_CUT':False}
    envelope={'schema':SCHEMA,'bundle_fingerprint':manifest['bundle_fingerprint'],'dataset_manifest_sha256':manifest['dataset_manifest_sha256'],
        'source_coco_sha256':manifest['source_coco_sha256'],'export_id':str(uuid4()),'exported_utc':'2026-10-31T12:01:00Z',
        'decisions':[record],'coverage_complete':False,'sample_review_status':'UNCHANGED','READY_FOR_CUT':False}
    return manifest,envelope


class FocusedGeometryReviewTests(unittest.TestCase):
    def test_four_priority_identities_and_oracle_is_not_e2e(self):
        manifest,_=fixture();cases={c['case_id']:c for c in manifest['cases']};selected=[cases[k] for k in manifest['priority_case_ids']]
        self.assertEqual([(c['source_image_id'],c['source_annotation_id']) for c in selected],[(457,21651),(274,21758),(725,21919),(209,21768)])
        self.assertIsNone(selected[0]['predicted_region']);self.assertIsNotNone(selected[0]['oracle_region'])
        self.assertTrue(all(c['source_annotation_id']==c['gt_annotation']['id'] for c in selected))

    def test_new_save_rejects_foreign_evidence_but_history_stays_valid(self):
        m,value=fixture();value['decisions'][0]['evidence']='image725 / ann21919. SYNTHETIC foreign evidence'
        self.assertIs(validate_envelope(value,m),value)
        self.assertEqual(evidence_identity_warnings(value['decisions'][0])[0]['code'],'EVIDENCE_TARGET_IDENTITY_MISMATCH')
        with TemporaryDirectory() as tmp:
            store=GeometryReviewStore(directory=Path(tmp)/'reviews')
            with self.assertRaisesRegex(WurError,'identity mismatch'):store.save(value)
            self.assertFalse(store.directory.exists())
        self.assertEqual(value['decisions'][0]['evidence'],'image725 / ann21919. SYNTHETIC foreign evidence')

    def test_evidence_identity_leaves_comparative_mentions_and_free_text(self):
        _,value=fixture();record=value['decisions'][0]
        record['evidence']='image457 / ann21651. Compare with image725 / ann21919.'
        self.assertEqual(evidence_identity_warnings(record),[])
        self.assertEqual(leading_identity('annotation21651. Fixture'),{'image_id':None,'annotation_id':21651})
        self.assertIsNone(leading_identity('No explicit ID, anatomy must be inspected manually'))

    def test_all_63_gallery_links_have_exact_target_and_schema(self):
        class Links(HTMLParser):
            def __init__(self):super().__init__();self.links=[]
            def handle_starttag(self,tag,attrs):
                href=dict(attrs).get('href','')
                if tag=='a' and 'annotation_review.html?' in href:self.links.append(href)
        manifest,_=fixture();cases={c['case_id']:c for c in manifest['cases']};count=0
        for path in [AUDIT/'index.html',AUDIT/'supplemental/association_review/index.html']:
            parser=Links();parser.feed(path.read_text(encoding='utf-8'))
            for link in parser.links:
                q={k:v[0] for k,v in parse_qs(urlparse(link).query).items()};case=cases[q['case']]
                self.assertEqual(q['geometry'],'1');self.assertEqual(q['image_id'],str(case['source_image_id']))
                self.assertEqual(q['annotation_id'],str(case['source_annotation_id'] if case['source_annotation_id'] is not None else 'none'))
                self.assertEqual(q['task'],case['task']);self.assertIn(q['keypoint'],case['keypoint_names']);count+=1
        self.assertEqual(count,63)

    def test_separate_exclusive_versioned_files_and_round_trip(self):
        _,value=fixture()
        with TemporaryDirectory() as tmp:
            store=GeometryReviewStore(directory=Path(tmp)/'reviews');a=store.save(value);original=Path(a['path']).read_bytes()
            b=store.save(value);self.assertNotEqual(a['path'],b['path']);self.assertEqual(Path(a['path']).read_bytes(),original)
            self.assertEqual(json.loads(original),value);self.assertFalse(a['coverage_complete']);self.assertEqual(a['sample_review_status'],'UNCHANGED')

    def test_identity_schema_visibility_and_snapshot_tampering_rejected(self):
        m,value=fixture()
        mutations=[lambda v:v['decisions'][0]['target'].update(source_annotation_id=21758),
            lambda v:v['decisions'][0]['target'].update(keypoint_name='Pd'),
            lambda v:v['decisions'][0]['coordinate_snapshot'].update(gt=[0,0]),
            lambda v:v['decisions'][0]['coordinate_snapshot'].update(visibility=0),
            lambda v:v['decisions'][0]['coordinate_snapshot'].update(error_px=0),
            lambda v:v.update(bundle_fingerprint='wrong')]
        for mutate in mutations:
            with self.subTest(mutation=mutate):
                bad=deepcopy(value);mutate(bad)
                with self.assertRaises((WurError,ValueError)):validate_envelope(bad,m)

    def test_no_implicit_approval_and_require_human_attribution(self):
        m,value=fixture()
        for update in [{'coverage_complete':True},{'sample_review_status':'REVIEWED'},{'annotations_verified':True},{'manual_inspection':False},{'reviewer':''},{'evidence':''},{'observed_views':['source']},{'READY_FOR_CUT':True}]:
            bad=deepcopy(value);bad['decisions'][0].update(update)
            with self.assertRaises(WurError):validate_envelope(bad,m)

    def test_annotation_scope_is_distinct_and_preserves_source(self):
        m,value=fixture();before=json.dumps(m,sort_keys=True);r=value['decisions'][0]
        r['target'].update(scope='annotation',keypoint_index=None,keypoint_name=None)
        r['coordinate_snapshot']={'index':None,'name':'annotation','gt':None,'prediction':None,'visibility':None,'confidence':None,'error_px':None}
        validate_envelope(value,m);self.assertEqual(before,json.dumps(m,sort_keys=True))
        r['coordinate_snapshot']['gt']=[0,0]
        with self.assertRaises(WurError):validate_envelope(value,m)

    def test_store_refuses_protected_dataset_model_directories(self):
        for directory in [HARVEST/'datasets/normalized/new',HARVEST/'models/review']:
            with self.assertRaises(WurError):GeometryReviewStore(directory=directory)

    def test_geometry_export_cannot_enter_sample_coverage_statistics(self):
        from wur_review_stats import summarize_exports
        m,value=fixture()
        with self.assertRaises(WurError):summarize_exports([], [value], m['dataset_manifest_sha256'])

    def test_malformed_import_cannot_leave_a_partial_review(self):
        m,value=fixture()
        for bad in [[],None,{'schema':SCHEMA},dict(value,decisions=[None])]:
            with self.assertRaises((WurError,ValueError,TypeError,KeyError)):validate_envelope(bad,m)
        with TemporaryDirectory() as tmp:
            store=GeometryReviewStore(directory=Path(tmp)/'reviews');bad=deepcopy(value)
            bad['decisions'][0]['viewports']={'source':{'scale':float('nan')}}
            with self.assertRaises(ValueError):store.save(bad)
            self.assertFalse(store.directory.exists())

    def test_http_explicit_post_only_and_readonly_get(self):
        _,value=fixture()
        class QuietHandler(ReviewHandler):
            def log_message(self,*args):pass
        with TemporaryDirectory() as tmp:
            root=Path(tmp);(root/'source.txt').write_text('immutable source')
            server=ThreadingHTTPServer(('127.0.0.1',0),partial(QuietHandler,directory=tmp));server.geometry_store=GeometryReviewStore(directory=root/'reviews')
            thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start();base=f'http://127.0.0.1:{server.server_port}'
            def post(path,payload,origin=None,content_type='application/json'):
                headers={'Content-Type':content_type}
                if origin:headers['Origin']=origin
                return urlopen(Request(base+path,data=json.dumps(payload).encode(),headers=headers),timeout=5)
            try:
                self.assertEqual(urlopen(base+'/source.txt').read(),b'immutable source')
                self.assertFalse((root/'reviews').exists())
                foreign=deepcopy(value);foreign['decisions'][0]['evidence']='image725 / ann21919. Synthetic wrong target'
                with self.assertRaises(HTTPError) as e:post('/api/wur-geometry-reviews',foreign,base)
                self.assertEqual(e.exception.code,400);self.assertFalse((root/'reviews').exists())
                with post('/api/wur-geometry-reviews',value,base) as response:self.assertEqual(response.status,201)
                for path,origin,status in [('/source.txt',base,404),('/api/wur-geometry-reviews','https://untrusted.invalid',403)]:
                    with self.assertRaises(HTTPError) as e:post(path,value,origin)
                    self.assertEqual(e.exception.code,status)
                with self.assertRaises(HTTPError) as e:post('/api/wur-geometry-reviews',value,base,'text/plain')
                self.assertEqual(e.exception.code,400)
                self.assertEqual((root/'source.txt').read_text(),'immutable source');self.assertEqual(len(list((root/'reviews').glob('*.json'))),1)
            finally:server.shutdown();server.server_close();thread.join(3)


if __name__=='__main__':unittest.main()
