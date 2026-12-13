"""Loopback HTTP tests, using a synthetic store under TemporaryDirectory only."""
import importlib,json,threading,unittest,urllib.request,urllib.error
from pathlib import Path
import test_wur104_manual_review as fixtures


class ManualServerTests(unittest.TestCase):
    def setUp(self):
        self.fixture=fixtures.ManualReviewStoreTests();self.fixture.setUp();self.addCleanup(self.fixture.tearDown)

    def store(self):return self.fixture.store()
    def event(self,store):return self.fixture.event(store)

    def test_HTTP_fixed_routes_origin_token_traversal_and_restart(self):
        api=importlib.import_module('harvest_ai.scripts.serve_wur104_manual')
        store=self.store();server=api.make_server(store,0)
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        base=f'http://127.0.0.1:{server.server_port}'
        try:
            session=json.load(urllib.request.urlopen(base+'/api/session'))
            body=json.dumps(self.event(store)).encode()
            def post(headers):
                return urllib.request.urlopen(urllib.request.Request(base+'/api/events',data=body,headers=headers))
            with self.assertRaises(urllib.error.HTTPError) as e:post({'Content-Type':'application/json'})
            self.assertEqual(e.exception.code,403)
            headers={'Origin':base,'Content-Type':'application/json','X-WUR104-Token':session['token']}
            self.assertEqual(post(headers).status,201)
            self.assertEqual(json.load(urllib.request.urlopen(base+'/api/state'))['progress']['event_count'],1)
            for path in ['/review/%2e%2e/AGENTS.md','/review/..%5cAGENTS.md','/CHECKPOINT.md','/api/events/../../source']:
                with self.assertRaises(urllib.error.HTTPError):urllib.request.urlopen(base+path)
            bad=dict(headers,Origin='http://evil.example')
            with self.assertRaises(urllib.error.HTTPError) as e:post(bad)
            self.assertEqual(e.exception.code,403)
            self.assertEqual(self.store().events(),store.events())
        finally:server.shutdown();server.server_close();thread.join()

    def test_runtime_adapter_fails_closed_if_legacy_script_changes(self):
        api=importlib.import_module('harvest_ai.scripts.serve_wur104_manual')
        original=Path(api.BUNDLE/'review.js').read_text(encoding='utf-8')
        adapted=api.viewer_adapter(original)
        self.assertIn('Wur104ManualBridge',adapted)
        self.assertIn('Wur104Viewer',adapted)
        self.assertEqual(Path(api.BUNDLE/'review.js').read_text(encoding='utf-8'),original)
        with self.assertRaises(ValueError):api.viewer_adapter(original.replace('async function show(caseId)', 'async function renamed(caseId)'))


if __name__=='__main__':unittest.main()
