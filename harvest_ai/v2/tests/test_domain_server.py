import base64
import http.client
import importlib
import json
from pathlib import Path
import tempfile
import threading
import unittest
try:
    from .domain_fixtures import manifest,event
except ImportError:
    from domain_fixtures import manifest,event


class DomainServerTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix='SYNTHETIC-DOMAIN-HTTP-');self.addCleanup(self.temp.cleanup)
        root=Path(self.temp.name);path=manifest(root)
        api=importlib.import_module('harvest_ai.v2.domain_review');server=importlib.import_module('harvest_ai.v2.domain_review_server')
        self.store=api.DomainStore(api.DomainCatalog(path,fixture=True),root/'reviews');self.server=server.make_server(self.store,0)
        thread=threading.Thread(target=self.server.serve_forever,daemon=True);thread.start()
        self.addCleanup(self.server.server_close);self.addCleanup(self.server.shutdown)

    def request(self,method,path,value=None,headers=None):
        conn=http.client.HTTPConnection('127.0.0.1',self.server.server_port,timeout=10)
        body=json.dumps(value).encode() if value is not None else None
        h={'Content-Type':'application/json','Origin':f'http://127.0.0.1:{self.server.server_port}','X-Domain-Token':self.server.token}
        h.update(headers or {});conn.request(method,path,body,headers=h);reply=conn.getresponse();data=reply.read();status=reply.status;conn.close();return status,data

    def test_default_session_and_all_pending_without_writes(self):
        code,data=self.request('GET','/api/session');self.assertEqual(code,200);self.assertTrue(json.loads(data)['synthetic_fixture'])
        code,data=self.request('GET','/api/state');self.assertEqual(json.loads(data)['progress']['event_count'],0)
        self.assertFalse(self.store.directory.exists())

    def test_reviewer_deep_link_accepts_only_one_known_case(self):
        self.assertEqual(self.request('GET','/?case=SYN-001')[0],200)
        self.assertEqual(self.request('GET','/?case=../../source')[0],400)

    def test_blank_post_and_unknown_routes_do_not_create_events(self):
        self.assertEqual(self.request('POST','/api/events',{})[0],400)
        self.assertEqual(self.request('POST','/api/robot',{})[0],404);self.assertEqual(self.store.events(),[])

    def test_source_image_endpoint_binds_case_only(self):
        self.assertEqual(self.request('GET','/api/image?case=SYN-001')[0],200)
        self.assertEqual(self.request('GET','/api/image?case=../../source')[0],400)
        self.assertEqual(self.request('GET','/api/image?path=images/SYNTHETIC-1.png')[0],400)

    def test_Host_Origin_token_and_traversal_fail_closed(self):
        for header in ({'Host':'evil.example'},{'Origin':'http://evil.example'},{'X-Domain-Token':'wrong'}):
            self.assertEqual(self.request('POST','/api/events',event(self.store),header)[0],403)
        self.assertEqual(self.request('GET','/%2e%2e/source')[0],400)
        self.assertEqual(self.store.events(),[])

    def test_save_state_JSON_CSV_and_exact_import_replay(self):
        self.assertEqual(self.request('POST','/api/events',event(self.store))[0],201)
        code,data=self.request('GET','/api/state');self.assertEqual(json.loads(data)['progress']['case_status']['SYN-001'],'PARTIALLY_REVIEWED')
        code,data=self.request('GET','/api/export');value=json.loads(data);self.assertEqual(code,200)
        self.assertEqual(self.request('POST','/api/import',value)[0],201)
        code,data=self.request('GET','/api/export.csv');self.assertEqual(code,200);self.assertIn(b'SYN-001',data)
        self.assertEqual(len(self.store.events()),1)

    def test_evidence_upload_download_and_malformed_upload(self):
        code,data=self.request('POST','/api/evidence',{'filename':'SYNTHETIC.txt','data_base64':base64.b64encode(b'SYNTHETIC ONLY').decode()})
        self.assertEqual(code,201);digest=json.loads(data)['sha256']
        self.assertEqual(self.request('GET','/api/evidence?sha='+digest)[0],200)
        self.assertEqual(self.request('POST','/api/evidence',{'filename':'SYNTHETIC.txt','data_base64':'***'})[0],400)


if __name__=='__main__':unittest.main()
