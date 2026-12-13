import unittest,json,threading
from tempfile import TemporaryDirectory
from urllib.request import urlopen,Request
from urllib.error import HTTPError
from fixtures import imported,annotated
from harvest_ai.v2.server import create_server


class HttpTests(unittest.TestCase):
    def test_scoped_get_explicit_save_and_foreign_origin(self):
        with TemporaryDirectory() as tmp:
            bundle,root=imported(tmp);server=create_server(root,0,allow_synthetic=True);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
            base=f'http://127.0.0.1:{server.server_port}'
            try:
                with urlopen(base+'/') as response:self.assertIn(b'PROTOCOL_PENDING',response.read())
                value=json.load(urlopen(base+'/api/bundle'));self.assertEqual(value['revision'],0)
                self.assertEqual(urlopen(base+'/media/'+bundle['frames'][0]['rgb']['path'].removeprefix('media/')).status,200)
                for route in ['/../../CHECKPOINT.md','/media/../manifest.json','/models/best.pt']:
                    with self.assertRaises(HTTPError):urlopen(base+route)
                payload=json.dumps({'base_sha256':value['sha256'],'bundle':annotated(bundle)}).encode()
                validation=json.load(urlopen(Request(base+'/api/validate',data=json.dumps({'bundle':annotated(bundle)}).encode(),headers={'Content-Type':'application/json','Origin':base})))
                self.assertTrue(validation['valid']);self.assertFalse((root/'versions').exists())
                def post(origin):return urlopen(Request(base+'/api/snapshots',data=payload,headers={'Origin':origin,'Content-Type':'application/json'}))
                with self.assertRaises(HTTPError) as e:post('https://foreign.invalid')
                self.assertEqual(e.exception.code,403)
                with post(base) as response:self.assertEqual(response.status,201)
                with self.assertRaises(HTTPError) as e:post(base)
                self.assertEqual(e.exception.code,409)
                self.assertEqual(len(list((root/'versions').glob('revision-*.json'))),1)
            finally:server.shutdown();server.server_close();thread.join(3)


if __name__=='__main__':unittest.main()
