"""Local-only V2 pilot form for one explicitly imported bundle. No robot/model APIs."""
from __future__ import annotations
import argparse,json,mimetypes
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit,unquote
from .store import SnapshotStore
from .validator import ROOT,safe_path,load_json,SCHEMA_PATH,validate_bundle


def create_server(root,port=8790,allow_synthetic=False):
    store=SnapshotStore(root,allow_synthetic=allow_synthetic)
    class Handler(BaseHTTPRequestHandler):
        def respond(self,status,data,content_type='application/json'):
            if isinstance(data,(dict,list)):data=json.dumps(data,ensure_ascii=False,allow_nan=False).encode('utf-8')
            elif isinstance(data,str):data=data.encode('utf-8')
            self.send_response(status);self.send_header('Content-Type',content_type);self.send_header('Content-Length',str(len(data)));self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff');self.end_headers();self.wfile.write(data)
        def do_GET(self):
            route=unquote(urlsplit(self.path).path)
            try:
                if route=='/api/bundle':self.respond(200,store.current());return
                if route=='/api/schema':self.respond(200,load_json(SCHEMA_PATH));return
                if route in ('/','/pilot.js','/pilot_tools.js'):
                    path=ROOT/'web'/('pilot.html' if route=='/' else route[1:]);self.respond(200,path.read_bytes(),mimetypes.guess_type(path.name)[0] or 'text/plain');return
                if route.startswith('/media/'):
                    allowed={f['rgb']['path'] for f in store.current()['bundle']['frames']}
                    if route[1:] not in allowed:raise ValueError('unregistered RGB path')
                    path=safe_path(store.root,route[1:]);self.respond(200,path.read_bytes(),'image/png');return
                self.respond(404,{'error':'Unknown V2 endpoint'})
            except (ValueError,OSError,KeyError) as exc:self.respond(400,{'error':str(exc)})
        def do_POST(self):
            if self.path not in ('/api/snapshots','/api/validate'):self.respond(404,{'error':'Unknown V2 endpoint'});return
            origin=self.headers.get('Origin')
            if origin and origin not in (f'http://127.0.0.1:{self.server.server_port}',f'http://localhost:{self.server.server_port}'):
                self.respond(403,{'error':'Same-origin request required'});return
            try:
                size=int(self.headers.get('Content-Length','0'))
                if not 0<size<=8*1024*1024 or self.headers.get_content_type()!='application/json':raise ValueError('bounded JSON body required')
                def reject(value):raise ValueError('nonfinite JSON')
                def pairs(items):
                    value={}
                    for key,item in items:
                        if key in value:raise ValueError('duplicate JSON key')
                        value[key]=item
                    return value
                payload=json.loads(self.rfile.read(size),parse_constant=reject,object_pairs_hook=pairs)
                if self.path=='/api/validate':
                    if not isinstance(payload,dict) or set(payload)!={'bundle'}:raise ValueError('exact validation envelope required')
                    self.respond(200,validate_bundle(payload['bundle'],store.root,allow_synthetic=store.allow_synthetic));return
                if not isinstance(payload,dict) or set(payload)!={'base_sha256','bundle'}:raise ValueError('exact snapshot envelope required')
                self.respond(201,store.save(payload['bundle'],payload['base_sha256']))
            except (ValueError,OSError,KeyError,TypeError) as exc:self.respond(409 if 'stale' in str(exc) else 400,{'error':str(exc)})
    server=ThreadingHTTPServer(('127.0.0.1',port),Handler);server.store=store;return server


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);p.add_argument('--port',type=int,default=8790);a=p.parse_args()
    if not 1024<=a.port<=65535:p.error('port must be1024..65535')
    try:server=create_server(a.root,a.port)
    except (ValueError,OSError) as exc:p.exit(1,f'FAIL: {exc}\n')
    print(f'V2 pilot: http://127.0.0.1:{a.port}/ | PROTOCOL_PENDING remains pending until external confirmation. Ctrl+C stops server.',flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()


if __name__=='__main__':main()
