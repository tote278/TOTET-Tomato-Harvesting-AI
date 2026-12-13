"""Existing reviewer server; only explicit geometry-review POSTs create versioned files."""
import argparse
import json
from functools import partial
from http.server import SimpleHTTPRequestHandler,ThreadingHTTPServer
from wur_dataset import WORKSPACE
from wur_geometry_review_store import GeometryReviewStore


class ReviewHandler(SimpleHTTPRequestHandler):
    def do_POST(self):
        if self.path!='/api/wur-geometry-reviews':self.send_error(404);return
        origin=self.headers.get('Origin')
        if origin and origin not in (f'http://127.0.0.1:{self.server.server_port}',f'http://localhost:{self.server.server_port}'):
            self.send_error(403,'Same-origin review request required');return
        try:
            size=int(self.headers.get('Content-Length','0'))
            if not 0<size<=2*1024*1024 or self.headers.get_content_type()!='application/json':raise ValueError('bounded JSON body required')
            payload=json.loads(self.rfile.read(size));result=self.server.geometry_store.save(payload)
            data=json.dumps(result).encode('utf-8');self.send_response(201);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
        except (ValueError,KeyError,TypeError,OSError) as exc:
            data=json.dumps({'status':'REJECTED','error':str(exc)}).encode('utf-8');self.send_response(400);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--port',type=int,default=8765);a=p.parse_args()
    if not 1024<=a.port<=65535:p.error('port must be 1024..65535')
    print(f'Open http://127.0.0.1:{a.port}/harvest_ai/scripts/annotation_review.html?wur=1',flush=True)
    print('Source files remain read-only. Explicit focused-geometry saves create versioned JSON in harvest_ai/reviews/wur_geometry_decisions. Ctrl+C stops server.',flush=True)
    server=ThreadingHTTPServer(('127.0.0.1',a.port),partial(ReviewHandler,directory=str(WORKSPACE)))
    server.geometry_store=GeometryReviewStore()
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()
if __name__=='__main__':main()
