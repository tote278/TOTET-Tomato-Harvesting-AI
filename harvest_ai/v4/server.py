"""Local-only V4 fruit/pedicel observer for explicitly supplied offline RGB."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hmac
import logging
from pathlib import Path
import secrets
from http.server import ThreadingHTTPServer
from uuid import uuid4

from harvest_ai.scripts.serve_wur104_manual import Handler as SafeHandler
from harvest_ai.scripts.wur104_manual_store import strict_json
from .catalog import Catalog, ROOT
from .pipeline import replay
from .store import PairStore

WEB=Path(__file__).resolve().parent/'web'
MAX_BODY=4*1024*1024


class Handler(SafeHandler):
    server_version='TOTETFruitFirstOffline/1'

    def setup(self):
        super().setup(); self.connection.settimeout(5)

    def do_GET(self):
        try:
            path,query=self.route(); store=self.server.store; cat=store.catalog
            def one(key):
                if set(query)!={key} or len(query[key])!=1:raise ValueError('One exact '+key+' required')
                return query[key][0]
            if path=='/api/image':return self.reply(200,cat.image(one('frame')),'image/png')
            if path=='/api/replay':return self.reply(200,replay(store,one('episode')))
            if query:raise ValueError('Unexpected query')
            if path in ('/','/app.js'):
                cat.assert_unchanged(); name='index.html' if path=='/' else 'app.js'
                return self.reply(200,(WEB/name).read_bytes(),'text/html; charset=utf-8' if path=='/' else 'text/javascript; charset=utf-8')
            if path=='/api/session':
                cat.assert_unchanged()
                return self.reply(200,dict(token=self.server.token,catalog_sha256=cat.sha256,catalog=cat.value,
                    synthetic_fixture=cat.fixture,PROTOCOL_PENDING=True,execution_authorized=False,READY_FOR_CUT=False))
            if path=='/api/state':return self.reply(200,dict(events=store.events(),heads=store.heads(),progress=store.progress()))
            if path=='/api/export':return self.reply(200,store.export())
            return self.reply(404,dict(error='Unknown fixed V4 route'))
        except PermissionError as exc:self.reply(403,dict(error=str(exc)))
        except (ValueError,TypeError,KeyError,OSError) as exc:self.reply(400,dict(error=str(exc)))

    def do_POST(self):
        consumed=False
        try:
            path,query=self.route(); origin=f'http://127.0.0.1:{self.server.server_port}'
            if self.headers.get('Origin')!=origin or not hmac.compare_digest(self.headers.get('X-V4-Token',''),self.server.token):
                raise PermissionError('Current local Origin and session token required')
            if query or path not in ('/api/events','/api/import'):raise ValueError('Fixed event/import endpoint required')
            if self.headers.get_content_type()!='application/json' or self.headers.get('Transfer-Encoding'):raise ValueError('Bounded strict JSON required')
            size=int(self.headers.get('Content-Length','0'))
            if not 0<size<=MAX_BODY:raise ValueError('Body exceeds 4MiB limit')
            body=self.rfile.read(size)
            consumed=True
            if len(body)!=size:raise ValueError('Incomplete JSON body')
            value=strict_json(body.decode('utf-8')); store=self.server.store
            return self.reply(201,store.save(value) if path=='/api/events' else store.import_events(value))
        except PermissionError as exc:
            # Windows can reset TCP with unread rejected bytes, hiding the 403.
            if not consumed and not self.headers.get('Transfer-Encoding'):
                try:
                    size=int(self.headers.get('Content-Length','0'))
                    if 0<size<=MAX_BODY:self.rfile.read(size)
                except (ValueError,OSError):pass
            self.reply(403,dict(error=str(exc)))
        except (ValueError,TypeError,KeyError,OSError) as exc:
            self.reply(409 if any(word in str(exc).lower() for word in ('duplicate','fork','head','supersedes')) else 400,dict(error=str(exc)))
        finally:
            # Rejected request bodies must not be parsed as another HTTP request.
            self.close_connection=True


def make_server(store,port=8794,logger=None):
    store.events(); server=ThreadingHTTPServer(('127.0.0.1',port),Handler)
    server.store=store; server.token=secrets.token_urlsafe(32)
    server.logger=logger or logging.getLogger('totet_v4_offline'); return server


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--catalog',type=Path,required=True); parser.add_argument('--review-root',type=Path)
    parser.add_argument('--allow-synthetic',action='store_true'); parser.add_argument('--port',type=int,default=8794)
    parser.add_argument('--check-only',action='store_true'); args=parser.parse_args()
    if not 1024<=args.port<=65535:parser.error('port must be 1024..65535')
    try:
        cat=Catalog(args.catalog,allow_synthetic=args.allow_synthetic); store=PairStore(cat,args.review_root)
        if args.check_only:
            print(__import__('json').dumps(dict(status='PASS_CHECK_ONLY',frames=len(cat.frames),progress=store.progress(),
                real_camera_opened=False,model_loaded=False))); return
        logs=(store.root.parent/'logs') if cat.fixture else ROOT/'harvest_ai/reports/v4_fruit_first_server_logs'
        logs.mkdir(parents=True,exist_ok=True); logger=logging.getLogger('totet_v4_offline'); logger.setLevel(logging.INFO)
        logger.addHandler(logging.FileHandler(logs/f'v4-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}.log',mode='x',encoding='utf-8'))
        logger.addHandler(logging.StreamHandler()); server=make_server(store,args.port,logger)
    except (ValueError,OSError) as exc:parser.exit(2,'BLOCKED: '+str(exc)+'\n')
    print(f'Offline V4: http://127.0.0.1:{server.server_port}/ | synthetic={cat.fixture} | events={store.directory}',flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()


if __name__=='__main__':main()
