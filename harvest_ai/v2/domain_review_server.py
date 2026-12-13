"""Loopback-only manual domain reviewer. No models, cameras or controllers."""
from __future__ import annotations
import argparse
import base64
from datetime import datetime, timezone
import hmac
import logging
from pathlib import Path
import secrets
from http.server import ThreadingHTTPServer
from uuid import uuid4

from harvest_ai.scripts.serve_wur104_manual import Handler as SafeHandler
from .domain_review import DomainCatalog,DomainStore,ROOT,REVIEW_ROOT,encoded,strict_json

WEB=Path(__file__).resolve().parent/'web'
MAX_BODY=16*1024*1024


class Handler(SafeHandler):
    """Reuse fixed Host/path guard and no-store/CSP response headers."""
    server_version='TOTETDomainReview/1'

    def post_error(self,status,error):
        # Drain bounded rejected bodies before close, avoiding Windows TCP resets
        # that can hide a403 response from a legitimate local test/client.
        if not getattr(self,'_body_consumed',False) and not self.headers.get('Transfer-Encoding'):
            try:
                size=int(self.headers.get('Content-Length','0'))
                if 0<size<=MAX_BODY:
                    self.connection.settimeout(2);self.rfile.read(size)
            except (ValueError,OSError):pass
        self.reply(status,dict(error=str(error)))

    def do_GET(self):
        try:
            path,query=self.route();store=self.server.store;catalog=store.catalog
            def one(key):
                if set(query)!={key} or len(query[key])!=1:raise ValueError('One exact '+key+' required')
                return query[key][0]
            if path=='/api/context':return self.reply(200,catalog.context(one('case')))
            if path=='/api/image':return self.reply(200,catalog.image(one('case')),'image/png')
            if path=='/api/evidence':return self.reply(200,store.evidence(one('sha')))
            if path=='/' and query:
                if one('case') not in catalog.cases:raise ValueError('Unknown case deep link')
                query={}
            if query:raise ValueError('Unexpected query')
            if path=='/api/session':return self.reply(200,dict(token=self.server.token,synthetic_fixture=catalog.fixture,gallery_sha256=catalog.queue_sha,
                case_ids=list(catalog.cases),PROTOCOL_PENDING=True,READY_FOR_CUT=False))
            if path=='/api/state':
                events=store.events();return self.reply(200,dict(events=events,progress=store.progress(events)))
            if path=='/api/export':return self.reply(200,store.export())
            if path=='/api/export.csv':return self.reply(200,store.csv_export().encode('utf-8-sig'),'text/csv; charset=utf-8')
            assets={'/':'domain_review.html','/domain.js':'domain_review.js','/domain_tools.js':'domain_tools.js'}
            if path in assets:
                catalog.assert_unchanged();name=assets[path];content='text/html; charset=utf-8' if path=='/' else 'text/javascript; charset=utf-8'
                return self.reply(200,(WEB/name).read_bytes(),content)
            if path=='/draft_tools.js':return self.reply(200,(ROOT/'harvest_ai/scripts/wur104_manual_tools.js').read_bytes(),'text/javascript; charset=utf-8')
            if path=='/geometry_tools.js':return self.reply(200,(ROOT/'harvest_ai/reports/WUR-HUMAN-104-20261101-105054/review/reviewer_geometry_tools.js').read_bytes(),'text/javascript; charset=utf-8')
            return self.reply(404,dict(error='Unknown fixed domain endpoint'))
        except PermissionError as exc:self.reply(403,dict(error=str(exc)))
        except (ValueError,TypeError,KeyError,OSError) as exc:self.reply(400,dict(error=str(exc)))

    def do_POST(self):
        self._body_consumed=False
        try:
            path,query=self.route();origin=f'http://127.0.0.1:{self.server.server_port}'
            if self.headers.get('Origin')!=origin or not hmac.compare_digest(self.headers.get('X-Domain-Token',''),self.server.token):
                raise PermissionError('Current loopback Origin and session token required')
            if query or path not in ('/api/events','/api/import','/api/evidence'):
                return self.reply(404,dict(error='Unknown write endpoint'))
            if self.headers.get_content_type()!='application/json' or self.headers.get('Transfer-Encoding'):
                raise ValueError('Bounded JSON body required')
            size=int(self.headers.get('Content-Length','0'))
            if not 0<size<=MAX_BODY:raise ValueError('Body size limit exceeded')
            raw=self.rfile.read(size)
            self._body_consumed=True
            if len(raw)!=size:raise ValueError('Incomplete body')
            value=strict_json(raw.decode('utf-8'));store=self.server.store
            if path=='/api/evidence':
                if not isinstance(value,dict) or value.keys()!={'filename','data_base64'}:raise ValueError('Strict artifact upload required')
                result=store.add_evidence(value['filename'],value['data_base64'])
            else:result=store.save(value) if path=='/api/events' else store.import_events(value)
            self.reply(201,result)
        except PermissionError as exc:self.post_error(403,exc)
        except (ValueError,TypeError,KeyError,OSError) as exc:
            self.post_error(409 if any(word in str(exc) for word in ('Duplicate','fork','head','supersedes','conflicting')) else 400,exc)


def make_server(store,port=8792,logger=None):
    store.events()
    server=ThreadingHTTPServer(('127.0.0.1',port),Handler);server.store=store
    server.token=secrets.token_urlsafe(32);server.logger=logger or logging.getLogger('totet_domain_review')
    return server


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--port',type=int,default=8792)
    parser.add_argument('--check-only',action='store_true');parser.add_argument('--fixture-root',type=Path)
    parser.add_argument('--import-json',type=Path,help='Explicit local import of a bound domain export, without HTTP size limit')
    args=parser.parse_args()
    if not 1024<=args.port<=65535:parser.error('port must be1024..65535')
    if args.fixture_root:
        root=args.fixture_root.resolve();store=DomainStore(DomainCatalog(root/'candidates.json',fixture=True),root/'review')
    else:store=DomainStore(DomainCatalog())
    if args.import_json:
        if args.check_only:parser.error('--import-json cannot be combined with --check-only')
        print(encoded(store.import_events(strict_json(args.import_json.read_text(encoding='utf-8-sig')))).decode());return
    if args.check_only:
        print(encoded(dict(status='PASS_CHECK_ONLY',case_count=len(store.catalog.cases),review_root=str(store.root),
            progress=store.progress(),model_or_camera_opened=False)).decode());return
    logs=args.fixture_root/'logs' if args.fixture_root else ROOT/'harvest_ai/reports/v2_domain_review_server_logs'
    logs.mkdir(parents=True,exist_ok=True);logger=logging.getLogger('totet_domain_review');logger.setLevel(logging.INFO)
    logfile=logs/f'domain-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}.log'
    logger.addHandler(logging.FileHandler(logfile,mode='x',encoding='utf-8'));logger.addHandler(logging.StreamHandler())
    server=make_server(store,args.port,logger);logger.info('Open http://127.0.0.1:%s/ | synthetic=%s | reviews=%s',args.port,store.catalog.fixture,store.root)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()


if __name__=='__main__':main()
