"""Local WUR104 manual observations. Existing evidence stays immutable; no model imports."""
from __future__ import annotations

import argparse
import hmac
import json
import logging
import mimetypes
import secrets
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit
from uuid import uuid4

try:
    from .wur104_manual_store import BUNDLE, ROOT, Catalog, ReviewStore, encoded, sha, strict_json
except ImportError:
    from wur104_manual_store import BUNDLE, ROOT, Catalog, ReviewStore, encoded, sha, strict_json

SCRIPTS = Path(__file__).resolve().parent
MAX_BODY = 16 * 1024 * 1024


def viewer_adapter(source):
    """Checked runtime-only hooks; never rewrites gallery HTML, JS or queue files."""
    replacements = {
        'async function show(caseId) {': 'async function show(caseId) {\n    if(globalThis.Wur104ManualBridge && !globalThis.Wur104ManualBridge.beforeCase(caseId)) return;',
        'evidence();el(\'status\').textContent=\'Loading full-resolution RGB…\';':
            'evidence();if(globalThis.Wur104ManualBridge)globalThis.Wur104ManualBridge.afterCase(current);el(\'status\').textContent=\'Loading full-resolution RGB…\';',
        'function filter(preferred) {': 'function filter(preferred) {\n    if(globalThis.Wur104ManualBridge && !globalThis.Wur104ManualBridge.beforeFilter()) return;',
        'visible=q.cases.filter(c=>': 'visible=q.cases.filter(c=>(!globalThis.Wur104ManualBridge||globalThis.Wur104ManualBridge.acceptCase(c))&&',
        'Read-only · no decisions saved.': 'Viewer evidence read-only · observations saved separately below.',
        'generation++;current=null;image=null;view=null;draw();': 'generation++;current=null;image=null;view=null;if(globalThis.Wur104ManualBridge)globalThis.Wur104ManualBridge.afterCase(null);draw();',
        "function jump(id){el('type').value='';": "function jump(id){if(globalThis.Wur104ManualBridge&&!globalThis.Wur104ManualBridge.beforeCase(id))return;el('type').value='';",
        "filter(params.get('case'));": "globalThis.Wur104Viewer={current:()=>current,visible:()=>visible,jump,refresh:()=>filter(current?.case_id),focusBounds:b=>{if(image){view=T.fit(b,...size());draw();}}};filter(params.get('case'));",
    }
    for anchor, replacement in replacements.items():
        if source.count(anchor) != 1: raise ValueError('Immutable viewer adapter anchor mismatch')
        source = source.replace(anchor, replacement)
    return source


class Handler(BaseHTTPRequestHandler):
    server_version = 'WUR104Manual/1'

    def log_message(self, pattern, *args):
        self.server.logger.info('%s %s', self.client_address[0], pattern % args)

    def reply(self, status, body, content_type='application/json; charset=utf-8'):
        data = encoded(body) if not isinstance(body, bytes) else body
        self.send_response(status)
        for key, value in [('Content-Type', content_type), ('Content-Length', str(len(data))),
                           ('Cache-Control', 'no-store'), ('X-Content-Type-Options', 'nosniff'),
                           ('Referrer-Policy', 'no-referrer'),
                           ('Content-Security-Policy', "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'")]:
            self.send_header(key, value)
        self.end_headers()
        if self.command != 'HEAD': self.wfile.write(data)

    def route(self):
        expected = f'127.0.0.1:{self.server.server_port}'
        if self.headers.get('Host') != expected: raise PermissionError('Loopback Host required')
        parsed = urlsplit(self.path); path = unquote(parsed.path)
        if any(x in path for x in ('\\', '\x00', '%')) or any(p in ('.', '..') for p in path.split('/')):
            raise ValueError('Path traversal rejected')
        return path, parse_qs(parsed.query, keep_blank_values=True)

    def do_GET(self):
        try:
            path, query = self.route(); store = self.server.store; catalog = store.catalog
            if path == '/api/session':
                return self.reply(200, dict(token=self.server.token, synthetic_fixture=catalog.fixture,
                    queue_sha256=catalog.queue_sha, schema='wur104_manual_session_v1'))
            if path == '/api/state':
                events = store.events(); return self.reply(200, dict(events=events, progress=store.progress(events)))
            if path == '/api/context':
                if set(query) != {'case'} or len(query['case']) != 1: raise ValueError('One exact case ID required')
                return self.reply(200, catalog.context(query['case'][0]))
            if path == '/api/export': return self.reply(200, store.export())
            if path == '/':
                self.send_response(302);self.send_header('Location','/review/');self.send_header('Content-Length','0');self.end_headers();return
            if path == '/review/':
                catalog.assert_unchanged()
                if catalog.fixture:
                    html = (SCRIPTS/'wur104_human_review.html').read_text(encoding='utf-8').replace('/* REVIEW_QUEUE_DATA */',
                        json.dumps(catalog.queue, ensure_ascii=False).replace('<', '\\u003c'))
                else:
                    html = self.asset('index.html').decode('utf-8')
                injection = '<script src="/manual/tools.js"></script><script src="/manual/app.js"></script>'
                if html.count('</html>') != 1: raise ValueError('Viewer HTML adapter anchor mismatch')
                return self.reply(200, html.replace('</html>', injection+'</html>').encode('utf-8'), 'text/html; charset=utf-8')
            if path == '/review/review.js':
                source = self.asset('review.js').decode('utf-8')
                return self.reply(200, viewer_adapter(source).encode('utf-8'), 'text/javascript; charset=utf-8')
            if path in ('/manual/tools.js', '/manual/app.js'):
                name = 'wur104_manual_tools.js' if path.endswith('tools.js') else 'wur104_manual_review.js'
                return self.reply(200, (SCRIPTS/name).read_bytes(), 'text/javascript; charset=utf-8')
            if path == '/manual/schema.json':
                return self.reply(200, (ROOT/'harvest_ai/configs/wur104_manual_review_v1.schema.json').read_bytes())
            if path.startswith('/review/') and not query:
                relative = path[len('/review/'):]
                return self.reply(200, self.asset(relative), mimetypes.guess_type(relative)[0] or 'application/octet-stream')
            self.reply(404, dict(error='Unknown fixed route'))
        except PermissionError as exc: self.reply(403, dict(error=str(exc)))
        except (ValueError, TypeError, KeyError, OSError) as exc: self.reply(400, dict(error=str(exc)))

    def asset(self, relative):
        catalog = self.server.store.catalog
        if catalog.fixture:
            if relative == 'review.js': return (BUNDLE/'review.js').read_bytes()
            if relative == 'reviewer_geometry_tools.js': return (BUNDLE/relative).read_bytes()
            allowed = {f'{kind}/image{i}.{ext}' for i in catalog.queue['images'] for kind, ext in [('rgb','png'),('thumbnails','jpg')]}
            if relative not in allowed: raise ValueError('Unknown fixture asset')
            path = (catalog.path.parent/relative).resolve()
            if not path.is_relative_to(catalog.path.parent): raise ValueError('Fixture asset traversal')
        else:
            if relative not in catalog.asset_hashes: raise ValueError('Unknown immutable asset')
            path = (BUNDLE/relative).resolve()
            if not path.is_relative_to(BUNDLE.resolve()) or sha(path) != catalog.asset_hashes[relative]:
                raise ValueError('Asset SHA or path mismatch')
        return path.read_bytes()

    def do_HEAD(self): self.do_GET()

    def do_POST(self):
        try:
            path, query = self.route(); origin = f'http://127.0.0.1:{self.server.server_port}'
            token = self.headers.get('X-WUR104-Token', '')
            if self.headers.get('Origin') != origin or not hmac.compare_digest(token, self.server.token):
                raise PermissionError('Same-origin and current local session token required')
            if query or path not in ('/api/events', '/api/import'): return self.reply(404, dict(error='Unknown write route'))
            if self.headers.get_content_type() != 'application/json' or self.headers.get('Transfer-Encoding'):
                raise ValueError('Bounded JSON body required')
            size = int(self.headers.get('Content-Length', '0'))
            if not 0 < size <= MAX_BODY: raise ValueError('Body size limit exceeded')
            raw = self.rfile.read(size)
            if len(raw) != size: raise ValueError('Incomplete request body')
            value = strict_json(raw.decode('utf-8'))
            result = self.server.store.save(value) if path == '/api/events' else self.server.store.import_events(value)
            self.reply(201, result)
        except PermissionError as exc: self.reply(403, dict(error=str(exc)))
        except (ValueError, TypeError, KeyError, OSError) as exc:
            code = 409 if any(word in str(exc) for word in ('Duplicate', 'fork', 'head', 'supersedes', 'conflicting')) else 400
            self.reply(code, dict(error=str(exc)))


def make_server(store, port=8791, logger=None):
    server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    server.store = store; server.token = secrets.token_urlsafe(32)
    server.logger = logger or logging.getLogger('wur104_manual')
    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8791)
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--fixture-root', type=Path, help='Synthetic test directory only; never real review data')
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535: parser.error('port must be1024..65535')
    if args.fixture_root:
        fixture = args.fixture_root.resolve(); catalog = Catalog(fixture/'review_queue.json', fixture=True)
        store = ReviewStore(catalog, fixture/'events')
    else: store = ReviewStore(Catalog())
    if args.check_only:
        progress=store.progress();progress.pop('case_status')
        print(json.dumps(dict(status='PASS_CHECK_ONLY', queue_cases=len(store.catalog.cases),
            event_directory=str(store.directory), progress=progress, no_model_or_training=True), indent=2)); return
    logs = (args.fixture_root.resolve()/'logs') if args.fixture_root else ROOT/'harvest_ai/reports/wur104_manual_server_logs'
    logs.mkdir(parents=True, exist_ok=True)
    logfile = logs/f'manual-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}.log'
    logger = logging.getLogger('wur104_manual'); logger.setLevel(logging.INFO)
    handler = logging.FileHandler(logfile, mode='x', encoding='utf-8'); logger.addHandler(handler)
    console = logging.StreamHandler(); logger.addHandler(console)
    store.events()  # fail closed on corrupt history before opening the socket
    server = make_server(store, args.port, logger)
    logger.info('Open http://127.0.0.1:%s/review/ · fixture=%s · events=%s · log=%s',
                server.server_port, store.catalog.fixture, store.directory, logfile)
    try: server.serve_forever()
    except KeyboardInterrupt: pass
    finally: server.server_close(); handler.close()


if __name__ == '__main__': main()
