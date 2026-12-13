import json
import threading
from urllib.request import Request, urlopen
from urllib.error import HTTPError

import pytest

from harvest_ai.v4.server import make_server
from harvest_ai.v4.store import PairStore
from harvest_ai.v4.tests.fixtures import catalog, event


@pytest.fixture
def server(tmp_path):
    cat=catalog(tmp_path/'catalog'); store=PairStore(cat,tmp_path/'reviews'); http=make_server(store,0)
    thread=threading.Thread(target=http.serve_forever,daemon=True); thread.start()
    yield http,cat,store
    http.shutdown(); http.server_close(); thread.join(3)


def call(http,path,body=None,**headers):
    base=f'http://127.0.0.1:{http.server_port}'
    if body is not None:
        headers={'Content-Type':'application/json','Origin':base,'X-V4-Token':http.token,**headers}
        body=json.dumps(body).encode()
    request=Request(base+path,data=body,headers=headers)
    try:
        with urlopen(request,timeout=5) as response:return response.status,response.read(),response.headers
    except HTTPError as error:return error.code,error.read(),error.headers


def test_local_browser_routes_and_no_default_events(server):
    http,cat,store=server
    for path in ('/','/app.js','/api/session','/api/state','/api/image?frame=F1','/api/export'):
        status,body,headers=call(http,path); assert status==200
        assert headers['Cache-Control']=='no-store' and 'frame-ancestors' in headers['Content-Security-Policy']
    assert store.events()==[]


def test_http_save_load_import_and_replay(server):
    http,cat,store=server; e=event(cat)
    assert call(http,'/api/events',e)[0]==201
    assert len(json.loads(call(http,'/api/state')[1])['events'])==1
    exported=json.loads(call(http,'/api/export')[1]); assert call(http,'/api/import',exported)[0]==201
    result=json.loads(call(http,'/api/replay?episode='+e['review_episode_id'])[1])
    assert result['state']=='REQUEST_NEW_OBSERVATION' and not result['execution_authorized']


@pytest.mark.parametrize('path',['/../CHECKPOINT.md','/%2e%2e/CHECKPOINT.md','/api/image?frame=../F1','/source/dataset.json'])
def test_no_traversal_or_arbitrary_filesystem_route(server,path):
    http,cat,store=server; assert call(http,path)[0] in (400,404)
    assert store.events()==[]


def test_host_origin_token_and_duplicate_protection(server):
    http,cat,store=server; e=event(cat)
    assert call(http,'/api/session',Host='evil.invalid')[0]==403
    for headers in ({'Origin':'https://evil.invalid'},{'X-V4-Token':'wrong'}):
        assert call(http,'/api/events',e,**headers)[0]==403
    assert call(http,'/api/events',e)[0]==201
    assert call(http,'/api/events',e)[0]==409
    assert len(store.events())==1
