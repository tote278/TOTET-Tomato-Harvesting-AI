"""Guarded loopback launcher using unchanged V4 HTTP handler, UI and event engine."""
import argparse
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from uuid import uuid4
from harvest_ai.v4.catalog import ROOT
from harvest_ai.v4.server import make_server
from .research import ResearchCatalog, ResearchStore


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--catalog',type=Path,required=True);p.add_argument('--port',type=int,default=8795)
    p.add_argument('--check-only',action='store_true');a=p.parse_args()
    if not 1024<=a.port<=65535:p.error('port must be 1024..65535')
    try:
        cat=ResearchCatalog(a.catalog);store=ResearchStore(cat)
        if a.check_only:
            print(json.dumps(dict(status='PASS_CHECK_ONLY',frames=len(cat.frames),progress=store.progress(),
                flags=cat.research['flags'],review_events_path=str(store.directory)),ensure_ascii=False));return
        logs=ROOT/'harvest_ai/reports/v41_research_server_logs';logs.mkdir(exist_ok=True)
        logger=logging.getLogger('v41_research');logger.setLevel(logging.INFO)
        logger.addHandler(logging.FileHandler(logs/f'{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex}.log',mode='x',encoding='utf-8'))
        logger.addHandler(logging.StreamHandler());server=make_server(store,a.port,logger)
    except (ValueError,OSError,KeyError,TypeError) as exc:p.exit(2,'BLOCKED: '+str(exc)+'\n')
    print(f'V4.1 research: http://127.0.0.1:{server.server_port}/ | {cat.research["flags"]} | events={store.directory}',flush=True)
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()


if __name__=='__main__':main()
