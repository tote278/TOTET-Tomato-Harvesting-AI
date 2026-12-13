"""Prepare, check or replay offline artifacts. Never run inference or devices."""
import argparse
import json
from pathlib import Path
from .catalog import Catalog, prepare_v2, write_json
from .store import PairStore
from .pipeline import replay
from harvest_ai.v2.offline_output import new_offline_output_path
from .catalog import ROOT


def main():
    p=argparse.ArgumentParser(description=__doc__); commands=p.add_subparsers(dest='command',required=True)
    prepare=commands.add_parser('prepare-v2'); prepare.add_argument('--v2-root',type=Path,required=True); prepare.add_argument('--output',type=Path,required=True)
    prepare.add_argument('--predictions',type=Path,help='Optional existing exact-frame fruit prediction metadata; never runs a model')
    for name in ('check','replay'):
        cmd=commands.add_parser(name); cmd.add_argument('--catalog',type=Path,required=True); cmd.add_argument('--review-root',type=Path)
        if name=='replay':cmd.add_argument('--review-episode',required=True); cmd.add_argument('--output',type=Path)
    args=p.parse_args()
    try:
        if args.command=='prepare-v2':result=dict(catalog=str(prepare_v2(args.v2_root,args.output,predictions=args.predictions)),GT_created=0)
        else:
            store=PairStore(Catalog(args.catalog),args.review_root)
            result=store.progress() if args.command=='check' else replay(store,args.review_episode)
            if args.command=='replay' and args.output:
                output=new_offline_output_path(args.output,v2_root=ROOT/'harvest_ai/v2')
                if output.resolve().is_relative_to(store.catalog.root):raise ValueError('Replay output must stay outside read-only catalog')
                write_json(output,result)
        print(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2))
    except (ValueError,OSError) as exc:p.exit(2,'BLOCKED: '+str(exc)+'\n')


if __name__=='__main__':main()
