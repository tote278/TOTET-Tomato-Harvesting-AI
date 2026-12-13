"""Prepare the existing pinned local WUR source; no downloads, no training."""
import argparse
import json
from pathlib import Path
from wur_dataset import RAW,DEFAULT_OUTPUT,build_derivative,WurError

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw',type=Path,default=RAW);parser.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    parser.add_argument('--previews',type=int,default=30);parser.add_argument('--phash-distance',type=int,default=6)
    args=parser.parse_args()
    if args.previews<30 or not 0<=args.phash_distance<=12:parser.error('at least 30 previews and pHash distance 0..12 required')
    try:print(json.dumps(build_derivative(args.raw,args.output,args.previews,args.phash_distance),indent=2))
    except (WurError,OSError) as exc:parser.exit(1,str(exc)+'\n')
if __name__=='__main__':main()
