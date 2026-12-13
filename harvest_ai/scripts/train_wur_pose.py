import argparse
from wur_runtime import train_main
if __name__=='__main__':
    parser=argparse.ArgumentParser(add_help=False);parser.add_argument('--part',choices=('peduncle','petiole'),required=True)
    args,rest=parser.parse_known_args();raise SystemExit(train_main(args.part+'_pose',rest))
