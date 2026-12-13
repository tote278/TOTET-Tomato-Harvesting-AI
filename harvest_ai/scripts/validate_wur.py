"""Read-only validation of a WUR structural derivative."""
import argparse,json
from pathlib import Path
from wur_dataset import DEFAULT_OUTPUT,validate_derivative
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset',type=Path,default=DEFAULT_OUTPUT)
    a=p.parse_args();r=validate_derivative(a.dataset);print(json.dumps(r,indent=2));return 0 if r['format_valid'] else 1
if __name__=='__main__':raise SystemExit(main())
