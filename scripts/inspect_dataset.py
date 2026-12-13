"""Recursively inspect the source COCO dataset without changing it."""
import argparse
import json
from pathlib import Path

from dataset import ROOT, inspect_source, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "laboro_little")
    parser.add_argument("--report", type=Path, default=ROOT / "reports/source_inspection.json")
    args = parser.parse_args()
    print(f"Scanning all source images and annotations: {args.source.resolve()} (may take a few minutes)", flush=True)
    try:
        report = inspect_source(args.source).report
    except ValueError as exc:
        write_json(args.report, {"status": "FAIL", "errors": [str(exc)]})
        parser.exit(1, f"ERROR: {exc}\n")
    write_json(args.report, report)
    print(json.dumps({k: v for k, v in report.items() if k not in ("inventory",)}, indent=2, ensure_ascii=False))
    print(f"Report: {args.report.resolve()}")


if __name__ == "__main__":
    main()
