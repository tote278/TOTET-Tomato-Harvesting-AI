"""Validate one canonical annotation or an array of annotations."""
import argparse
import json
from pathlib import Path

from annotation_schema import validate_annotation


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotation_json", type=Path)
    args = parser.parse_args(argv)
    value = json.loads(args.annotation_json.read_text(encoding="utf-8"))
    records = value if isinstance(value, list) else [value]
    if not records:
        parser.error("annotation file contains no records")
    for index, record in enumerate(records):
        try:
            validate_annotation(record)
        except Exception as exc:
            parser.error(f"record[{index}]: {exc}")
    print(f"PASS: {len(records)} canonical record(s) satisfy schema and evidence constraints")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
