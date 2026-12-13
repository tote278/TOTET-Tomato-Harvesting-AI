"""Read-only integrity inventory of namespaces that this experiment must preserve."""
import argparse
from pathlib import Path
from core import read, sha, write

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['before', 'after'])
    args = parser.parse_args()
    baseline = HERE / 'evidence/protected_before.json'
    if args.mode == 'before':
        if baseline.exists():
            raise FileExistsError(baseline)
        paths = []
        for name in ['laboro_little', 'datasets/cherry_tomato', 'harvest_ai/v4', 'harvest_ai/v41', 'hailo_export', 'scripts', 'tests', 'runs/detect/cherry_yolo11n']:
            paths += [p for p in (ROOT/name).rglob('*') if p.is_file() and '__pycache__' not in p.parts]
        paths += [ROOT / p for p in ['AGENTS.md', 'CHECKPOINT.md', 'train.ps1', 'README.md']]
        write(baseline, {p.relative_to(ROOT).as_posix(): sha(p) for p in paths})
        (HERE/'evidence/CHECKPOINT.before.md').write_bytes((ROOT/'CHECKPOINT.md').read_bytes())
        print('Protected files:', len(paths), flush=True)
    else:
        original = read(baseline)
        changes = [p for p, digest in original.items() if p != 'CHECKPOINT.md' and (not (ROOT/p).is_file() or sha(ROOT/p) != digest)]
        history = (ROOT/'CHECKPOINT.md').read_bytes().endswith((HERE/'evidence/CHECKPOINT.before.md').read_bytes())
        write(HERE/'evidence/protected_after.json', {'status': 'PASS' if not changes and history else 'FAIL', 'files': len(original), 'changed': changes, 'checkpoint_history_preserved': history})
        assert not changes and history
        print('PASS: protected bytes and checkpoint history')


if __name__ == '__main__':
    main()
