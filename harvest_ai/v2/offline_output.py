"""Local QA artifact destinations; no alternate streams or dataset/model writes."""
from pathlib import Path, PureWindowsPath


def new_offline_output_path(value, *, v2_root):
    path = Path(value)
    windows = PureWindowsPath(str(path))
    if windows.drive.startswith('\\\\') or windows.drive and not windows.root:
        raise ValueError('Only local, non-device output paths are supported')
    for part in windows.parts:
        if part == windows.anchor:
            continue
        if (part in ('.', '..') or ':' in part or part.endswith(('.', ' '))
                or any(char in part for char in '<>"|?*') or PureWindowsPath(part).is_reserved()):
            raise ValueError('Unsafe output path: traversal, ADS, device or Windows alias')
    v2_root = Path(v2_root)
    root = v2_root.parents[1]
    protected = [v2_root/'pilot/real'] + [root/p for p in (
        'laboro_little', 'datasets', 'models', 'runs', 'hailo_export', 'web', 'agv',
        'harvest_ai/datasets', 'harvest_ai/models', 'harvest_ai/exports',
        'harvest_ai/reviews', 'harvest_ai/configs',
    )]
    resolved = path.resolve()
    if any(resolved.is_relative_to(p.resolve()) for p in protected):
        raise ValueError('Offline QA output forbidden in real pilot/data/model/application paths')
    return path.absolute()
