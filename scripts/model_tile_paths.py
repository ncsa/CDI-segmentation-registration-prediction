"""Resolve the exported SPAGHETTI path lists without importing model libraries."""
import json
from pathlib import Path


def spaghetti_paths(root,split):
    if split not in ('train','validation','test'):raise ValueError('Unknown split')
    root=Path(root).resolve()
    if not (root.parent/'COMPLETE.json').exists() or (root.parent/'INCOMPLETE').exists():
        raise ValueError('Model layout export is incomplete')
    paths=json.loads((root/f'{split}_paths.json').read_text())
    return {key:[str(root/name) for name in paths[key]] for key in ('path_1','path_2')}
