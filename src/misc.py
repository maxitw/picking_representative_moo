import os
from pathlib import Path
def ensure_path(path: Path):
    target = path if path.suffix == '' else path.parent
    if not target.exists():
        target.mkdir(parents=True, exist_ok=True)
