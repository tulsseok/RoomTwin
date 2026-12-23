"""Path bootstrap of a skill folder: the harness package + the src/ folder of this repository (harness/runner/base.py)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]          # the repository root (parent of harness/)


def setup():
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from harness.runner import base
    src = str(base.base_src())
    if src not in sys.path:
        sys.path.insert(0, src)
    return base
