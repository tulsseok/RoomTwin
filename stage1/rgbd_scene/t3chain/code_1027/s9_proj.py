"""Shared values of the box -> photo projection: photo size W, H (the caller sets the scan's own size) and the near plane
NEAR = 0.05 m [arbitrary] at which boxes are clipped before projection."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t3common as T  # noqa: E402, F401  (read as J.T)

W, H = 1920, 1440
NEAR = 0.05
