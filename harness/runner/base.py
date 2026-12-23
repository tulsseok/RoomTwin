"""harness/runner/base.py - where the harness finds the rest of the repository, its settings and its memory scopes.

One tree: src/ (litereality_agent), tests/twin/parts/_checks.py and tools/ sit beside harness/ in this repository.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

BASE_SNAPSHOT = Path(__file__).resolve().parents[2]              # the repository root
MUJOCO_PYTHON = os.environ.get("ROOMTWIN_MUJOCO_PY", "")         # the python with MuJoCo 4 that runs the harness (config.env)
_scope = {}


def base_src():
    """-> <repository>/src (the litereality_agent package the skills import)."""
    return BASE_SNAPSHOT / "src"


def setting(env, *names, default=None, need=False):
    """First non-empty value of the keys `names`: each key is looked up in the run's settings (env), then in the process
    environment (config.env is exported there by the launcher). need=True: nothing set is an error that names the key."""
    for n in names:
        v = (env or {}).get(n) or os.environ.get(n)
        if v:
            return v
    if need:
        raise RuntimeError(f"{names[-1]} is not set: fill it in config.env")
    return default


def scope_cmd(mem):
    """Command prefix that puts a child into its own memory scope, [] (plain call, one warning) where `systemd-run --user`
    does not work (containers, no user bus)."""
    if "ok" not in _scope:
        try:
            _scope["ok"] = subprocess.run(["systemd-run", "--user", "--scope", "-q", "--", "true"], stdout=subprocess.DEVNULL,
                                          stderr=subprocess.DEVNULL, timeout=20).returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            _scope["ok"] = False
        if not _scope["ok"]:
            print("WARNING: systemd-run --user does not work here: children run without a memory limit", file=sys.stderr, flush=True)
    return ["systemd-run", "--user", "--scope", "-q", "-p", f"MemoryMax={mem}", "-p", "MemorySwapMax=0", "--"] if _scope["ok"] else []
