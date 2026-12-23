"""harness/runner/guard.py - md5 guard on answers / tests / testlib + the roles' write scope.

Answers, thresholds and test code (harness/answers/ + harness/tests/) are outside the builder's writable tree; the runner
checks their md5 before every test. MANIFEST (json, sorted) = {root name: {relative path: md5}}; seal() writes it and
is allowed to the maintainer and the skill tester only; verify() raises GuardError naming every edited,
missing or added file - a refused test run writes no admission record.
The MANIFEST itself sits in harness/answers/. Its md5 is the "pin": the launcher passes the pin recorded at seal time
(settings key HARNESS_ANSWERS_PIN) and verify(pin=...) refuses a MANIFEST that was re-sealed since; every admission
record stores the pin it ran under. What this file does NOT do: stop a process from writing those folders - the
OS-level write scope of the builder's sandbox is set where the builder is started; check_write_scope() is
the harness-side check of a role's reported file list. 0 model calls; standard library only.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

HARNESS = Path(__file__).resolve().parents[1]
GUARDED = ("answers", "tests", "testlib")           # folder names under the harness root
SEAL_ROLES = ("maintainer", "user", "skill_tester")
# role -> harness / room sub-trees it may write (everything else = cannot touch)
ROLE_WRITES = {
    "builder": ("room/source", "harness/skills", "harness/needs"),
    "physics": ("room/evidence/tests", "room/evidence/admissions"),
    "checker": ("room/evidence/photo",),
    "skill_tester": ("harness/tests", "harness/answers"),
    "planner": (),
}


class GuardError(RuntimeError):
    pass


def _md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def _files(root):
    root = Path(root)
    if not root.is_dir():
        return {}
    return {f.relative_to(root).as_posix(): _md5(f) for f in sorted(root.rglob("*"))
            if f.is_file() and "__pycache__" not in f.parts and f.name != "MANIFEST"
            and ".pytest_cache" not in f.parts}


def manifest_path(harness_root=HARNESS):
    return Path(harness_root) / "answers" / "MANIFEST"


def seal(role, harness_root=HARNESS):
    """Write the MANIFEST from the folders as they are now. Returns the pin (md5 of the MANIFEST)."""
    if role not in SEAL_ROLES:
        raise GuardError(f"role '{role}' may not seal answers / tests (only {SEAL_ROLES})")
    doc = {name: _files(Path(harness_root) / name) for name in GUARDED}
    mp = manifest_path(harness_root)
    mp.parent.mkdir(parents=True, exist_ok=True)
    mp.write_text(json.dumps(doc, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    return _md5(mp)


def verify(harness_root=HARNESS, pin=None):
    """Raise GuardError unless every guarded file equals the MANIFEST (and the MANIFEST equals the pin, when given).
    Returns the pin."""
    mp = manifest_path(harness_root)
    if not mp.is_file():
        raise GuardError(f"no MANIFEST at {mp}: answers / tests were never sealed")
    got_pin = _md5(mp)
    if pin is not None and pin != got_pin:
        raise GuardError(f"MANIFEST md5 {got_pin[:8]} != pin {pin[:8]}: the manifest was re-sealed after the run was set up")
    doc = json.loads(mp.read_text(encoding="utf-8"))
    bad = []
    for name in GUARDED:
        want, have = doc.get(name, {}), _files(Path(harness_root) / name)
        bad += [f"edited: {name}/{k}" for k in sorted(want) if k in have and have[k] != want[k]]
        bad += [f"missing: {name}/{k}" for k in sorted(want) if k not in have]
        bad += [f"added after seal: {name}/{k}" for k in sorted(have) if k not in want]
    if bad:
        raise GuardError("answers / tests changed since they were sealed - test run refused: " + "; ".join(bad))
    return got_pin


def check_write_scope(role, paths, harness_root=HARNESS, room_dir=None):
    """paths = files a role reports it wrote (absolute). Returns the list of paths outside the role's scope
    ([] = ok). The builder writing under harness/answers|tests|testlib or room/evidence is always listed."""
    roots = []
    for rel in ROLE_WRITES.get(role, ()):
        head, _, tail = rel.partition("/")
        base = Path(harness_root) if head == "harness" else (Path(room_dir) if room_dir else None)
        if base is not None:
            roots.append((base / tail).resolve())
    out = []
    for p in paths:
        rp = Path(p).resolve()
        if not any(rp == r or r in rp.parents for r in roots):
            out.append(str(p))
    return out
