"""harness/runner/admit.py - the test runner: admission of a skill version.

admit(skill): (1) guard.verify - an edited answer / test / testlib file refuses the run, nothing is recorded;
(2) the lines of harness/tests/<skill>/TEST.md are read ("- line: <testlib id> | draws: <n>"; thresholds are the
library's, a TEST.md cannot loosen them); (3) parameters are drawn from the hidden seed harness/answers/<skill>/seed;
(4) the test-side measuring code harness/tests/<skill>/measure.py : measure(line_id, params, skill_dir) -> measured
quantities runs the skill's product (it lives in the guarded tree, the builder cannot edit it); (5) each draw is
judged by the library line; (6) an admission record {admission_id, skill, version_md5, test_ids, pass, residuals,
date, test_author, pin, draws_sha} is written to <evidence>/admissions/<skill>/ - a FAIL is recorded as a FAIL and
never overwritten; (7) the builder gets builder_view(record) = pass / fail + residuals, never parameters or answers.
Tries: after MAX_TRIES failed versions of a skill the runner refuses more (then the seed version is used and the object
is marked estimated). Readers of the record: state write check (schema.check_refs, skill_used
admission_id), final report. 0 model calls; standard library only.
The hidden tests / answers are not part of the public repository: without them no skill has a PASS record and everything
is reported as "not admitted" (= marked estimated).
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import re
import time
from pathlib import Path

from harness.testlib import lines as TL

from . import guard

MAX_TRIES = 3            # [arbitrary] stop condition
LINE_RE = re.compile(r"^- line: (\S+) \| draws: (\d+)\s*$")


class AdmissionRefused(RuntimeError):
    pass


def skill_md5(skill_dir):
    h = hashlib.md5()
    files = sorted(p for p in Path(skill_dir).rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    if not files:
        raise AdmissionRefused(f"skill folder {skill_dir} is empty or missing")
    for f in files:
        h.update(f.relative_to(skill_dir).as_posix().encode() + b"\0" + f.read_bytes() + b"\0")
    return h.hexdigest()


def read_test(test_md):
    """TEST.md -> [(line id, draws)]. A line id outside the library or a file with no line is refused."""
    out = []
    for ln in Path(test_md).read_text(encoding="utf-8").splitlines():
        m = LINE_RE.match(ln)
        if m:
            if m.group(1) not in TL.LINES:
                raise AdmissionRefused(f"{test_md}: '{m.group(1)}' is not a line of harness/testlib")
            if not 1 <= int(m.group(2)) <= 20:
                raise AdmissionRefused(f"{test_md}: draws must be 1..20")
            out.append((m.group(1), int(m.group(2))))
        elif ln.startswith("- line:"):
            raise AdmissionRefused(f"{test_md}: malformed line '{ln}'")
    if not out:
        raise AdmissionRefused(f"{test_md}: no test line")
    return out


def _records(evidence_dir, skill):
    d = Path(evidence_dir) / "admissions" / skill
    return [json.loads(f.read_text()) for f in sorted(d.glob("*.json"))] if d.is_dir() else []


def builder_view(record):
    """What the builder is given: pass / fail + residuals. No parameters, no answers, no seed."""
    return {"admission_id": record["admission_id"], "pass": record["pass"],
            "residuals": [{k: r[k] for k in ("test_id", "residual", "threshold", "pass")} for r in record["residuals"]]}


def admit(skill, evidence_dir, harness_root=guard.HARNESS, pin=None, test_author="maintainer", now=None):
    root = Path(harness_root)
    pin = guard.verify(root, pin)                                    # (1) raises GuardError
    skill_dir, tdir = root / "skills" / skill, root / "tests" / skill
    tests = read_test(tdir / "TEST.md")
    seed = (root / "answers" / skill / "seed").read_text(encoding="utf-8").strip()
    if not seed:
        raise AdmissionRefused(f"answers/{skill}/seed is empty")
    version = skill_md5(skill_dir)
    old = _records(evidence_dir, skill)
    if any(r["version_md5"] == version for r in old):
        raise AdmissionRefused(f"version {version[:8]} of {skill} already has an admission record "
                               f"(a FAIL stays a FAIL; a new try needs a new version)")
    if sum(1 for r in old if not r["pass"]) >= MAX_TRIES:
        raise AdmissionRefused(f"{skill}: {MAX_TRIES} failed versions - no more tries; use the seed version and mark "
                               f"the object estimated")
    spec = importlib.util.spec_from_file_location(f"_measure_{skill}", tdir / "measure.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    residuals, draws = [], []
    for line_id, n in tests:
        line = TL.LINES[line_id]
        for i in range(n):
            params = line.draw(TL.rng_for(seed, line_id, i))
            draws.append([line_id, i, params])
            try:
                measured = mod.measure(line_id, dict(params), skill_dir)
                j = line.judge(params, measured if isinstance(measured, dict) else {})
                err = None
            except Exception as e:                                   # a crashing skill is a FAIL of that line
                j, err = {"residual": math.inf, "threshold": line.threshold, "pass": False}, e.__class__.__name__
            row = {"test_id": f"{line_id}#{i}", "residual": j["residual"] if math.isfinite(j["residual"]) else "inf",
                   "threshold": j["threshold"], "pass": j["pass"]}
            if err:
                row["error"] = err
            residuals.append(row)
    rec = {"admission_id": f"{skill}-{version[:8]}-{len(old) + 1:02d}", "skill": skill, "version_md5": version,
           "test_ids": [r["test_id"] for r in residuals], "pass": all(r["pass"] for r in residuals),
           "residuals": residuals, "date": now or time.strftime("%Y-%m-%dT%H:%M:%S"), "test_author": test_author,
           "pin": pin, "draws_sha": hashlib.sha256(json.dumps(draws, sort_keys=True).encode()).hexdigest()}
    out = Path(evidence_dir) / "admissions" / skill / f"{rec['admission_id']}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "x", encoding="utf-8") as f:                      # "x": never overwrite a record
        f.write(json.dumps(rec, sort_keys=True, indent=1) + "\n")
    guard.verify(root, pin)                                          # the run itself must not have touched the answers
    return rec
