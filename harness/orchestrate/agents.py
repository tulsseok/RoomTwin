"""harness/orchestrate/agents.py - the REAL role agents of the harness.

Replaces the scripted stand-in's choices file: each role is one Codex call that reads the role's prompt file
(<run>/prompts/<role>.md, copied from harness/orchestrate/roles/), the room state the harness hands it, the shared
memory, and pictures (photos, plan map, walk pair sheets, top-down render), and answers with CLOSED choices in JSON.
Code checks every answer (check functions in loop.py) and computes every number; an answer that fails its check is
sent back once with the reasons, then refused.

One Codex call owner: seed_edit/codex_call.py of the litereality_agent package (loaded by path, stdlib
only). Model / effort / Codex home come from the run's settings file (HARNESS_AGENT_MODEL, HARNESS_AGENT_EFFORT,
HARNESS_CODEX_HOME, else ROOMTWIN_CODEX_HOME; both empty = the user's own ~/.codex login); API keys are removed from the
child by the owner, so the calls run on the Codex login. Never substituted: a refusal /
limit / auth failure raises and the run stops (resume = the same launch command).

Every call: record dir <room>/evidence/agent_calls/<role>/<tag>/ (prompt, events, answer.json), one row in
evidence/cost.jsonl (tokens, wall), counted in <run>/logs/agent_calls.json. A finished call is never asked twice
(answer.json is reused on resume). HARNESS_AGENT_CALLS_MAX stops the run before the call that would pass it.
Mock (0 calls, tests): HARNESS_AGENT_MOCK=<dir> -> the answer is read from <dir>/<role>__<tag>.json; a missing file
raises MockMissing (nothing is invented).
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import threading
import time
from pathlib import Path

from harness.runner import base

ROLES = ("planner", "builder", "physics_tester", "photo_checker", "group_builder",   # group_builder: arms unit / single
         "material_reader")                                                           # shell material class (S11 pbr)
ROLE_DIR = Path(__file__).resolve().parent / "roles"
MARK = "role agent choice (Codex), checked by code"
_LOCK = threading.Lock()


class AgentRefused(RuntimeError):
    pass


class MockMissing(RuntimeError):
    pass


class BudgetStop(RuntimeError):
    pass


def _owner():
    src = base.base_src()
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))        # the owner imports litereality_agent...codex.limit_stop on a failed call
    p = src / "litereality_agent" / "pipeline" / "scene_init" / "ingest" / "seed_edit" / "codex_call.py"
    spec = importlib.util.spec_from_file_location("harness_codex_call_owner", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def install_prompts(run_dir, update=False):
    """Copy the role files into <run>/prompts (write-once; a different existing file is refused). update=True (the
    settings key HARNESS_PROMPT_UPDATE=on of a resume whose code fix changed a role file): the old file is kept as
    <role>.md.replaced_<md5 8> and the change is listed in PROMPTS.md5.json "replaced" (reader: the run report)."""
    import hashlib
    out = Path(run_dir) / "prompts"
    out.mkdir(exist_ok=True)
    f = out / "PROMPTS.md5.json"
    hist = (json.loads(f.read_text()).get("replaced") or []) if f.exists() else []
    doc = {}
    for r in ROLES:
        src = (ROLE_DIR / f"{r}.md").read_bytes()
        dst = out / f"{r}.md"
        if dst.exists() and dst.read_bytes() != src:
            if not update:
                raise RuntimeError(f"{dst} differs from harness/orchestrate/roles/{r}.md: a run keeps the prompts it started with")
            old = hashlib.md5(dst.read_bytes()).hexdigest()
            dst.rename(out / f"{r}.md.replaced_{old[:8]}")
            hist.append({"role": r, "old_md5": old, "new_md5": hashlib.md5(src).hexdigest(), "time": time.strftime("%Y-%m-%d %H:%M:%S")})
        dst.write_bytes(src)
        doc[r] = hashlib.md5(src).hexdigest()
    if hist:
        doc["replaced"] = hist
    f.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    return doc


class Agents:
    def __init__(self, run_dir, env, cost_row=None, log=print):
        self.run = Path(run_dir)
        self.room = self.run / "room"
        self.env = env
        self.model = env["HARNESS_AGENT_MODEL"]
        self.effort = env["HARNESS_AGENT_EFFORT"]
        self.label = f"codex {self.model} {self.effort}"
        self.max_calls = int(env.get("HARNESS_AGENT_CALLS_MAX", "150"))
        self.timeout = float(env.get("HARNESS_AGENT_TIMEOUT_S", "900"))
        self.mock = env.get("HARNESS_AGENT_MOCK") or os.environ.get("HARNESS_AGENT_MOCK") or None
        self.cost_row, self.log = cost_row, log
        self.count_file = self.run / "logs" / "agent_calls.json"
        self._cc = None

    # ---------------------------------------------------------------- counting
    def counts(self):
        if self.count_file.exists():
            return json.loads(self.count_file.read_text())
        return {"model": self.label, "wallet": "Codex subscription", "total": 0, "mock": 0, "by_role": {}, "tokens_in": 0, "tokens_out": 0, "seconds": 0.0}

    def _count(self, role, rec, n=1):
        with _LOCK:
            c = self.counts()
            if rec.get("mock"):
                c["mock"] += n
            else:
                c["total"] += n
                c["by_role"][role] = c["by_role"].get(role, 0) + n
                u = rec.get("usage") or {}
                c["tokens_in"] += int(u.get("input_tokens", 0) or 0)
                c["tokens_out"] += int(u.get("output_tokens", 0) or 0)
                c["seconds"] = round(c["seconds"] + float(rec.get("seconds", 0.0)), 1)
            self.count_file.parent.mkdir(parents=True, exist_ok=True)
            self.count_file.write_text(json.dumps(c, indent=1, sort_keys=True) + "\n")

    def add_external(self, role, n, seconds, usage=None):
        """Calls made by a tool the harness started (the visual judge) are counted in the same file."""
        self._count(role, {"usage": usage or {}, "seconds": seconds}, n)

    # ---------------------------------------------------------------- one call
    def _call(self, role, text, images, rdir, prefix, cwd=None, sandbox="read-only", timeout=None):
        if self.mock:
            f = Path(self.mock) / f"{role}__{rdir.name}.json"
            if not f.exists():
                raise MockMissing(f"mock answer missing: {f}")
            (rdir / f"{prefix}prompt.txt").write_text(text)
            rec = {"mock": True, "seconds": 0.0, "usage": None, "model": "mock"}
            self._count(role, rec)
            return json.loads(f.read_text()), rec
        if self.counts()["total"] + 1 > self.max_calls:
            raise BudgetStop(f"HARNESS_AGENT_CALLS_MAX={self.max_calls} reached before {role}/{rdir.name}")
        if self._cc is None:
            os.environ["LR_CODEX_MODEL"] = self.model
            os.environ["LR_CODEX_EFFORT"] = self.effort
            os.environ["LR_CODEX_HOME"] = base.setting(self.env, "HARNESS_CODEX_HOME", "ROOMTWIN_CODEX_HOME", default="")
            self._cc = _owner()
        cc = self._cc
        rec = cc.run(text, images, role=f"harness_{role}", cwd=cwd or rdir, timeout=timeout or self.timeout, record_dir=rdir, prefix=prefix, sandbox=sandbox)
        self._count(role, rec)
        try:
            return cc.extract_json(rec["text"]), rec
        except ValueError:
            return None, rec

    def ask(self, role, tag, body, images=(), check=None, cwd=None, sandbox="read-only", timeout=None, before_check=None):
        """-> the checked answer (dict). check(answer) -> list of reasons (empty = accepted).
        A WRITING session (the builder) gets its own working folder cwd and a Codex sandbox mode; its
        timeout may differ from the reading roles (settings HARNESS_BUILDER_TIMEOUT_S). before_check(answer) runs
        before check (the mock path writes a program the answer carries inline, as the real agent writes it to disk)."""
        if role not in ROLES:
            raise ValueError(role)
        rdir = self.room / "evidence" / "agent_calls" / role / tag
        rdir.mkdir(parents=True, exist_ok=True)
        done = rdir / "answer.json"
        if done.exists():
            return json.loads(done.read_text())["answer"]
        head = (self.run / "prompts" / f"{role}.md").read_text()
        images = [str(p) for p in images if p]
        text = head + "\n\n# INPUT OF THIS CALL\n" + body
        why, ans, tries = [], None, []
        for k in range(2):                                    # one repair try [arbitrary: one retry]
            t0 = time.time()
            prompt = text if not why else (text + "\n\n# YOUR EARLIER ANSWER WAS REFUSED BY THE CODE CHECK\n" + json.dumps(ans, ensure_ascii=False)[:6000]
                                           + "\nReasons:\n- " + "\n- ".join(why) + "\nAnswer again, the whole JSON, with these fixed.")
            ans, rec = self._call(role, prompt, images, rdir, f"try{k + 1}_", cwd=cwd, sandbox=sandbox, timeout=timeout)
            if ans is not None and before_check:
                before_check(ans)
            if self.cost_row:
                u = rec.get("usage") or {}
                self.cost_row(role, f"{tag} try {k + 1}", time.time() - t0, self.label if not rec.get("mock") else "mock (0 calls)",
                              int(u.get("input_tokens", 0) or 0), int(u.get("output_tokens", 0) or 0), int(u.get("cached_input_tokens", 0) or 0))
            why = ["no JSON object in the answer"] if ans is None else (check(ans) if check else [])
            tries.append({"try": k + 1, "seconds": rec.get("seconds"), "refused": why})
            if not why:
                done.write_text(json.dumps({"role": role, "tag": tag, "model": self.label if not rec.get("mock") else "mock", "images": images,
                                            "tries": tries, "answer": ans}, indent=1, ensure_ascii=False) + "\n")
                return ans
            self.log(f"  {role}/{tag} try {k + 1} refused: {why[:3]}")
            if self.mock:
                break
        (rdir / "refused.json").write_text(json.dumps({"tries": tries, "last_answer": ans}, indent=1, ensure_ascii=False) + "\n")
        raise AgentRefused(f"{role}/{tag}: " + "; ".join(why[:4]))
