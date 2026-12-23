"""Shared Codex CLI call: ONE owner for every text / vision model call of the seed, stage-1 and layout steps.

Calls run through `codex exec` on the user's Codex login (ChatGPT subscription); only image generation uses the OpenAI API.

Owned here (nothing else decides these for the call sites):
  provider(role)     LR_<ROLE>_PROVIDER > LR_AGENT_PROVIDER > "claude" (same order as agent/providers/base.py
                     provider_name). Values: claude | codex.
  model_effort(grp)  group "default": LR_CODEX_MODEL / LR_CODEX_EFFORT; group "layout" (layout agent + merge review):
                     LR_CODEX_LAYOUT_MODEL / LR_CODEX_LAYOUT_EFFORT, each falling back to the default group. Model unset ->
                     no `-m` (Codex's own config default, recorded as "(codex default)"), as agent/providers/codex.py does;
                     effort unset -> "high" (= codex.py _effort). COST-RELEVANT.
  codex_env()        the child env: OPENAI_API_KEY / CODEX_API_KEY always removed (the pipeline exports OPENAI_API_KEY for the
                     image API; with it in the env Codex could bill the API instead of the login). CODEX_HOME: an INHERITED
                     $CODEX_HOME is dropped for the same reason (it may point at an API-key login); only $LR_CODEX_HOME becomes
                     the child's CODEX_HOME. Unset or empty -> ~/.codex = the user's own login. Same rule for every Codex child
                     (this module's calls, CodexHarness sessions, their MCP children). `codex` is whatever PATH resolves to.
                     Secrets are never printed / recorded.
  run()              one `codex exec --json --ephemeral` call: prompt on stdin (`-i <FILE>...` takes several values),
                     images attached with `-i`, read-only sandbox by default, timeout -> the whole process group is killed,
                     rc != 0 / empty answer / timeout -> raise (callers keep their own failure semantics and print the error).
                     Usage = the last turn.completed `usage` (tokens; Codex reports no USD) -> telemetry.model_usage row under
                     LR_USAGE_LOG=1.
  extract_json()     the JSON object of a reply.

Stdlib only: models/object_generation/articulated-glb-agent/.../completeness_check.py loads this file by path.
Known difference from the Claude calls: `codex exec` has no tool switch-off, so a read-only Codex call may still run read-only
shell commands (none run on a host whose bwrap sandbox cannot start, see providers/codex.py author_sandbox_args); the
AGENTS.md of the Codex home in use is part of every Codex prompt and cannot be switched off per call. To keep personal global
Codex instructions out of the pipeline's prompts, point $LR_CODEX_HOME at a separate Codex home without an AGENTS.md.
"""
from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import tempfile
import time
from pathlib import Path

PROVIDERS = ("claude", "codex")
GROUPS = {"default": ("LR_CODEX_MODEL", "LR_CODEX_EFFORT"),
          "layout": ("LR_CODEX_LAYOUT_MODEL", "LR_CODEX_LAYOUT_EFFORT")}
DEFAULT_EFFORT = "high"            # = agent/providers/codex.py _effort default
DEFAULT_TIMEOUT_S = 900            # = seed_edit/ask.py claude_vision timeout; env LR_CODEX_CALL_TIMEOUT
SANDBOXES = ("read-only", "workspace-write", "danger-full-access")   # danger-full-access = layout/agent_loop
# run_physics_agent only (a writing session on a host whose Codex sandbox cannot start; providers/codex.author_sandbox rule)


class CodexCallError(RuntimeError):
    pass


class CodexTimeout(CodexCallError):
    """The call hit its wall cap (callers that map a timeout to their own answer catch this one)."""


def _env(name: str) -> str:
    v = (os.environ.get(name) or "").strip()
    return "" if v.startswith("$") else v   # an unexpanded models.env `${VAR:-$OTHER}` default = unset (as settings.py)


def provider(role: str) -> str:
    """claude | codex for one call site. LR_<ROLE>_PROVIDER > LR_AGENT_PROVIDER > claude; anything else raises."""
    for name in (f"LR_{role.upper()}_PROVIDER", "LR_AGENT_PROVIDER"):
        v = _env(name).lower()
        if v:
            if v not in PROVIDERS:
                raise ValueError(f"${name}={v!r} not in {PROVIDERS}")
            return v
    return "claude"


def model_effort(group: str = "default") -> tuple[str | None, str]:
    if group not in GROUPS:
        raise ValueError(f"unknown codex model group {group!r} (expected one of {tuple(GROUPS)})")
    m_var, e_var = GROUPS[group]
    model = _env(m_var) or _env("LR_CODEX_MODEL")
    effort = _env(e_var) or _env("LR_CODEX_EFFORT") or DEFAULT_EFFORT
    return (model or None), effort


def _which(name: str, path: str) -> str | None:
    """PATH lookup without shutil (tests replace shutil's lookup with a one-argument fake)."""
    for d in path.split(os.pathsep):
        f = os.path.join(d or ".", name)
        if os.path.isfile(f) and os.access(f, os.X_OK):
            return f
    return None


CODEX_HOME_ENV = "LR_CODEX_HOME"   # the only way a Codex child gets a CODEX_HOME (see codex_env)


def codex_home() -> str | None:
    """The CODEX_HOME every Codex child uses = $LR_CODEX_HOME, else None (= ~/.codex, the user's own login). An inherited
    $CODEX_HOME is never used: a stray export must not switch the login (and the billing)."""
    return _env(CODEX_HOME_ENV) or None


def codex_env() -> dict:
    """The env of a Codex child. The API keys are always removed here. CODEX_HOME: inherited value dropped, $LR_CODEX_HOME (if
    set) put in (codex_home). PATH is unchanged, so a `codex` stub placed first on PATH (0-call tests) is what runs.
    No `codex` on PATH -> CodexCallError."""
    drop = ("OPENAI_API_KEY", "CODEX_API_KEY", "CODEX_HOME")
    env = {k: v for k, v in os.environ.items() if k not in drop}
    if codex_home():
        env["CODEX_HOME"] = codex_home()
    if _which("codex", env.get("PATH", "")) is None:
        raise CodexCallError("no `codex` on PATH: install the Codex CLI and log in with `codex login`")
    return env


def build_cmd(*, cwd: Path, last_message: Path, model: str | None, effort: str, images=(), sandbox: str = "read-only",
              schema: Path | None = None, add_dirs=()) -> list[str]:
    if sandbox not in SANDBOXES:
        raise ValueError(f"sandbox {sandbox!r} not in {SANDBOXES}")
    cmd = ["codex", "exec", "--json", "--skip-git-repo-check", "--ephemeral", "--sandbox", sandbox,
           "-c", 'approval_policy="never"', "--cd", str(cwd), "-o", str(last_message)]
    if schema:
        cmd += ["--output-schema", str(schema)]
    if model:
        cmd += ["-m", model]
    cmd += ["-c", f"model_reasoning_effort={json.dumps(effort)}"]
    for d in add_dirs:
        cmd += ["--add-dir", str(d)]
    for p in images:
        cmd += ["-i", str(p)]
    return cmd   # prompt goes on stdin


def _events(path: Path) -> tuple[dict | None, str, list[str]]:
    usage, thread, errors = None, "", []
    for line in path.read_text(errors="replace").splitlines():
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(e, dict):
            continue
        if isinstance(e.get("usage"), dict):
            usage = e["usage"]
        if e.get("type") == "thread.started":
            thread = str(e.get("thread_id") or "")
        if e.get("type") in ("error", "turn.failed"):
            errors.append(json.dumps(e)[:600])
    return usage, thread, errors


def _usage_row(role: str, rec: dict) -> None:
    try:
        from litereality_agent import telemetry   # absent when loaded by path outside the package: no row
    except Exception:  # noqa: BLE001
        return
    telemetry.model_usage("codex_exec", role=role, model=rec["model"], effort=rec["effort"], usage=rec["usage"],
                          cost_usd=None, duration_ms=round(rec["seconds"] * 1000), n_images=rec["n_images"],
                          rc=rec["rc"], group=rec["group"])


def run(prompt: str, images=(), *, role: str, group: str = "default", cwd: Path | str | None = None,
        timeout: float | None = None, sandbox: str = "read-only", schema: dict | None = None,
        record_dir: Path | str | None = None, prefix: str = "codex_", system: str | None = None,
        add_dirs=()) -> dict:
    """One `codex exec` call. Returns {text, usage, seconds, rc, model, effort, group, role, n_images, thread_id, backend}.
    Raises CodexCallError on a missing codex, timeout, non-zero exit, error event with no answer, or an empty answer."""
    images = [Path(p) for p in images]
    for p in images:
        if not p.is_file():
            raise CodexCallError(f"image not found: {p}")
    model, effort = model_effort(group)
    timeout = float(timeout or _env("LR_CODEX_CALL_TIMEOUT") or DEFAULT_TIMEOUT_S)
    env = codex_env()
    text = prompt if not system else f"{system}\n\n{prompt}"
    if images:
        text = ("Attached images, in order: " + "; ".join(f"IMAGE {k + 1} = {p.name}" for k, p in enumerate(images))
                + ".\n\n" + text)
    tmp = None
    if record_dir is None:
        tmp = tempfile.TemporaryDirectory(prefix="codex_call_")
        rdir = Path(tmp.name)
    else:
        rdir = Path(record_dir)
        rdir.mkdir(parents=True, exist_ok=True)
    try:
        last = rdir / f"{prefix}last_message.txt"
        sp = None
        if schema is not None:
            sp = rdir / f"{prefix}schema.json"
            sp.write_text(json.dumps(schema, indent=1))
        work = Path(cwd) if cwd else rdir
        cmd = build_cmd(cwd=work, last_message=last, model=model, effort=effort, images=images, sandbox=sandbox,
                        schema=sp, add_dirs=add_dirs)
        (rdir / f"{prefix}cmd.json").write_text(json.dumps({"argv": cmd, "stdin": "prompt", "env": (
            "OPENAI_API_KEY/CODEX_API_KEY/inherited CODEX_HOME removed; CODEX_HOME="
            + ("$LR_CODEX_HOME" if codex_home() else "unset (~/.codex)"))}, indent=1))
        (rdir / f"{prefix}prompt.txt").write_text(text)
        t0 = time.time()
        rc: int | str
        with open(rdir / f"{prefix}events.jsonl", "wb") as fo, open(rdir / f"{prefix}stderr.txt", "wb") as fe:
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=fo, stderr=fe, env=env, cwd=str(work),
                                    start_new_session=True)
            try:
                proc.communicate(text.encode(), timeout=timeout)
                rc = proc.returncode
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)   # node wrapper + the codex binary it started
                except ProcessLookupError:
                    pass
                proc.wait()
                rc = "timeout"
        usage, thread, errors = _events(rdir / f"{prefix}events.jsonl")
        if rc != 0:   # a usage-limit failure ends the process (agent/providers/codex.py limit_stop)
            from litereality_agent.agent.providers.codex import limit_stop
            limit_stop("\n".join(errors) + "\n" + (rdir / f"{prefix}stderr.txt").read_text(errors="replace")[-4000:], role)
        answer = last.read_text(errors="replace") if last.exists() else ""
        rec = {"backend": "codex", "role": role, "group": group, "model": model or "(codex default)", "effort": effort,
               "n_images": len(images), "rc": rc, "seconds": round(time.time() - t0, 1), "usage": usage,
               "thread_id": thread, "text": answer}
        _usage_row(role, rec)
        err = None
        if rc == "timeout":
            err = f"codex timeout after {timeout:g}s"
        elif rc != 0:
            err = f"codex exit {rc}"
        elif not answer.strip():
            err = "empty final message"
        if err:
            tail = (rdir / f"{prefix}stderr.txt").read_text(errors="replace")[-1500:]
            detail = "; ".join(errors[-2:]) or tail
            if record_dir is not None:
                (rdir / f"{prefix}error.json").write_text(json.dumps({"error": err, "events": errors[-3:],
                                                                      "stderr_tail": tail}, indent=1))
            raise (CodexTimeout if rc == "timeout" else CodexCallError)(f"{role}: {err} ({detail.strip()[-600:]})")
        return rec
    finally:
        if tmp is not None:
            tmp.cleanup()


def extract_json(text: str) -> dict:
    """Whole text, else the last ```json fenced block, else the outermost {...}. Raises ValueError."""
    t = (text or "").strip()
    cands = [t] + re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", t, flags=re.S)[::-1]
    if "{" in t and "}" in t:
        cands.append(t[t.index("{"): t.rindex("}") + 1])
    for c in cands:
        try:
            obj = json.loads(c)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(obj, dict):
            return obj
    raise ValueError("no JSON object in the model output")


def run_json(prompt: str, images=(), **kw) -> tuple[dict, dict]:
    """run() + extract_json(). A reply with no JSON object raises ValueError (callers decide, as with Claude)."""
    rec = run(prompt, images, **kw)
    return extract_json(rec["text"]), rec
