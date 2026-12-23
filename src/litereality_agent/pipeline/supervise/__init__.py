"""Pipeline supervisor (RoomTwin addition to LiteReality-Agent): one supervising step that observes EVERY stage and sends each
issue back to the stage that owns it, without stacking extra repair steps on top of the existing ones.

ONE switch, $LR_SUPERVISOR=1, read only through on() below (the generation completeness gate and the author self critic,
which the review replaces, check the same on()). Unset / "0": the runner and stages never import observe / review /
orchestrate, STAGES is the same tuple, every output byte-identical.

  ledger.py      scene ledger: issue rows + facts, per-object EXIT rows (write_exit), requests of other stages
                 (append_request / pending_requests), boundary rows, time rows, re-entry rows.
  route.py       code router: issue type x the object's builder -> owner stage + op or not_executable_here; re-roll rule.
  observe.py     boundary observer: box stage (outside the runner) at ingest start, exit-row completeness of ingest /
                 reconstruct / seed (replaces the file-exists is_complete bodies), facts, author box diff (record only),
                 wall time per stage.
  review.py      the stage "supervise" between seed and author: frame set F covering every object, the review renderer
                 (render_vs_capture, EEVEE), ONE vision call with prompt.py, issues -> ledger -> route -> orchestrate.
  prompt.py      the supervisor prompt text (one text).
  orchestrate.py re-entry of the owner for ONE object (once per object per run, only when a named input changed, no
                 identical re-roll); missing entries recorded as not_executable_here with the missing piece named.
  replay.py      0-call replay CLI over stored reviews and stored runs.
"""

import os

ENV = "LR_SUPERVISOR"


def on() -> bool:
    """$LR_SUPERVISOR: "1" on; unset / "" / "0" off; any other value raises (no silent typo)."""
    v = os.environ.get(ENV, "").strip()
    if v in ("", "0"):
        return False
    if v == "1":
        return True
    raise ValueError(f"${ENV}={v!r}: use 1 or 0")
