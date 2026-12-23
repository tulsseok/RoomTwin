"""harness/orchestrate/track.py - which reader actually read which state field (check "every field read").

schema.READERS says who SHOULD read a field; this records who DID in one run. While a reader is active
(`with reading("S3"):`) store.load returns a recording view: every leaf fetched through [] / get / items / iteration
is logged as (schema path, reader). store.apply_patch and schema.check_state walk the whole document, so the
recording is switched off inside them. Result file: <room>/evidence/checks/field_reads.json (reader: checks.py).
0 model calls; standard library only. Nothing here changes a value.
"""
from __future__ import annotations

import contextlib
import functools
import json
from pathlib import Path

from harness.state import schema, store

_cur = {"reader": None, "log": {}}          # log: schema path -> {reader: count}
_orig = {}


def _mark(path):
    r = _cur["reader"]
    if r is not None:
        d = _cur["log"].setdefault(path, {})
        d[r] = d.get(r, 0) + 1


class TDict(dict):
    __slots__ = ("_p",)

    def _wrap(self, k, v):
        p = f"{self._p}.{k}" if self._p else str(k)
        if self._p.endswith(".physics"):
            p = f"{self._p}.*"
        if isinstance(v, dict):
            t = TDict(v); t._p = p
            return t
        if isinstance(v, list) and v and isinstance(v[0], dict):
            t = TList(v); t._p = p + "[]"
            return t
        _mark(p)
        return v

    def __getitem__(self, k):
        return self._wrap(k, dict.__getitem__(self, k))

    def get(self, k, default=None):
        return self._wrap(k, dict.__getitem__(self, k)) if dict.__contains__(self, k) else default

    def items(self):
        return [(k, self[k]) for k in dict.keys(self)]

    def values(self):
        return [self[k] for k in dict.keys(self)]


class TList(list):
    __slots__ = ("_p",)

    def _wrap(self, v):
        if isinstance(v, dict):
            t = TDict(v); t._p = self._p
            return t
        return v

    def __iter__(self):
        return (self._wrap(v) for v in list.__iter__(self))

    def __getitem__(self, i):
        v = list.__getitem__(self, i)
        return [self._wrap(x) for x in v] if isinstance(i, slice) else self._wrap(v)


def view(state):
    t = TDict(state); t._p = ""
    return t


def install():
    """Patch store.load / apply_patch / schema.check_state once (in this process only)."""
    if _orig:
        return
    _orig.update(load=store.load, apply=store.apply_patch, check=schema.check_state)

    def load(room_dir):
        s = _orig["load"](room_dir)
        return view(s) if _cur["reader"] is not None else s

    def _quiet(fn):
        @functools.wraps(fn)                     # schema.check_schema reads the reader's source through __wrapped__
        def inner(*a, **k):
            keep, _cur["reader"] = _cur["reader"], None
            try:
                return fn(*a, **k)
            finally:
                _cur["reader"] = keep
        return inner

    store.load = load
    store.apply_patch = _quiet(_orig["apply"])
    schema.check_state = _quiet(_orig["check"])


@contextlib.contextmanager
def reading(reader):
    keep, _cur["reader"] = _cur["reader"], reader
    try:
        yield
    finally:
        _cur["reader"] = keep


def state_for(room_dir, reader):
    """A recording view for code of this package (planner / builder / final_report stand-ins): reads are logged
    under `reader` whenever they happen."""
    return _RView(_orig.get("load", store.load)(room_dir), reader)


class _RView:
    """Small proxy: every access runs inside reading(reader)."""

    def __init__(self, state, reader):
        self._s, self._r = view(state), reader

    def __getitem__(self, k):
        with reading(self._r):
            return _hold(self._s[k], self._r)

    def get(self, k, default=None):
        with reading(self._r):
            return _hold(self._s.get(k, default), self._r)


def _hold(v, reader):
    if isinstance(v, TDict):
        return _RDict(v, reader)
    if isinstance(v, TList):
        return [_hold(x, reader) for x in v]
    return v


class _RDict:
    def __init__(self, d, reader):
        self._d, self._r = d, reader

    def __getitem__(self, k):
        with reading(self._r):
            return _hold(self._d[k], self._r)

    def get(self, k, default=None):
        with reading(self._r):
            return _hold(self._d.get(k, default), self._r)

    def __contains__(self, k):
        return dict.__contains__(self._d, k)

    def keys(self):
        return list(dict.keys(self._d))

    def items(self):
        return [(k, self[k]) for k in self.keys()]


def leaves_of(doc, node=None, prefix=""):
    """Schema paths of every leaf PRESENT in a state document."""
    node = schema.SCHEMA if node is None else node
    out = set()
    if isinstance(node, schema.L):
        return {prefix}
    if isinstance(node, list):
        for d in doc:
            out |= leaves_of(d, node[0], prefix + "[]")
        return out
    if "*" in node:
        for d in doc.values():
            out |= leaves_of(d, node["*"], prefix + ".*")
        return out
    for k, v in doc.items():
        if k in node:
            out |= leaves_of(v, node[k], f"{prefix}.{k}" if prefix else k)
    return out


def dump(room_dir, merge=True):
    p = Path(room_dir) / "evidence" / "checks" / "field_reads.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    log = json.loads(p.read_text()) if (merge and p.exists()) else {}
    for path, rs in _cur["log"].items():
        d = log.setdefault(path, {})
        for r, n in rs.items():
            d[r] = d.get(r, 0) + n
    _cur["log"].clear()
    p.write_text(json.dumps(log, indent=1, sort_keys=True) + "\n")
    return log
