"""sitecustomize.py - IPv4-first name resolution for the pipeline's Python processes (0 model calls).

Why: on some machines DNS returns IPv6 addresses first and every IPv6 connect times out, which adds tens of seconds to each
download or API call. The machine is not touched (no root, IPv6 stays on system-wide): only the ORDER of socket.getaddrinfo
results changes, AF_INET first (a stable sort; IPv6 addresses are still tried after them, so a host with IPv6 only still
resolves).

On: $LR_PREFER_IPV4=1. Off / unset: this file does nothing. It is found because the pipeline's processes have <repo>/src on
PYTHONPATH and Python imports the first `sitecustomize` on sys.path at start-up. A `python -I` child (isolated mode) does not
load it. Any other sitecustomize further down sys.path (e.g. the distribution's) is loaded after this one, so it is not lost.
"""
import os
import sys


def _prefer_ipv4() -> None:
    import socket

    if getattr(socket.getaddrinfo, "_lr_ipv4_first", False):
        return
    orig = socket.getaddrinfo

    def getaddrinfo(*args, **kwargs):
        res = orig(*args, **kwargs)
        return sorted(res, key=lambda r: 0 if r[0] == socket.AF_INET else 1)

    getaddrinfo._lr_ipv4_first = True
    socket.getaddrinfo = getaddrinfo


def _chain() -> None:
    """Load the next sitecustomize on sys.path (the one this file shadows), if any."""
    import importlib.machinery
    import importlib.util

    here = os.path.dirname(os.path.abspath(__file__))
    rest = [p for p in sys.path if p and os.path.abspath(p) != here]
    spec = importlib.machinery.PathFinder.find_spec("sitecustomize", rest)
    if spec is None or not spec.origin or os.path.abspath(spec.origin) == os.path.abspath(__file__):
        return
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except Exception:   # noqa: BLE001 - as site.py: a failing sitecustomize never stops the interpreter
        pass


if os.environ.get("LR_PREFER_IPV4", "").strip() not in ("", "0"):
    _prefer_ipv4()
_chain()
