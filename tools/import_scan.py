#!/usr/bin/env python3
"""import_scan.py - does a source tree hold every module its entry points import? (0 model calls)

Why: an import inside a function (lazy import) fails only when that line runs, hours into a run. "The module loads" does
not show it; this tool reads the code.

What it does, inside the python that will run the entry point (start it with `python -I`, so neither PYTHONPATH nor
the working directory can lend a module):
 1. static: every import statement (top level AND inside functions) of each entry file, followed through every file
    of the tree it reaches. A name must resolve to (a) a file inside --root [searched: the importing file's dir,
    --root, each --path], (b) a file under an --ext-path dir (code outside the tree; resolved, not followed), (c) the
    standard library / this interpreter's packages. Anything else = MISSING. A module that resolves under a --forbid
    dir = LEAK. sys.path.insert(0, X) is not evaluated: give the dirs with --path.
 2. import: every --module is imported and every --file is loaded (not as __main__), then every file of the tree reached
    in step 1 is loaded too, with only --root / --path / --ext-path added to sys.path.
Not a failure, but printed: imports inside try/except ImportError (optional), names in --allow (another program's
python, e.g. Blender's bpy), names found only in an --other-python (the code path of that python).

  python -I import_scan.py --root <tree> [--module harness.orchestrate.loop] [--file tools/visual_judge.py]
        [--tree harness] [--path tools] [--ext-path <dir>] [--forbid <dir>] [--allow bpy,mathutils] [--other-python <py>] [--no-import]
exit 0 = nothing missing; 1 = MISSING / LEAK / import error (each printed with file:line).
"""
from __future__ import annotations

import argparse
import ast
import importlib
import importlib.util
import subprocess
import sys
from pathlib import Path


def find_local(name: str, dirs: list[Path]):
    """-> (file of the longest module prefix found, True when the whole dotted name is a module / package) or (None, False)."""
    parts = name.split(".")
    for d in dirs:
        if not ((d / parts[0]).is_dir() or (d / f"{parts[0]}.py").is_file()):
            continue
        hit, whole = None, False
        for n in range(len(parts), 0, -1):
            b = d.joinpath(*parts[:n])
            f = b.with_suffix(".py") if b.with_suffix(".py").is_file() else (b / "__init__.py" if (b / "__init__.py").is_file() else (b if b.is_dir() else None))
            if f is not None:
                hit, whole = f, n == len(parts)
                break
        return hit, whole
    return None, False


def imports_of(path: Path):
    """-> [(lineno, module name, level, names, guarded)] for every import statement of the file."""
    tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"), filename=str(path))
    guarded: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Try):
            catches = set()
            for h in node.handlers:
                t = h.type
                for e in ([t] if not isinstance(t, ast.Tuple) else t.elts) if t is not None else [None]:
                    catches.add(getattr(e, "id", getattr(e, "attr", "bare")) if e is not None else "bare")
            if catches & {"ImportError", "ModuleNotFoundError", "Exception", "BaseException", "bare"}:
                for b in node.body:
                    for sub in ast.walk(b):
                        if isinstance(sub, (ast.Import, ast.ImportFrom)):
                            guarded.add(id(sub))
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                out.append((node.lineno, a.name, 0, [], id(node) in guarded))
        elif isinstance(node, ast.ImportFrom):
            out.append((node.lineno, node.module or "", node.level, [a.name for a in node.names], id(node) in guarded))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--module", action="append", default=[])
    ap.add_argument("--file", action="append", default=[])
    ap.add_argument("--tree", action="append", default=[], help="dir inside --root: every .py under it is read too (static only; "
                    "for files started by path: subprocess scripts, spec_from_file_location)")
    ap.add_argument("--tree-skip", default="tests", help="comma list of dir names left out of --tree (test code with its own sys.path set-up)")
    ap.add_argument("--path", action="append", default=[], help="dir inside --root that the code puts on sys.path (relative to --root)")
    ap.add_argument("--ext-path", action="append", default=[], help="code outside --root: resolved, not followed")
    ap.add_argument("--forbid", action="append", default=[], help="a module resolving under this dir is a LEAK (the interpreter's own prefix is exempt)")
    ap.add_argument("--allow", default="", help="comma list of top-level names of another program's python (reported, not a failure)")
    ap.add_argument("--other-python", action="append", default=[])
    ap.add_argument("--no-import", action="store_true")
    a = ap.parse_args()
    root = Path(a.root).resolve()
    paths = [root / p for p in a.path]
    ext = [Path(p).resolve() for p in a.ext_path]
    forbid = [Path(p).resolve() for p in a.forbid]
    allow = {x for x in a.allow.split(",") if x}
    prefixes = [Path(sys.prefix).resolve(), Path(sys.base_prefix).resolve()]
    for p in list(sys.path):                                   # nothing of the tree or the repo may be found by accident
        if p in ("", ".") or Path(p).resolve() == root:
            sys.path.remove(p)

    entries = []
    for m in a.module:
        f, whole = find_local(m, [root])
        if not (f and whole):
            print(f"MISSING entry module {m} under {root}")
            return 1
        entries.append(f)
    for f in a.file:
        p = root / f
        if not p.is_file():
            print(f"MISSING entry file {p}")
            return 1
        entries.append(p)

    seen: dict[Path, None] = {}
    queue = list(entries)
    missing, leaks, optional, allowed, other, extern = [], [], [], [], [], set()

    def ext_ok(top: str):
        if top in sys.stdlib_module_names or top in sys.builtin_module_names:
            return "std"
        try:
            spec = importlib.util.find_spec(top)
        except Exception:
            spec = None
        if spec is None:
            return None
        org = spec.origin if spec.origin and spec.origin not in ("built-in", "frozen") else (list(spec.submodule_search_locations or [None])[0])
        if org:
            o = Path(org).resolve()
            if any(fb in o.parents for fb in forbid) and not any(px in o.parents for px in prefixes):
                return f"LEAK {o}"
        return "pkg"

    skip = {"__pycache__"} | {x for x in a.tree_skip.split(",") if x}
    tree_files = [p for t in a.tree for p in sorted((root / t).rglob("*.py")) if not (skip & set(p.relative_to(root).parts))]
    seen_main = None
    while queue or tree_files:
        if not queue:                                           # entries done: now the files that are only started by path
            if seen_main is None:
                seen_main = list(seen)
            queue.append(tree_files.pop())
        f = queue.pop()
        if f in seen or f.suffix != ".py":
            continue
        seen[f] = None
        try:
            imps = imports_of(f)
        except SyntaxError as e:
            missing.append((f, e.lineno or 0, f"SYNTAX {e.msg}"))
            continue
        for ln, mod, level, names, guard in imps:
            where = f"{f.relative_to(root)}:{ln}"
            if level:                                           # relative import: against the file's package
                base = f.parent
                for _ in range(level - 1):
                    base = base.parent
                cands = [mod] if mod else []
                cands += [f"{mod}.{n}" if mod else n for n in names]
                found_any = False
                for c in cands:
                    hit, whole = find_local(c, [base])
                    if hit is not None and hit.is_file():
                        queue.append(hit)
                        found_any = found_any or whole or c != mod
                if mod and not find_local(mod, [base])[1]:
                    (optional if guard else missing).append((f, ln, f"relative .{mod} ({where})"))
                elif not mod and not found_any and names:
                    pass                                        # from . import name defined in __init__
                continue
            top = mod.split(".")[0]
            dirs = [f.parent, root] + paths
            hit, whole = find_local(mod, dirs)
            if hit is not None:
                if not whole:
                    (optional if guard else missing).append((f, ln, f"{mod}: only {hit.relative_to(root)} exists in the tree ({where})"))
                elif hit.is_file():
                    queue.append(hit)
                for n in names:                                 # from pkg import submodule
                    h2, w2 = find_local(f"{mod}.{n}", dirs)
                    if h2 is not None and w2 and h2.is_file():
                        queue.append(h2)
                continue
            if find_local(mod, ext)[0] is not None:
                extern.add(f"{top} (ext-path)")
                continue
            r = ext_ok(top)
            if r in ("std", "pkg"):
                if r == "pkg":
                    extern.add(top)
                continue
            if r and r.startswith("LEAK"):
                leaks.append((f, ln, f"{mod} -> {r[5:]} ({where})"))
                continue
            if top in allow:
                allowed.append((f, ln, f"{mod} ({where})"))
                continue
            if guard:
                optional.append((f, ln, f"{mod} ({where})"))
                continue
            got = None
            for op in a.other_python:
                q = subprocess.run([op, "-I", "-c", f"import importlib.util,sys; sys.exit(0 if importlib.util.find_spec({top!r}) else 3)"],
                                   capture_output=True, text=True)
                if q.returncode == 0:
                    got = op
                    break
            (other if got else missing).append((f, ln, f"{mod} ({where})" + (f" found in {got}" if got else "")))

    seen_main = list(seen) if seen_main is None else seen_main
    print(f"SCAN python {sys.executable} root {root}: {len(entries)} entry file(s), {len(seen_main)} tree files reached by import"
          + (f", {len(seen) - len(seen_main)} more read from --tree {a.tree}" if a.tree else ""))
    print("  packages used: " + ", ".join(sorted(extern)))
    for tag, rows in (("optional (inside try/except)", optional), ("allowed (another program's python)", allowed),
                      ("other python only", other), ("LEAK (resolves outside the tree, in a forbidden dir)", leaks), ("MISSING", missing)):
        for _, _, msg in sorted(rows, key=lambda r: r[2]):
            print(f"  {tag}: {msg}")
    bad = len(missing) + len(leaks)

    if not a.no_import:
        for p in [str(x) for x in ext] + [str(x) for x in paths] + [str(root)]:
            sys.path.insert(0, p)
        sys.dont_write_bytecode = True
        skip_names = allow | {m.split(" ")[0].split(".")[0] for _, _, m in other}
        n_ok, n_skip = 0, 0
        todo = [("module", m, None) for m in a.module] + [("file", str(f), f) for f in seen_main if f not in entries or f in [root / x for x in a.file]]
        done_files = set()
        for kind, name, f in todo:
            try:
                if kind == "module":
                    importlib.import_module(name)
                else:
                    if f in done_files or f.name == "__init__.py" or any(getattr(m, "__file__", None) == str(f) for m in list(sys.modules.values())):
                        n_ok += 1
                        continue
                    done_files.add(f)
                    sys.path.insert(0, str(f.parent))
                    try:
                        rel = f.relative_to(root).with_suffix("")
                        if (f.parent / "__init__.py").is_file() and len(rel.parts) > 1:   # a package module (the top dir may be a namespace package)
                            importlib.import_module(".".join(rel.parts))
                        else:
                            spec = importlib.util.spec_from_file_location(f"_scan_{f.stem}", f)
                            mod = importlib.util.module_from_spec(spec)
                            spec.loader.exec_module(mod)
                    finally:
                        sys.path.remove(str(f.parent))
                n_ok += 1
            except ModuleNotFoundError as e:
                if (e.name or "").split(".")[0] in skip_names:
                    n_skip += 1
                    print(f"  import skipped (needs {e.name}, not of this python): {name}")
                else:
                    bad += 1
                    print(f"  IMPORT FAILED {name}: {e!r}")
            except BaseException as e:                          # a module that exits or raises at import is a finding too
                bad += 1
                print(f"  IMPORT FAILED {name}: {e!r}")
        print(f"IMPORT {n_ok} loaded, {n_skip} skipped")
    print("IMPORT SCAN " + ("OK" if bad == 0 else f"FAIL ({bad})"))
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
