"""Architecture tests: structural security boundaries enforced on the SOURCE (AST / text scans).

They turn "only the policy engine may mint an AuthzFilter" style rules from conventions into failing tests.
"""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "warden"


def _py_files(*roots: Path) -> list[Path]:
    out: list[Path] = []
    for r in roots:
        if r.exists():
            out += [p for p in r.rglob("*.py") if "__pycache__" not in p.parts]
    return out


def _rel(p: Path) -> str:
    return p.relative_to(ROOT).as_posix()


def _calls(tree: ast.AST) -> list[ast.Call]:
    return [n for n in ast.walk(tree) if isinstance(n, ast.Call)]


def _call_name(c: ast.Call) -> str:
    f = c.func
    if isinstance(f, ast.Name):
        return f.id
    if isinstance(f, ast.Attribute):
        base = f.value.id if isinstance(f.value, ast.Name) else ""
        return f"{base}.{f.attr}" if base else f".{f.attr}"
    return ""


def _violations(allowed_prefixes: tuple[str, ...], predicate) -> list[str]:
    bad = []
    for p in _py_files(SRC, ROOT / "seceval"):
        rel = _rel(p)
        if rel.startswith(allowed_prefixes):
            continue
        tree = ast.parse(p.read_text(), filename=rel)
        for c in _calls(tree):
            if predicate(_call_name(c)):
                bad.append(f"{rel}:{c.lineno} {_call_name(c)}")
    return bad


def test_authzfilter_minted_only_by_compiler() -> None:
    bad = _violations(
        ("src/warden/authz/compiler.py", "src/warden/testing/", "seceval/mutants.py"),
        lambda n: n in {"AuthzFilter", "models.AuthzFilter"},
    )
    assert not bad, "AuthzFilter constructed outside warden.authz.compiler:\n" + "\n".join(bad)


def test_principal_built_only_by_authz() -> None:
    bad = _violations(
        ("src/warden/authz/", "src/warden/testing/"),
        lambda n: (
            n in {"Principal", "Principal.model_construct", "Principal.model_validate", "models.Principal"}
        ),
    )
    assert not bad, "Principal constructed outside warden.authz:\n" + "\n".join(bad)


def test_vector_search_only_in_index_module() -> None:
    bad = _violations(
        ("src/warden/retrieval/qdrant_index.py", "seceval/unsafe.py", "seceval/scale.py"),
        lambda n: n.endswith(
            (".query_points", ".query_batch_points", ".search_batch", ".recommend", ".discover")
        ),
    )
    assert not bad, "Vector search outside retrieval/qdrant_index.py:\n" + "\n".join(bad)


def test_web_ui_never_renders_html() -> None:
    bad = []
    for p in (ROOT / "web").rglob("*.js") if (ROOT / "web").exists() else []:
        txt = p.read_text()
        for needle in (
            "innerHTML",
            "outerHTML",
            "insertAdjacentHTML",
            "document.write",
            "eval(",
            "new Function",
        ):
            if needle in txt:
                bad.append(f"{_rel(p)}: {needle}")
    assert not bad, "Use textContent / DOM APIs only (stored XSS via documents):\n" + "\n".join(bad)


def test_reasoning_text_never_leaves_llm_layer() -> None:
    bad = []
    for p in _py_files(SRC / "api", SRC / "cache", SRC / "audit", SRC / "observability"):
        if "reasoning_text" in p.read_text():
            bad.append(_rel(p))
    assert not bad, "reasoning_text must never reach API/cache/audit/logs:\n" + "\n".join(bad)
