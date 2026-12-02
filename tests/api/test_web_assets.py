"""Static checks on the web UI: it must work under CSP 'self' and never render HTML from data."""

from __future__ import annotations

import re
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[2]
WEB = ROOT / "web"
INDEX = (WEB / "index.html").read_text()
APP_JS = (WEB / "app.js").read_text()
CSS = (WEB / "style.css").read_text()


def test_index_has_no_inline_script_style_or_handlers() -> None:
    # CSP has no 'unsafe-inline': inline <script>, <style>, style="" and on*="" would be blocked (or worse,
    # tempt someone to loosen the CSP).
    for m in re.finditer(r"<script\b([^>]*)>", INDEX):
        assert "src=" in m.group(1), "inline <script> blocks are not allowed"
    assert "<style" not in INDEX
    assert not re.search(r"\sstyle\s*=", INDEX)
    assert not re.search(r"\son[a-z]+\s*=", INDEX, re.I)
    assert "javascript:" not in INDEX.lower()


def test_no_external_resources() -> None:
    for name, text in (("index.html", INDEX), ("app.js", APP_JS), ("style.css", CSS)):
        assert not re.search(r"(src|href)\s*=\s*[\"']?(https?:)?//", text), name
        assert "@import" not in text, name
        assert not re.search(r"url\(\s*[\"']?(https?:|//|data:)", text), name
        assert 'fetch("http' not in text and "fetch('http" not in text, name


def test_referenced_static_files_exist() -> None:
    refs = set(re.findall(r"/static/([A-Za-z0-9._-]+)", INDEX))
    assert {"app.js", "style.css", "favicon.svg"} <= refs
    for f in refs:
        assert (WEB / f).is_file(), f


def test_js_has_no_html_sinks_or_token_persistence() -> None:
    for needle in (
        "innerHTML",
        "outerHTML",
        "insertAdjacentHTML",
        "document.write",
        "eval(",
        "new Function",
        'setAttribute("style"',
        "setAttribute('style'",
        "DOMParser",
        "createContextualFragment",
        "srcdoc",
        "sessionStorage.",
        "document.cookie",
    ):
        assert needle not in APP_JS, needle
    # localStorage is used for the theme preference only — never for tokens.
    for m in re.finditer(r"localStorage\.(setItem|getItem)\(([^,)]*)", APP_JS):
        assert m.group(2).strip() == '"warden-theme"', m.group(0)


def test_js_attribute_allowlist_excludes_dangerous_attributes() -> None:
    m = re.search(r"const SAFE_ATTR = /\^\((.*?)\)\$/;", APP_JS)
    assert m, "SAFE_ATTR allowlist missing"
    allowed = m.group(1).split("|")
    for bad in ("href", "src", "style", "srcdoc", "action", "formaction", "onclick", "xlink:href"):
        assert bad not in allowed


def test_every_element_id_used_by_js_exists_in_index() -> None:
    ids_in_html = set(re.findall(r'\bid="([^"]+)"', INDEX))
    used = set(re.findall(r'\$\("([a-z0-9-]+)"\)', APP_JS))
    for tab in ("ask", "compare", "docs", "admin"):
        used |= {f"tab-{tab}", f"panel-{tab}"}
    missing = sorted(used - ids_in_html)
    assert not missing, f"app.js references ids missing from index.html: {missing}"


async def test_ui_served_with_correct_types(client: httpx.AsyncClient) -> None:
    r = await client.get("/")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")
    assert "<title>Warden" in r.text
    js = await client.get("/static/app.js")
    assert js.status_code == 200
    assert js.headers["content-type"].split(";")[0] in ("text/javascript", "application/javascript")
    css = await client.get("/static/style.css")
    assert css.headers["content-type"].startswith("text/css")
    svg = await client.get("/static/favicon.svg")
    assert svg.headers["content-type"].startswith("image/svg+xml")


async def test_static_path_traversal_blocked(client: httpx.AsyncClient) -> None:
    for p in ("/static/../pyproject.toml", "/static/%2e%2e/pyproject.toml", "/static/..%2f.env"):
        r = await client.get(p)
        assert r.status_code == 404, p
        assert "WD_" not in r.text and "[project]" not in r.text
