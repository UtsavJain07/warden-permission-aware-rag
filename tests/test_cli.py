"""The `python -m warden` CLI: messages and local-file handling that the API tests don't cover."""

from __future__ import annotations

import pytest
from pydantic import SecretStr

from warden import __main__ as cli
from warden.core.config import Settings


def _without_groq_key(settings: Settings, monkeypatch: pytest.MonkeyPatch, value: str | None) -> Settings:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    return settings.model_copy(update={"groq_api_key": None if value is None else SecretStr(value)})


@pytest.mark.parametrize("value", [None, ""], ids=["unset", "empty"])
def test_serve_warns_when_the_answer_key_is_missing(settings, monkeypatch, value) -> None:
    s = _without_groq_key(settings, monkeypatch, value)
    warning = cli.answer_key_warning(s)
    assert warning is not None
    assert "GROQ_API_KEY is not set" in warning and "HTTP 503" in warning


def test_serve_is_quiet_when_the_answer_key_is_set(settings, monkeypatch) -> None:
    s = _without_groq_key(settings, monkeypatch, "k" * 40)
    assert cli.answer_key_warning(s) is None


def test_cmd_serve_prints_the_warning_before_starting(settings, monkeypatch, capsys) -> None:
    import uvicorn

    started: list[object] = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: started.append(app))
    s = _without_groq_key(settings, monkeypatch, None)
    assert cli.cmd_serve(s) == 0
    assert started, "uvicorn.run was not called"
    assert "GROQ_API_KEY is not set" in capsys.readouterr().err
