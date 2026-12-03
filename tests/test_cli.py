"""The `python -m warden` CLI: messages and local-file handling that the API tests don't cover."""

from __future__ import annotations

from pathlib import Path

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


# --------------------------------------------------------------------------- make secrets
ROOT = Path(__file__).resolve().parents[1]


def _values(env: Path) -> dict[str, str]:
    out = {}
    for ln in env.read_text().splitlines():
        if "=" in ln and not ln.startswith("#"):
            k, v = ln.split("=", 1)
            out[k] = v
    return out


def test_secrets_creates_env_with_four_random_values(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.chdir(tmp_path)
    assert cli.cmd_secrets(None) == 0
    vals = _values(tmp_path / ".env")
    assert list(vals) == list(cli.SECRET_KEYS)
    assert all(len(v) >= 32 for v in vals.values()) and len(set(vals.values())) == 4
    assert (tmp_path / ".env").stat().st_mode & 0o777 == 0o600
    out = capsys.readouterr().out
    assert out.startswith("secrets added: ['WD_JWT_SECRET'")
    assert not any(v in out for v in vals.values())


def test_secrets_fills_empty_keys_of_a_copied_env_example(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    example = (ROOT / ".env.example").read_text()
    (tmp_path / ".env").write_text(example)
    cli.cmd_secrets(None)
    after = (tmp_path / ".env").read_text().splitlines()
    before = example.splitlines()
    assert len(after) == len(before)  # filled in place: no appended duplicates
    vals = _values(tmp_path / ".env")
    assert all(len(vals[k]) >= 32 for k in cli.SECRET_KEYS)
    assert vals["GROQ_API_KEY"] == "" and vals["GEMINI_API_KEY"] == ""  # provider keys are left to the user
    assert [ln for ln in after if ln.startswith("#")] == [ln for ln in before if ln.startswith("#")]


def test_secrets_never_changes_a_value_that_is_set(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.chdir(tmp_path)
    mine = "m" * 40
    (tmp_path / ".env").write_text(
        f'GROQ_API_KEY=abc\nWD_JWT_SECRET={mine}\nWD_FP_KEY=""\nexport WD_AUDIT_KEY='
    )
    cli.cmd_secrets(None)
    vals = _values(tmp_path / ".env")
    assert vals["WD_JWT_SECRET"] == mine and vals["GROQ_API_KEY"] == "abc"
    assert (
        len(vals["WD_FP_KEY"]) >= 32 and len(vals["WD_AUDIT_KEY"]) >= 32 and len(vals["WD_OPS_TOKEN"]) >= 32
    )
    assert capsys.readouterr().out == "secrets added: ['WD_AUDIT_KEY', 'WD_FP_KEY', 'WD_OPS_TOKEN']\n"
    cli.cmd_secrets(None)
    assert _values(tmp_path / ".env") == vals
    assert capsys.readouterr().out == "secrets added: none (all present)\n"
