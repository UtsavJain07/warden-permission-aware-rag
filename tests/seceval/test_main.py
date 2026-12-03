"""`python -m seceval` exit codes: 0 PASS, 1 FAIL, 2 setup error (with a one-line message, no traceback)."""

from __future__ import annotations

import pytest

import seceval.run
from seceval.__main__ import main
from seceval.system import SecevalSetupError
from warden.core.errors import ConfigError


@pytest.mark.parametrize(
    "exc",
    [
        ConfigError("WD_JWT_SECRET must be set (>= 32 chars). Run `make secrets`."),
        SecevalSetupError("install the project (`uv sync`) and run from the repo root"),
    ],
    ids=["missing-secret", "missing-runtime"],
)
def test_setup_errors_exit_2_with_one_line(monkeypatch, capsys, exc) -> None:
    def boom(*_a, **_kw):
        raise exc

    monkeypatch.setattr(seceval.run, "run_all", boom)
    assert main(["--quick", "--profile", "test"]) == 2
    err = capsys.readouterr().err
    assert err == f"seceval: setup error: {exc}\n"


def test_unknown_profile_is_a_setup_error(capsys) -> None:
    assert main(["--profile", "no-such-profile"]) == 2
    assert "seceval: setup error: unknown profile 'no-such-profile'" in capsys.readouterr().err
