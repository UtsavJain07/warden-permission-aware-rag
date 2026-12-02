from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import settings as hsettings

from tests.authz.gen import acls, principals
from warden.authz import DefaultPolicyEngine
from warden.core import policy
from warden.core.errors import ConfigError, SecurityInvariantViolation
from warden.core.models import AuthzFilter, Principal
from warden.core.protocols import PolicyEngine
from warden.testing.fakes import filter_matches


def test_engine_satisfies_protocol() -> None:
    eng = DefaultPolicyEngine()
    assert isinstance(eng, PolicyEngine)
    assert eng.version == policy.POLICY_VERSION


def test_engine_from_settings_version(settings) -> None:
    assert DefaultPolicyEngine(settings.auth.policy_version).version == "p1"


def test_unknown_policy_version_is_config_error() -> None:
    with pytest.raises(ConfigError):
        DefaultPolicyEngine("p2")


@hsettings(max_examples=500, deadline=None)
@given(principals(), acls())
def test_evaluate_delegates_and_compile_agrees(p: Principal, acl) -> None:
    eng = DefaultPolicyEngine()
    assert eng.evaluate(p, acl) == policy.evaluate(p, acl)
    assert eng.can_read(p, acl) == policy.can_read(p, acl)
    if not p.active:
        with pytest.raises(SecurityInvariantViolation):
            eng.compile(p)
        return
    af = eng.compile(p)
    assert isinstance(af, AuthzFilter) and af.policy_version == eng.version
    payload = {**acl.to_payload(), "doc_id": "d", "chunk_id": "c"}
    assert filter_matches(af.qdrant_filter, payload) == policy.can_read(p, acl)
