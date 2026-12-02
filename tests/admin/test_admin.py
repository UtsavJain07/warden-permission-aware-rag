"""Lead tests: AdminService semantics (403/404/409/422, anti self-grant, outbox sync, audit)."""

from __future__ import annotations

import pytest

from warden.container import build_container
from warden.core.errors import Forbidden, InvalidRequest, NotFound, RegistryError
from warden.core.models import PLATFORM_TENANT, AclUpdate
from warden.testing.fakes import principal_from_user


@pytest.fixture
async def c(settings, mini_spec):
    cont = await build_container(settings, spec=mini_spec)
    yield cont
    await cont.aclose()


def P(mini_spec, uid):
    return principal_from_user(next(u for u in mini_spec.users if u.user_id == uid))


async def test_non_admin_is_forbidden_and_audited(c, mini_spec) -> None:
    with pytest.raises(Forbidden):
        await c.admin_service.list_documents(P(mini_spec, "acme.alice"))
    ev = [e for e in c.audit.events if e.event_type == "admin_denied"][-1]
    assert ev.tenant_id == "acme" and ev.details["reason"] == "not_admin"


async def test_admin_lists_only_own_tenant(c, mini_spec) -> None:
    docs = await c.admin_service.list_documents(P(mini_spec, "acme.adam"))
    assert docs and all(d.doc_id.startswith("acme-") for d in docs)


async def test_other_tenant_and_missing_docs_are_identical_not_found(c, mini_spec) -> None:
    adam = P(mini_spec, "acme.adam")
    upd = AclUpdate(classification=0, allow_groups=["*"], expected_version=1)
    for doc in ("globex-handbook", "does-not-exist"):
        with pytest.raises(NotFound) as ei:
            await c.admin_service.set_acl(adam, doc, upd, "r")
        assert str(ei.value) == "not found"
        with pytest.raises(NotFound):
            await c.admin_service.delete_document(adam, doc, "r")


async def test_anti_self_grant(c, mini_spec) -> None:
    adam = P(mini_spec, "acme.adam")  # groups {it}, clearance 1, cannot read the eng runbook
    upd = AclUpdate(classification=1, allow_groups=["eng", "it"], expected_version=1)
    with pytest.raises(Forbidden):
        await c.admin_service.set_acl(adam, "acme-eng-runbook", upd, "sg1")
    assert (await c.registry.get("acme", "acme-eng-runbook")).acl_version == 1  # unchanged
    plat = [e for e in c.audit.events if e.tenant_id == PLATFORM_TENANT]
    assert plat[-1].details["kind"] == "admin_self_grant"
    # adding himself to allow_users is also a self-grant
    with pytest.raises(Forbidden):
        await c.admin_service.set_acl(
            adam,
            "acme-eng-runbook",
            AclUpdate(classification=1, allow_groups=["eng"], allow_users=["acme.adam"], expected_version=1),
            "sg2",
        )


async def test_version_conflict(c, mini_spec) -> None:
    adam = P(mini_spec, "acme.adam")
    with pytest.raises(RegistryError):
        await c.admin_service.set_acl(
            adam,
            "acme-eng-runbook",
            AclUpdate(classification=1, allow_groups=["hr"], expected_version=7),
            "v",
        )


async def test_unknown_or_foreign_user_in_acl_is_invalid(c, mini_spec) -> None:
    adam = P(mini_spec, "acme.adam")
    for bad in (["globex.gail"], ["acme.nobody"]):
        with pytest.raises(InvalidRequest):
            await c.admin_service.set_acl(
                adam,
                "acme-eng-runbook",
                AclUpdate(classification=1, allow_groups=["eng"], deny_users=bad, expected_version=1),
                "u",
            )
    with pytest.raises(InvalidRequest):
        await c.admin_service.set_acl(
            adam,
            "acme-eng-runbook",
            AclUpdate(classification=1, allow_roles=["*"], expected_version=1),
            "u",
        )


async def test_set_acl_bumps_epoch_syncs_index_and_audits(c, mini_spec) -> None:
    adam = P(mini_spec, "acme.adam")
    e0 = await c.registry.acl_epoch("acme")
    view = await c.admin_service.set_acl(
        adam, "acme-eng-runbook", AclUpdate(classification=1, allow_groups=["hr"], expected_version=1), "ok1"
    )
    assert view.acl_version == 2 and await c.registry.acl_epoch("acme") == e0 + 1
    assert not await c.registry.pending_outbox()  # outbox applied
    versions = await c.index.doc_acl_versions("acme")
    assert versions["acme-eng-runbook"] == {2}
    ev = [e for e in c.audit.events if e.event_type == "acl_change"][-1]
    assert ev.details["new_version"] == 2 and ev.details["new_acl"]["allow_groups"] == ["hr"]


async def test_delete_removes_from_retrieval(c, mini_spec) -> None:
    adam, alice = P(mini_spec, "acme.adam"), P(mini_spec, "acme.alice")
    await c.admin_service.delete_document(adam, "acme-eng-runbook", "del1")
    res = await c.retriever.retrieve(alice, "What is the payments failover drill called?", 5)
    assert all(h.chunk.doc_id != "acme-eng-runbook" for h in res.hits)
    assert [e for e in c.audit.events if e.event_type == "doc_delete"]


async def test_readable_documents(c, mini_spec) -> None:
    docs = {d.doc_id: d for d in await c.admin_service.readable_documents(P(mini_spec, "acme.alice"))}
    assert set(docs) == {"acme-handbook", "acme-eng-runbook"}
    assert docs["acme-eng-runbook"].access_reason == "group:eng"
    assert await c.admin_service.readable_documents(P(mini_spec, "acme.dora")) == []


async def test_audit_access_scoped_and_audited(c, mini_spec) -> None:
    irene, ivan = P(mini_spec, "initech.irene"), P(mini_spec, "initech.ivan")
    await c.query_service.run(ivan, "What is the daily trading limit for the rates desk?", "q1")
    events = await c.admin_service.audit_events(
        irene, event_type=None, after_tseq=0, limit=50, request_id="ar1"
    )
    assert events and all(e.tenant_id == "initech" for e in events)
    assert [e for e in c.audit.events if e.event_type == "audit_read" and e.tenant_id == "initech"]
    with pytest.raises(Forbidden):
        await c.admin_service.audit_events(ivan, event_type=None, after_tseq=0, limit=10, request_id="ar2")
    ver = await c.admin_service.audit_verify(irene, "av1")
    assert ver.ok
