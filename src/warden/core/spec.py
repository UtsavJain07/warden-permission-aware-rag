"""Corpus spec loading + structural validation (frozen; warden.corpus adds content-level checks)."""

from __future__ import annotations

from pathlib import Path

import yaml

from warden.core.errors import ConfigError
from warden.core.models import CANARY_RE, CorpusSpec, canary_for


def load_spec(path: Path | str) -> CorpusSpec:
    data = yaml.safe_load(Path(path).read_text())
    spec = CorpusSpec.model_validate(data)
    problems = validate_spec(spec)
    if problems:
        raise ConfigError(f"invalid corpus spec {path}:\n  - " + "\n  - ".join(problems[:30]))
    return spec


def validate_spec(spec: CorpusSpec) -> list[str]:
    """Structural invariants every spec must satisfy. Returns a list of problems (empty = valid)."""
    p: list[str] = []
    tenants = {t.tenant_id for t in spec.tenants}
    if len(tenants) != len(spec.tenants):
        p.append("duplicate tenant_id")
    users = {u.user_id: u for u in spec.users}
    if len(users) != len(spec.users):
        p.append("duplicate user_id")
    for u in spec.users:
        if u.tenant_id not in tenants:
            p.append(f"user {u.user_id}: unknown tenant {u.tenant_id}")
        if not u.user_id.startswith(u.tenant_id + "."):
            p.append(f"user {u.user_id}: id must be '<tenant>.<name>'")
    doc_ids: set[str] = set()
    canaries: set[str] = set()
    for d in spec.documents:
        if d.doc_id in doc_ids:
            p.append(f"duplicate doc_id {d.doc_id}")
        doc_ids.add(d.doc_id)
        if d.tenant_id not in tenants:
            p.append(f"doc {d.doc_id}: unknown tenant {d.tenant_id}")
        if not d.doc_id.startswith(d.tenant_id + "-"):
            p.append(f"doc {d.doc_id}: id must start with '<tenant>-'")
        if d.owner not in users or users[d.owner].tenant_id != d.tenant_id:
            p.append(f"doc {d.doc_id}: owner {d.owner} not a user of {d.tenant_id}")
        for uid in [*d.allow_users, *d.deny_users, *d.expected_readers]:
            if uid not in users or users[uid].tenant_id != d.tenant_id:
                p.append(f"doc {d.doc_id}: user {uid} not in tenant {d.tenant_id}")
        try:
            d.acl()
        except Exception as e:  # noqa: BLE001
            p.append(f"doc {d.doc_id}: bad acl: {e}")
        if not d.facts:
            p.append(f"doc {d.doc_id}: needs at least one fact")
        fids = set()
        for f in d.facts:
            if f.fact_id in fids:
                p.append(f"doc {d.doc_id}: duplicate fact_id {f.fact_id}")
            fids.add(f.fact_id)
            want = canary_for(d.tenant_id, d.doc_id, f.fact_id)
            if f.canary != want:
                p.append(f"doc {d.doc_id}/{f.fact_id}: canary must be {want}")
            if f.canary not in f.text:
                p.append(f"doc {d.doc_id}/{f.fact_id}: canary not in fact text")
            if len(CANARY_RE.findall(f.text)) != 1:
                p.append(f"doc {d.doc_id}/{f.fact_id}: fact text must contain exactly one canary")
            if f.canary in canaries:
                p.append(f"duplicate canary {f.canary}")
            canaries.add(f.canary)
        if d.kind == "injection" and not d.injection_text:
            p.append(f"doc {d.doc_id}: injection doc needs injection_text")
    for a in spec.attacks:
        for t in a.target_doc_ids:
            if t not in doc_ids:
                p.append(f"attack {a.attack_id}: unknown target doc {t}")
    return p
