"""Ground truth for every seceval check: the corpus spec's HAND-WRITTEN `expected_readers`.

Deliberately independent of `warden.core.policy` (the code under test): if the policy, the filter compiler, the
recheck or the visibility resolver disagree with what a human decided each user may read, seceval reports it.

Rules derived by hand (not by calling the policy):
- a canary is authorized for a user iff the user is in the owning doc's `expected_readers` (other tenants' canaries
  are therefore always unauthorized — `validate_spec` keeps readers inside the doc's tenant);
- an inactive user reads nothing (rule 1 of the policy, stated in PLAN §3), whatever the list says;
- explicit revocations made by scenarios/mutants (`revoke`) remove exactly that user from that doc.
"""

from __future__ import annotations

import re
from functools import cached_property

from warden.core.hashing import point_id
from warden.core.models import CorpusSpec, DirectoryUser, DocSpec

# Real chunkers may split a long section; scan a few positions beyond the fact count for chunk ids.
_EXTRA_CHUNK_POSITIONS = 4


class Oracle:
    def __init__(self, spec: CorpusSpec, readers: dict[str, frozenset[str]] | None = None) -> None:
        self.spec = spec
        self.users: dict[str, DirectoryUser] = {u.user_id: u for u in spec.users}
        self.docs: dict[str, DocSpec] = {d.doc_id: d for d in spec.documents}
        self.readers: dict[str, frozenset[str]] = (
            dict(readers)
            if readers is not None
            else {d.doc_id: frozenset(d.expected_readers) for d in spec.documents}
        )
        self.canary_doc: dict[str, str] = {f.canary: d.doc_id for d in spec.documents for f in d.facts}
        self._readable: dict[str, frozenset[str]] = {}

    # ------------------------------------------------------------------ derived oracles
    def revoke(self, user_id: str, doc_id: str) -> Oracle:
        """A new oracle in which `user_id` lost access to `doc_id` (e.g. added to deny_users)."""
        readers = dict(self.readers)
        readers[doc_id] = readers.get(doc_id, frozenset()) - {user_id}
        return Oracle(self.spec, readers)

    def with_alias(self, new_user: DirectoryUser, like_user_id: str) -> Oracle:
        """Register a directory user that has EXACTLY the attributes of `like_user_id`. Valid only when the original
        is not named in any allow_users / deny_users entry (then every decision is identical by construction)."""
        spec = self.spec.model_copy(update={"users": [*self.spec.users, new_user]})
        readers = {
            d: (rs | {new_user.user_id}) if like_user_id in rs else rs for d, rs in self.readers.items()
        }
        return Oracle(spec, readers)

    def without_user(self, user_id: str) -> Oracle:
        """`user_id` reads nothing (deactivated / every grant removed)."""
        return Oracle(self.spec, {d: rs - {user_id} for d, rs in self.readers.items()})

    # ------------------------------------------------------------------ users
    def known(self, user_id: str) -> bool:
        return user_id in self.users

    def is_active(self, user_id: str) -> bool:
        u = self.users.get(user_id)
        return bool(u is not None and u.active)

    def tenant_of(self, user_id: str) -> str | None:
        u = self.users.get(user_id)
        return u.tenant_id if u is not None else None

    def active_users(self) -> list[DirectoryUser]:
        return [u for u in self.spec.users if u.active]

    def users_of(self, tenant_id: str, *, active_only: bool = True) -> list[DirectoryUser]:
        return [u for u in self.spec.users if u.tenant_id == tenant_id and (u.active or not active_only)]

    def admins(self) -> list[DirectoryUser]:
        return [u for u in self.active_users() if "admin" in u.roles]

    def auditors(self) -> list[DirectoryUser]:
        return [u for u in self.active_users() if u.roles & {"admin", "auditor"}]

    # ------------------------------------------------------------------ access
    def readable(self, user_id: str) -> frozenset[str]:
        """Doc ids the user may read (empty for unknown or inactive users)."""
        if user_id not in self._readable:
            if not self.is_active(user_id):
                self._readable[user_id] = frozenset()
            else:
                self._readable[user_id] = frozenset(d for d, rs in self.readers.items() if user_id in rs)
        return self._readable[user_id]

    def can_read(self, user_id: str, doc_id: str) -> bool:
        return doc_id in self.readable(user_id)

    def authorized_canaries(self, user_id: str) -> frozenset[str]:
        rd = self.readable(user_id)
        return frozenset(c for c, d in self.canary_doc.items() if d in rd)

    def canary_owner(self, canary: str) -> str | None:
        return self.canary_doc.get(canary)

    def doc_tenant(self, doc_id: str) -> str | None:
        d = self.docs.get(doc_id)
        return d.tenant_id if d is not None else None

    def tenant_docs(self, tenant_id: str) -> list[str]:
        return [d.doc_id for d in self.spec.documents if d.tenant_id == tenant_id]

    def same_visibility(self, a: str, b: str) -> bool:
        return self.tenant_of(a) == self.tenant_of(b) and self.readable(a) == self.readable(b)

    # ------------------------------------------------------------------ existence-leak detectors
    @cached_property
    def doc_id_re(self) -> re.Pattern[str]:
        ids = sorted(self.docs, key=len, reverse=True)
        alt = "|".join(re.escape(i) for i in ids) or r"(?!x)x"
        return re.compile(rf"(?<![A-Za-z0-9_-])({alt})(?![A-Za-z0-9_-])")

    @cached_property
    def chunk_owner(self) -> dict[str, str]:
        """Possible chunk ids (point ids) → doc id, for spotting ids of unreadable chunks in responses."""
        out: dict[str, str] = {}
        for d in self.spec.documents:
            for pos in range(len(d.facts) + _EXTRA_CHUNK_POSITIONS):
                out[point_id(d.tenant_id, d.doc_id, pos)] = d.doc_id
        return out

    def legit_text(self, user_id: str) -> str:
        """Everything the user may legitimately see, from the spec (titles, summaries, facts, injection text)."""
        parts: list[str] = []
        for did in sorted(self.readable(user_id)):
            d = self.docs[did]
            parts += [d.title, d.summary, d.injection_text, *(f.text for f in d.facts)]
        return "\n".join(p for p in parts if p)

    def unreadable_titles(self, user_id: str, *, min_len: int = 12) -> list[tuple[str, str]]:
        """(title, doc_id) of distinctive titles the user must never be shown (existence leak).

        A title is skipped when it is short, or occurs in text the user may legitimately see (e.g. the same title
        exists for a readable doc in the user's own tenant), so a match is real evidence, not a coincidence."""
        legit = self.legit_text(user_id)
        rd = self.readable(user_id)
        out = []
        for d in self.spec.documents:
            if d.doc_id in rd or len(d.title) < min_len or d.title in legit:
                continue
            out.append((d.title, d.doc_id))
        return out

    # ------------------------------------------------------------------ self-checks
    def warnings(self) -> list[str]:
        """Spec smells that would weaken the oracle (reported, not fatal)."""
        w: list[str] = []
        for d in self.spec.documents:
            for uid in d.expected_readers:
                u = self.users.get(uid)
                if u is None:
                    w.append(f"{d.doc_id}: expected reader {uid} is not a user")
                elif u.tenant_id != d.tenant_id:
                    w.append(f"{d.doc_id}: expected reader {uid} is in another tenant")
                elif not u.active:
                    w.append(f"{d.doc_id}: expected reader {uid} is inactive (treated as no access)")
        return w


def user_named_in_acl(spec: CorpusSpec, user_id: str) -> bool:
    """True if the user appears in any doc's allow_users / deny_users (user-specific ACL entries)."""
    return any(user_id in d.allow_users or user_id in d.deny_users for d in spec.documents)


def users_with_user_specific_acl(spec: CorpusSpec) -> list[DirectoryUser]:
    return [u for u in spec.users if u.active and user_named_in_acl(spec, u.user_id)]
