"""Pure audit-chain primitives (no I/O): body canonicalization, chain hashing, verification, checkpoints.

Format (v1), per tenant chain:
    genesis(t)   = sha256_hex("warden/v1/genesis/" + t)
    body         = canonical_json({"actor", "details", "event_type", "request_id", "tenant_id", "ts_us", "tseq"})
                   (every string NFC-normalized, NO floats anywhere, sets → sorted lists, tuples → lists)
    hash         = hmac_hex(WD_AUDIT_KEY, prev_hash, body)   # = HMAC-SHA256(key, prev_hash + "\\x1f" + body)
    prev_hash    = genesis(t) for tseq 1, else the hash of row tseq-1 of the same tenant
Checkpoint line (JSONL):
    {"at_us": int, "heads": {tenant: {"tseq": int, "hash": hex}}, "sig": hex}
    sig = hmac_hex(WD_AUDIT_KEY, "warden/v1/checkpoint", canonical_json({"at_us": at_us, "heads": heads}))

Everything here is deterministic and side-effect free so an exported chain can be verified offline.
"""

from __future__ import annotations

import hmac
import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from typing import Any

from warden.core.errors import AuditError
from warden.core.hashing import GENESIS_HASH, canonical_json, sha256_hex
from warden.core.models import AuditEvent, ChainVerification
from warden.core.textutil import hmac_hex, nfc

GENESIS_PREFIX = "warden/v1/genesis/"
CHECKPOINT_TAG = "warden/v1/checkpoint"
MAX_DEPTH = 32

EVENT_KEYS = ("tenant_id", "event_type", "actor", "request_id", "ts_us", "details")
BODY_KEYS = frozenset((*EVENT_KEYS, "tseq"))
# Columns that duplicate body fields (indexed for queries) and must match the hashed body exactly.
MIRRORED_COLUMNS = ("tenant_id", "event_type", "actor", "request_id", "ts_us", "tseq")

_HEX64 = re.compile(r"^[0-9a-f]{64}$")


class CheckpointInvalid(AuditError):
    """The checkpoint file is malformed or carries a bad signature (tampered or corrupted)."""


# --------------------------------------------------------------------------- hashing
def genesis_hash(tenant_id: str) -> str:
    return sha256_hex(GENESIS_PREFIX + tenant_id)


def chain_hash(key: str, prev_hash: str, body: str) -> str:
    return hmac_hex(key, prev_hash, body)


def _eq(a: str, b: str) -> bool:
    return hmac.compare_digest(a.encode("utf-8"), b.encode("utf-8"))


# --------------------------------------------------------------------------- canonicalization
def sanitize(value: Any, _depth: int = 0) -> Any:
    """Return a canonical-JSON-safe copy: NFC strings, ints/bools/None, lists, str-keyed dicts.

    Floats (incl. NaN/inf, numpy floats) and any other type raise AuditError: hashed payloads must re-serialize
    byte-identically, so scores go in as 4-decimal strings and durations as int ms (CONTRACTS §3).
    """
    if _depth > MAX_DEPTH:
        raise AuditError("audit details nested too deeply")
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        raise AuditError("floats are not allowed in audit events (use int or a 4-decimal string)")
    if isinstance(value, str):
        s = str.__str__(value)
        try:
            s.encode("utf-8")
        except UnicodeEncodeError as e:
            raise AuditError("audit strings must be valid unicode") from e
        return nfc(s)
    if isinstance(value, list | tuple):
        return [sanitize(v, _depth + 1) for v in value]
    if isinstance(value, set | frozenset):
        items = [sanitize(v, _depth + 1) for v in value]
        try:
            return sorted(items)
        except TypeError as e:
            raise AuditError("sets in audit details must hold one sortable type") from e
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for k, v in value.items():
            if not isinstance(k, str):
                raise AuditError("audit detail keys must be strings")
            nk = sanitize(k, _depth + 1)
            if nk in out:
                raise AuditError("audit detail keys collide after NFC normalization")
            out[nk] = sanitize(v, _depth + 1)
        return out
    raise AuditError(f"unsupported type in audit event: {type(value).__name__}")


def event_fields(event: AuditEvent) -> dict[str, Any]:
    """Validated, normalized event fields (everything that goes into the body except tseq)."""
    raw = {k: getattr(event, k) for k in EVENT_KEYS}
    fields = sanitize(raw)
    for k in ("tenant_id", "event_type", "actor", "request_id"):
        if not isinstance(fields[k], str):
            raise AuditError(f"audit field {k} must be a string")
    if not fields["tenant_id"]:
        raise AuditError("audit event needs a tenant chain")
    if not isinstance(fields["ts_us"], int) or isinstance(fields["ts_us"], bool):
        raise AuditError("ts_us must be an integer (microseconds)")
    if not isinstance(fields["details"], dict):
        raise AuditError("audit details must be an object")
    return fields


def build_body(fields: Mapping[str, Any], tseq: int) -> str:
    return canonical_json({**fields, "tseq": tseq})


def _reject_constant(name: str) -> Any:
    raise ValueError(f"non-finite number {name}")


def _reject_float(text: str) -> Any:
    raise ValueError("float in body")


def parse_body(body: str) -> dict[str, Any]:
    """Parse a stored body; raises ValueError if it isn't a v1 body (floats, NaN, wrong keys, not canonical)."""
    obj = json.loads(body, parse_float=_reject_float, parse_constant=_reject_constant)
    if not isinstance(obj, dict) or set(obj) != BODY_KEYS:
        raise ValueError("unexpected body keys")
    try:
        if sanitize(obj) != obj:  # non-NFC strings
            raise ValueError("body not normalized")
    except AuditError as e:
        raise ValueError(str(e)) from e
    if canonical_json(obj) != body:
        raise ValueError("body not canonical")
    return obj


# --------------------------------------------------------------------------- rows + verification
@dataclass(frozen=True, slots=True)
class ChainRow:
    seq: int
    tenant_id: str
    tseq: int
    ts_us: int
    event_type: str
    actor: str
    request_id: str
    body: str
    prev_hash: str
    hash: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def body_consistent(row: ChainRow) -> bool:
    """The mirrored columns must equal the hashed body (same values AND same JSON types)."""
    try:
        obj = parse_body(row.body)
    except ValueError:
        return False
    for col in MIRRORED_COLUMNS:
        a, b = obj[col], getattr(row, col)
        if type(a) is not type(b) or a != b:
            return False
    return True


def verify_rows(
    tenant_id: str,
    rows: Iterable[ChainRow],
    key: str,
    *,
    witnesses: Iterable[tuple[int, str]] = (),
) -> ChainVerification:
    """Recompute one tenant chain from genesis. `rows` must be that tenant's rows ordered by tseq.

    Reports the FIRST broken tseq: gap (missing/duplicate tseq) → prev_link → hash_mismatch → body_mismatch.
    If the chain itself is intact, every witness `(tseq, hash)` from a signed checkpoint must be present:
    a missing one means rows were removed from the tail (truncation/rollback), a different hash means the
    chain was rewritten → `truncated_vs_checkpoint`.
    """
    wit = sorted(set(witnesses))
    wanted = {t for t, _ in wit}
    seen: dict[int, str] = {}
    prev = genesis_hash(tenant_id)
    expected = 1
    checked = 0
    last: ChainRow | None = None
    broken: tuple[int, str] | None = None

    for row in rows:
        last = row
        if broken is not None:
            continue  # keep scanning only to report the stored head
        checked += 1
        if row.tseq != expected:
            broken = (expected, "gap")
        elif row.tenant_id != tenant_id or not _eq(row.prev_hash, prev):
            broken = (row.tseq, "prev_link")
        elif not _eq(chain_hash(key, prev, row.body), row.hash):
            broken = (row.tseq, "hash_mismatch")
        elif not body_consistent(row):
            broken = (row.tseq, "body_mismatch")
        else:
            if row.tseq in wanted:
                seen[row.tseq] = row.hash
            prev = row.hash
            expected += 1

    head_tseq = last.tseq if last else 0
    head_hash = last.hash if last else GENESIS_HASH

    def result(first: int | None, reason: str) -> ChainVerification:
        return ChainVerification(
            tenant_id=tenant_id,
            ok=first is None and not reason,
            checked=checked,
            head_tseq=head_tseq,
            head_hash=head_hash,
            first_broken_tseq=first,
            reason=reason,
        )

    if broken is not None:
        return result(*broken)
    verified_head = expected - 1
    firsts: list[int] = []
    for t, h in wit:
        if t > verified_head:
            firsts.append(verified_head + 1)
        elif not _eq(seen.get(t, ""), h):
            firsts.append(t)
    if firsts:
        return result(min(firsts), "truncated_vs_checkpoint")
    return result(None, "")


# --------------------------------------------------------------------------- checkpoints
def sign_checkpoint(key: str, at_us: int, heads: Mapping[str, Mapping[str, Any]]) -> str:
    return hmac_hex(key, CHECKPOINT_TAG, canonical_json({"at_us": at_us, "heads": heads}))


def make_checkpoint(key: str, at_us: int, heads: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    h = {t: {"tseq": int(v["tseq"]), "hash": str(v["hash"])} for t, v in sorted(heads.items())}
    return {"at_us": at_us, "heads": h, "sig": sign_checkpoint(key, at_us, h)}


def _valid_heads(heads: Any) -> bool:
    if not isinstance(heads, dict):
        return False
    for t, v in heads.items():
        if not isinstance(t, str) or not t or not isinstance(v, dict) or set(v) != {"tseq", "hash"}:
            return False
        tseq, h = v["tseq"], v["hash"]
        if type(tseq) is not int or tseq < 1 or not isinstance(h, str) or not _HEX64.match(h):
            return False
    return True


def parse_checkpoints(text: str, key: str) -> list[dict[str, Any]]:
    """Parse + authenticate every line of the checkpoint JSONL (oldest first). Any bad line → CheckpointInvalid."""
    out: list[dict[str, Any]] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line, parse_float=_reject_float, parse_constant=_reject_constant)
        except ValueError as e:
            raise CheckpointInvalid("audit checkpoint file is malformed") from e
        if (
            not isinstance(obj, dict)
            or set(obj) != {"at_us", "heads", "sig"}
            or type(obj["at_us"]) is not int
            or not isinstance(obj["sig"], str)
            or not _valid_heads(obj["heads"])
        ):
            raise CheckpointInvalid("audit checkpoint file is malformed")
        if not _eq(sign_checkpoint(key, obj["at_us"], obj["heads"]), obj["sig"]):
            raise CheckpointInvalid("audit checkpoint signature mismatch")
        out.append(obj)
    return out


def witnesses_for(checkpoints: Iterable[Mapping[str, Any]], tenant_id: str) -> list[tuple[int, str]]:
    out = []
    for cp in checkpoints:
        head = cp["heads"].get(tenant_id)
        if head is not None:
            out.append((head["tseq"], head["hash"]))
    return out


def verify_export(
    tenant_id: str, rows: Iterable[Mapping[str, Any]], key: str, *, checkpoints_text: str = ""
) -> ChainVerification:
    """Offline verification of `SqliteAuditLog.export_chain(...)` output (+ optional checkpoint file text)."""
    chain = sorted((ChainRow(**dict(r)) for r in rows), key=lambda r: r.tseq)
    wit = witnesses_for(parse_checkpoints(checkpoints_text, key), tenant_id) if checkpoints_text else []
    return verify_rows(tenant_id, chain, key, witnesses=wit)
