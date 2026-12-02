"""Pure chain primitives: body format (pinned), sanitize rules, verify_rows reasons, checkpoint signing."""

from __future__ import annotations

import json
import math
import unicodedata

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from tests.audit.helpers import TEST_AUDIT_KEY as KEY
from tests.audit.helpers import ev
from warden.audit.chain import (
    ChainRow,
    CheckpointInvalid,
    body_consistent,
    build_body,
    chain_hash,
    event_fields,
    genesis_hash,
    make_checkpoint,
    parse_body,
    parse_checkpoints,
    sanitize,
    sign_checkpoint,
    verify_rows,
)
from warden.core.errors import AuditError
from warden.core.hashing import GENESIS_HASH, canonical_json, sha256_hex
from warden.core.models import AuditEvent
from warden.core.textutil import hmac_hex

DECOMPOSED = unicodedata.normalize("NFD", "café")  # 'e' + combining acute
COMPOSED = "café"


# --------------------------------------------------------------------------- format (pinned)
def test_genesis_formula_and_per_tenant() -> None:
    assert genesis_hash("acme") == sha256_hex("warden/v1/genesis/acme")
    assert genesis_hash("acme") != genesis_hash("globex") != genesis_hash("_platform")


def test_body_format_is_pinned() -> None:
    e = AuditEvent(
        tenant_id="acme",
        event_type="login",
        actor="alice",
        request_id="r1",
        ts_us=1700000000000001,
        details={"method": "demo", "b": [2, 1]},
    )
    body = build_body(event_fields(e), 7)
    assert body == (
        '{"actor":"alice","details":{"b":[2,1],"method":"demo"},"event_type":"login",'
        '"request_id":"r1","tenant_id":"acme","ts_us":1700000000000001,"tseq":7}'
    )
    assert chain_hash(KEY, "p" * 64, body) == hmac_hex(KEY, "p" * 64, body)


def test_body_strings_are_nfc() -> None:
    e = ev(actor=DECOMPOSED, details={DECOMPOSED: [DECOMPOSED, {"k": DECOMPOSED}]})
    body = build_body(event_fields(e), 1)
    assert DECOMPOSED not in body
    obj = json.loads(body)
    assert obj["actor"] == COMPOSED
    assert obj["details"] == {COMPOSED: [COMPOSED, {"k": COMPOSED}]}


# --------------------------------------------------------------------------- sanitize
@pytest.mark.parametrize(
    "bad",
    [
        {"score": 0.5},
        {"x": [1, 2, 3.0]},
        {"a": {"b": {"c": 1e-9}}},
        {"nan": math.nan},
        {"inf": math.inf},
        {"np": np.float64(0.25)},  # subclass of float
        {"np32": np.float32(0.25)},
        {"npi": np.int64(3)},
        {"b": b"bytes"},
        {"o": object()},
        {"s": {1, "a"}},  # unsortable set
        {"surrogate": "\ud800"},
    ],
)
def test_sanitize_rejects(bad: dict) -> None:
    with pytest.raises(AuditError):
        sanitize(bad)


def test_float_error_message_is_generic() -> None:
    with pytest.raises(AuditError) as ei:
        sanitize({"secret_score": 0.123456})
    assert "0.123456" not in str(ei.value) and "secret_score" not in str(ei.value)


def test_sanitize_rejects_nonstr_keys_and_nfc_collisions() -> None:
    with pytest.raises(AuditError):
        sanitize({1: "a"})
    with pytest.raises(AuditError):
        sanitize({COMPOSED: 1, DECOMPOSED: 2})


def test_sanitize_rejects_deep_nesting() -> None:
    v: dict = {}
    cur = v
    for _ in range(40):
        cur["x"] = {}
        cur = cur["x"]
    with pytest.raises(AuditError):
        sanitize(v)


def test_sanitize_normalizes_containers() -> None:
    out = sanitize({"t": (3, 1), "s": frozenset({"b", "a"}), "ok": [True, None, 7, "x"]})
    assert out == {"t": [3, 1], "s": ["a", "b"], "ok": [True, None, 7, "x"]}


def test_event_fields_rejects_empty_tenant() -> None:
    with pytest.raises(AuditError):
        event_fields(ev(tenant=""))


_json_leaf = st.one_of(
    st.none(), st.booleans(), st.integers(min_value=-(2**62), max_value=2**62), st.text(max_size=12)
)
_json = st.recursive(
    _json_leaf,
    lambda ch: st.one_of(st.lists(ch, max_size=4), st.dictionaries(st.text(max_size=6), ch, max_size=4)),
    max_leaves=20,
)


@settings(max_examples=150, deadline=None)
@given(details=st.dictionaries(st.text(max_size=8), _json, max_size=5))
def test_property_body_roundtrips_canonically(details: dict) -> None:
    try:
        fields = event_fields(ev(details=details))
    except AuditError:
        # for float-free JSON the ONLY legitimate rejection is an NFC key collision inside one object
        assert _has_nfc_collision(details)
        return
    body = build_body(fields, 3)
    obj = parse_body(body)  # canonical, NFC, float-free
    assert canonical_json(obj) == body
    assert obj["tseq"] == 3


@settings(max_examples=60, deadline=None)
@given(details=st.dictionaries(st.text(max_size=8), _json, max_size=4), f=st.floats(allow_nan=True))
def test_property_any_float_is_rejected(details: dict, f: float) -> None:
    details = {**details, "zz_float": [{"v": f}]}
    with pytest.raises(AuditError):
        event_fields(ev(details=details))


def _has_nfc_collision(v: object) -> bool:
    if isinstance(v, dict):
        keys = [unicodedata.normalize("NFC", k) for k in v]
        return len(keys) != len(set(keys)) or any(_has_nfc_collision(x) for x in v.values())
    if isinstance(v, list):
        return any(_has_nfc_collision(x) for x in v)
    return False


def test_parse_body_rejects_noncanonical_and_floats() -> None:
    good = build_body(event_fields(ev()), 1)
    parse_body(good)
    with pytest.raises(ValueError):
        parse_body(json.dumps(json.loads(good), indent=1))  # not canonical
    with pytest.raises(ValueError):
        parse_body(good.replace('"tseq":1', '"tseq":1.0'))
    with pytest.raises(ValueError):
        parse_body(good.replace('"tseq":1', '"tseq":NaN'))
    with pytest.raises(ValueError):
        parse_body(good.replace('"tseq":1}', '"tseq":1,"extra":1}'))


# --------------------------------------------------------------------------- verify_rows (synthetic)
def _chain(tenant: str, n: int, key: str = KEY) -> list[ChainRow]:
    out, prev = [], genesis_hash(tenant)
    for i in range(1, n + 1):
        f = event_fields(ev(tenant=tenant))
        body = build_body(f, i)
        h = chain_hash(key, prev, body)
        out.append(
            ChainRow(i, tenant, i, f["ts_us"], f["event_type"], f["actor"], f["request_id"], body, prev, h)
        )
        prev = h
    return out


def _replace(r: ChainRow, **kw: object) -> ChainRow:
    return ChainRow(**{**r.to_dict(), **kw})


def test_verify_rows_ok_and_empty() -> None:
    c = _chain("acme", 5)
    v = verify_rows("acme", c, KEY)
    assert (v.ok, v.checked, v.head_tseq, v.head_hash, v.reason) == (True, 5, 5, c[-1].hash, "")
    e = verify_rows("acme", [], KEY)
    assert (e.ok, e.checked, e.head_tseq, e.head_hash) == (True, 0, 0, GENESIS_HASH)


def test_verify_rows_reasons() -> None:
    c = _chain("acme", 5)
    gap = verify_rows("acme", [c[0], c[1], c[3], c[4]], KEY)
    assert (gap.ok, gap.first_broken_tseq, gap.reason) == (False, 3, "gap")
    link = [*c[:2], _replace(c[2], prev_hash="0" * 64), *c[3:]]
    assert verify_rows("acme", link, KEY).reason == "prev_link"
    body = [*c[:2], _replace(c[2], body=c[2].body.replace("alice", "mallory")), *c[3:]]
    r = verify_rows("acme", body, KEY)
    assert (r.first_broken_tseq, r.reason) == (3, "hash_mismatch")
    col = [*c[:2], _replace(c[2], actor="mallory"), *c[3:]]
    r = verify_rows("acme", col, KEY)
    assert (r.first_broken_tseq, r.reason) == (3, "body_mismatch")
    # wrong tenant: the chain of acme presented as globex fails at the first link
    assert verify_rows("globex", c, KEY).first_broken_tseq == 1
    # another key (e.g. an attacker recomputing the chain) fails at 1
    assert (
        verify_rows("acme", _chain("acme", 3, key="attacker-key-" + "y" * 30), KEY).reason == "hash_mismatch"
    )


def test_verify_rows_type_confusion_is_body_mismatch() -> None:
    c = _chain("acme", 1)
    r = verify_rows("acme", [_replace(c[0], ts_us=str(c[0].ts_us))], KEY)
    assert r.reason == "body_mismatch"


def test_verify_rows_witnesses() -> None:
    c = _chain("acme", 5)
    assert verify_rows("acme", c, KEY, witnesses=[(5, c[4].hash), (2, c[1].hash)]).ok
    t = verify_rows("acme", c[:3], KEY, witnesses=[(5, c[4].hash)])
    assert (t.ok, t.reason, t.first_broken_tseq, t.head_tseq) == (False, "truncated_vs_checkpoint", 4, 3)
    other = _chain("acme", 5)  # a different chain of the same length (rewrite)
    w = verify_rows("acme", other, KEY, witnesses=[(4, c[3].hash)])
    assert (w.reason, w.first_broken_tseq) == ("truncated_vs_checkpoint", 4)


def test_body_consistent_detects_each_mirrored_column() -> None:
    r = _chain("acme", 1)[0]
    assert body_consistent(r)
    for col, val in [
        ("tenant_id", "globex"),
        ("event_type", "login"),
        ("actor", "bob"),
        ("request_id", "x"),
        ("ts_us", 1),
        ("tseq", 2),
    ]:
        assert not body_consistent(_replace(r, **{col: val})), col


# --------------------------------------------------------------------------- checkpoints
def test_checkpoint_sign_and_parse() -> None:
    heads = {"acme": {"tseq": 3, "hash": "a" * 64}, "_platform": {"tseq": 1, "hash": "b" * 64}}
    cp = make_checkpoint(KEY, 123, heads)
    assert set(cp) == {"at_us", "heads", "sig"}
    assert cp["sig"] == sign_checkpoint(KEY, 123, heads)
    # domain-separated: not the bare HMAC of the heads (which a user-chosen HMAC'd string could reproduce)
    assert cp["sig"] != hmac_hex(KEY, canonical_json(heads))
    text = json.dumps(cp) + "\n\n" + json.dumps(make_checkpoint(KEY, 124, heads)) + "\n"
    assert [c["at_us"] for c in parse_checkpoints(text, KEY)] == [123, 124]


@pytest.mark.parametrize(
    "mutate",
    [
        lambda cp: {**cp, "heads": {**cp["heads"], "acme": {"tseq": 2, "hash": "a" * 64}}},
        lambda cp: {**cp, "at_us": cp["at_us"] + 1},
        lambda cp: {k: v for k, v in cp.items() if k != "sig"},
        lambda cp: {**cp, "extra": 1},
        lambda cp: {**cp, "heads": {"acme": {"tseq": 3.0, "hash": "a" * 64}}},
        lambda cp: {**cp, "heads": {"acme": {"tseq": 3, "hash": "not-hex"}}},
    ],
)
def test_checkpoint_tamper_rejected(mutate) -> None:
    cp = make_checkpoint(KEY, 123, {"acme": {"tseq": 3, "hash": "a" * 64}})
    with pytest.raises(CheckpointInvalid):
        parse_checkpoints(json.dumps(mutate(cp)), KEY)


def test_checkpoint_garbage_and_wrong_key_rejected() -> None:
    with pytest.raises(CheckpointInvalid):
        parse_checkpoints("{not json\n", KEY)
    cp = make_checkpoint("other-key-" + "z" * 30, 1, {})
    with pytest.raises(CheckpointInvalid):
        parse_checkpoints(json.dumps(cp), KEY)


def test_untagged_hmac_with_the_audit_key_can_mint_chain_hashes() -> None:
    """Documents design note D-1: the chain hash is HMAC(key, prev + "\\x1f" + body). Any OTHER use of
    the audit key that HMACs a caller-chosen string without a domain tag (today: the pipeline's
    `query_hmac = hmac_hex(audit_key, query)`, readable by auditors) yields a valid chain hash for a crafted
    "query" — letting an insider with file access forge rows. A domain tag on the query HMAC closes it."""
    prev = genesis_hash("acme")
    forged = build_body(event_fields(ev(actor="mallory", event_type="acl_change")), 1)
    crafted_query = prev + "\x1f" + forged
    assert len(crafted_query) < 500  # fits api.max_query_chars
    assert hmac_hex(KEY, crafted_query) == chain_hash(KEY, prev, forged)  # the hazard
    tagged = hmac_hex(KEY, "warden/v1/query", crafted_query)  # the proposed fix
    assert tagged != chain_hash(KEY, prev, forged)
