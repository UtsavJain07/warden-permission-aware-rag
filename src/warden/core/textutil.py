"""Small shared text helpers and constants (frozen)."""

from __future__ import annotations

import hashlib
import hmac
import re
import unicodedata

from warden.core.hashing import canonical_json, sha256_hex

# The ONE refusal string. A model refusal AND a guard-blocked answer are both returned as exactly this text,
# with refused=True and no citations — byte-identical, so a block can't be used as an existence oracle.
REFUSAL_TEXT = "I can't answer that from the documents available to you."
# The model is told to output exactly this sentinel when the context doesn't answer the question.
REFUSAL_SENTINEL = "NO_ANSWER_IN_CONTEXT"

_WS = re.compile(r"\s+")
_EDGE_PUNCT = re.compile(r"^[\s\W_]+|[\s\W_]+$")


def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def normalize_query(q: str) -> str:
    """Cache-key normalization: NFC, casefold, collapse whitespace, strip edge punctuation."""
    s = _WS.sub(" ", nfc(q).casefold()).strip()
    return _EDGE_PUNCT.sub("", s)


def hmac_hex(key: str, *parts: str) -> str:
    msg = "\x1f".join(parts).encode("utf-8")
    return hmac.new(key.encode("utf-8"), msg, hashlib.sha256).hexdigest()


def answer_cache_key(
    *,
    namespace: str,
    tenant_id: str,
    acl_epoch: int,
    visibility_fp: str,
    policy_version: str,
    prompt_version: str,
    model: str,
    top_k: int,
    normalized_query: str,
) -> str:
    """wd:{ns}:ans:{tenant}:{epoch}:{fp32}:{sha256(params)[:32]}. Every output-affecting option is in the key."""
    params = sha256_hex(
        canonical_json(
            {"pv": policy_version, "gv": prompt_version, "m": model, "k": top_k, "q": normalized_query}
        )
    )[:32]
    return f"wd:{namespace}:ans:{tenant_id}:{acl_epoch}:{visibility_fp[:32]}:{params}"


def snippet(text: str, n: int = 240) -> str:
    t = _WS.sub(" ", text).strip()
    return t if len(t) <= n else t[: n - 1].rstrip() + "…"
