"""Helpers shared by the provider clients (ported from TokenWise's `tokenwise.llm._common`)."""

from __future__ import annotations

import os
import re

from warden.core.config import ProviderCfg, Settings
from warden.core.models import ChatMessage, LLMRequest

_THINK_BLOCK = re.compile(r"<(thought|think|thinking)>(.*?)</\1>", re.DOTALL | re.IGNORECASE)
_STRAY_TAG = re.compile(r"</?(thought|think|thinking)>", re.IGNORECASE)
_TAGS = ("<think>", "<thought>", "<thinking>", "</think>", "</thought>", "</thinking>")
_OPEN = re.compile(r"<(thought|think|thinking)>", re.IGNORECASE)


def api_key_for_provider(settings: Settings, provider: ProviderCfg) -> str | None:
    secret = {"GROQ_API_KEY": settings.groq_api_key, "GEMINI_API_KEY": settings.gemini_api_key}.get(
        provider.api_key_env
    )
    if secret is not None:
        return secret.get_secret_value()
    return os.environ.get(provider.api_key_env)


def merged_messages(req: LLMRequest, supports_system_role: bool) -> list[ChatMessage]:
    """When the model has no system role, prepend the system text to the first user turn."""
    if supports_system_role:
        return list(req.messages)
    system = "\n\n".join(m.content for m in req.messages if m.role == "system")
    rest = [m for m in req.messages if m.role != "system"]
    if not system:
        return rest
    for i, m in enumerate(rest):
        if m.role == "user":
            rest[i] = ChatMessage(role="user", content=f"{system}\n\n{m.content}")
            return rest
    return [ChatMessage(role="user", content=system), *rest]


def strip_thinking(text: str) -> str:
    """Remove <thought>/<think>/<thinking> blocks (Qwen) and any stray unmatched tags."""
    s = _THINK_BLOCK.sub("", text)
    s = _STRAY_TAG.sub("", s)
    return s.strip()


def thinking_text(text: str) -> str | None:
    """Content of <think>/<thought> blocks, if any."""
    parts = [m.group(2).strip() for m in _THINK_BLOCK.finditer(text)]
    joined = "\n".join(p for p in parts if p)
    return joined or None


class ThinkFilter:
    """Streaming equivalent of `strip_thinking`: suppresses <think>…</think> blocks (tags may be split
    across chunks), removes stray tags, and drops leading whitespace before the first visible text."""

    def __init__(self) -> None:
        self._buf = ""
        self._in_think = False
        self._close = ""
        self._started = False
        self.thought: list[str] = []

    @staticmethod
    def _partial_tag_start(s: str) -> int:
        """Index of a trailing '<…' that could still become a think tag, else -1."""
        lt = s.rfind("<")
        if lt < 0:
            return -1
        tail = s[lt:].lower()
        return lt if any(t.startswith(tail) and t != tail for t in _TAGS) else -1

    def _emit(self, text: str) -> str:
        text = _STRAY_TAG.sub("", text)
        if not self._started:
            text = text.lstrip()
            if text:
                self._started = True
        return text

    def feed(self, s: str) -> str:
        self._buf += s
        out: list[str] = []
        while self._buf:
            if self._in_think:
                idx = self._buf.lower().find(self._close)
                if idx < 0:
                    keep = 0
                    for k in range(min(len(self._close) - 1, len(self._buf)), 0, -1):
                        if self._close.startswith(self._buf[-k:].lower()):
                            keep = k
                            break
                    self.thought.append(self._buf[: len(self._buf) - keep])
                    self._buf = self._buf[len(self._buf) - keep :]
                    break
                self.thought.append(self._buf[:idx])
                self._buf = self._buf[idx + len(self._close) :]
                self._in_think = False
                continue
            m = _OPEN.search(self._buf)
            if m:
                out.append(self._buf[: m.start()])
                self._close = f"</{m.group(1).lower()}>"
                self._in_think = True
                self._buf = self._buf[m.end() :]
                continue
            cut = self._partial_tag_start(self._buf)
            if cut >= 0:
                out.append(self._buf[:cut])
                self._buf = self._buf[cut:]
            else:
                out.append(self._buf)
                self._buf = ""
            break
        return self._emit("".join(out))

    def flush(self) -> str:
        buf, self._buf = self._buf, ""
        if self._in_think:
            self.thought.append(buf)
            return ""
        return self._emit(buf)

    @property
    def thinking(self) -> str | None:
        t = "".join(self.thought).strip()
        return t or None
