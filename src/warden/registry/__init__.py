"""Authoritative document registry (SQLite) + transactional-outbox processor."""

from warden.registry.outbox import DefaultOutboxProcessor
from warden.registry.sqlite_registry import SqliteRegistry

__all__ = ["DefaultOutboxProcessor", "SqliteRegistry"]
