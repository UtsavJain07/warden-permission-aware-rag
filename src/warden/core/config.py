"""Typed configuration.

Layering (lowest → highest priority):
  config/settings.yaml → config/profiles/<profile>.yaml → config/limits.yaml → `overrides` argument
  → environment variables / .env (prefix WD_, nested delimiter "__").
API keys are read from GROQ_API_KEY / GEMINI_API_KEY (no prefix). Secrets (>= 32 chars, NO defaults):
WD_JWT_SECRET (token signing), WD_AUDIT_KEY (audit HMAC chain + query HMAC), WD_FP_KEY (visibility fingerprints),
WD_OPS_TOKEN (/metrics). `make secrets` generates them into .env.
"""

from __future__ import annotations

import os
from datetime import date
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import AliasChoices, BaseModel, Field, SecretStr
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict

from warden.core.errors import ConfigError

Effort = Literal["low", "medium", "high"]


# --------------------------------------------------------------------------- LLM (ported from TokenWise)
class ProviderCfg(BaseModel):
    name: str
    kind: Literal["openai_compat"] = "openai_compat"
    base_url: str
    api_key_env: str
    sends_ratelimit_headers: bool = False
    max_tokens_param: Literal["max_tokens", "max_completion_tokens"] = "max_tokens"
    connect_timeout_s: float = 5.0


class ModelCfg(BaseModel):
    alias: str  # label-safe key used everywhere in our code, e.g. "gpt-oss-20b"
    id: str  # provider model id, e.g. "openai/gpt-oss-20b"
    provider: str
    supports_reasoning_effort: bool = False
    effort_map: dict[str, str | None] = {}
    supports_system_role: bool = True
    supports_stream_usage: bool = True
    strip_thinking: bool = False
    json_mode: Literal["json_schema", "json_object", "prompt"] = "json_object"
    extra_body: dict[str, Any] = {}
    timeout_s: float = 60.0
    prompt_overhead_tokens: int = 0
    per_message_overhead_tokens: int = 0
    token_estimate_ratio: float = 1.0


class LimitCfg(BaseModel):
    rpm: int | None = None
    tpm: int | None = None
    rpd: int | None = None
    tpd: int | None = None
    daily_reset: Literal["utc_midnight", "pacific_midnight"] = "utc_midnight"
    source: str = ""
    measured_on: date | None = None


class LimiterCfg(BaseModel):
    max_queue_wait_s: float = 20.0
    safety_factor: float = 1.1


class RetryCfg(BaseModel):
    max_attempts: int = 4
    base_delay_s: float = 0.5
    max_delay_s: float = 8.0
    max_total_wait_s: float = 30.0


class FailoverCfg(BaseModel):
    chains: dict[str, list[str]] = {}  # model alias -> ordered fallback aliases


class GenerationCfg(BaseModel):
    answer_model: str = "gpt-oss-20b"
    reasoning_effort: Effort | None = "low"
    max_tokens: int = 900
    prompt_version: str = "g1"


# --------------------------------------------------------------------------- corpus / ingest / retrieval
class CorpusCfg(BaseModel):
    spec_path: Path = Path("data/corpus/spec.yaml")
    docs_dir: Path = Path("data/corpus/docs")  # rendered markdown: <docs_dir>/<tenant>/<folder>/<doc_id>.md
    render_mode: Literal["template", "prose"] = "template"
    prose_model: str = "gemini-3.5-flash-lite"
    prose_fallback_model: str = "gpt-oss-20b"
    prose_max_calls: int = 70
    generator_version: str = "gen1"


class ChunkingCfg(BaseModel):
    tokenizer: str = "o200k_base"
    target_tokens: int = 280
    max_tokens: int = 360
    overlap_ratio: float = 0.15


class RetrievalCfg(BaseModel):
    embed_model: str = "BAAI/bge-small-en-v1.5"
    dim: int = 384
    query_prefix: str = "Represent this sentence for searching relevant passages: "
    pooled_collection: str = "warden_pooled"
    silo_collection_prefix: str = "warden_silo"  # siloed tenant t → f"{prefix}_{t}"
    top_k: int = 5
    overfetch: int = 10  # fetch top_k + overfetch from the index, recheck, then trim to top_k
    hnsw_m: int = 16
    hnsw_ef_construct: int = 128
    search_ef: int = 128
    context_token_budget: int = 1800


# --------------------------------------------------------------------------- security
class JwtCfg(BaseModel):
    issuer: str = "warden"
    audience: str = "warden-api"
    ttl_s: int = Field(default=900, ge=30, le=3600)
    algorithm: Literal["HS256"] = "HS256"
    leeway_s: int = Field(default=5, ge=0, le=30)


class AuthCfg(BaseModel):
    policy_version: str = "p1"
    demo_login_enabled: bool = (
        False  # honoured ONLY via Settings.demo_login_allowed() (local+loopback, or test)
    )
    jwt: JwtCfg = JwtCfg()


class RegistryCfg(BaseModel):
    path: Path = Path("data/registry.sqlite")
    directory_path: Path = Path("data/directory.sqlite")


class AuditCfg(BaseModel):
    path: Path = Path("data/audit.sqlite")
    checkpoint_path: Path = Path("data/audit_checkpoints.jsonl")
    store_query_text: bool = (
        False  # False → store HMAC(WD_AUDIT_KEY, query) + length only (separation of duties)
    )
    max_candidates_logged: int = 20


class CacheCfg(BaseModel):
    enabled: bool = True
    ttl_s: int = 24 * 3600
    namespace: str = "live"
    min_answer_chars: int = 20


# --------------------------------------------------------------------------- serving
class ApiCfg(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8100
    max_query_chars: int = 500
    web_dir: Path = Path("web")


class ObservabilityCfg(BaseModel):
    log_json: bool = True
    metrics_enabled: bool = True


class SecevalCfg(BaseModel):
    results_dir: Path = Path("results")
    live_max_calls: int = 60


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="WD_",
        env_nested_delimiter="__",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    profile: Literal["local", "test"] = "local"
    groq_api_key: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("GROQ_API_KEY", "WD_GROQ_API_KEY")
    )
    gemini_api_key: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("GEMINI_API_KEY", "WD_GEMINI_API_KEY")
    )
    jwt_secret: SecretStr | None = Field(default=None, validation_alias=AliasChoices("WD_JWT_SECRET"))
    audit_key: SecretStr | None = Field(default=None, validation_alias=AliasChoices("WD_AUDIT_KEY"))
    fp_key: SecretStr | None = Field(default=None, validation_alias=AliasChoices("WD_FP_KEY"))
    ops_token: SecretStr | None = Field(default=None, validation_alias=AliasChoices("WD_OPS_TOKEN"))
    redis_url: str = "redis://localhost:6389/0"
    qdrant_url: str = "http://localhost:6343"

    providers: dict[str, ProviderCfg]
    models: dict[str, ModelCfg]
    limits: dict[str, LimitCfg] = {}
    limiter: LimiterCfg = LimiterCfg()
    retry: RetryCfg = RetryCfg()
    failover: FailoverCfg = FailoverCfg()
    generation: GenerationCfg = GenerationCfg()
    corpus: CorpusCfg = CorpusCfg()
    chunking: ChunkingCfg = ChunkingCfg()
    retrieval: RetrievalCfg = RetrievalCfg()
    auth: AuthCfg = AuthCfg()
    registry: RegistryCfg = RegistryCfg()
    audit: AuditCfg = AuditCfg()
    cache: CacheCfg = CacheCfg()
    api: ApiCfg = ApiCfg()
    observability: ObservabilityCfg = ObservabilityCfg()
    seceval: SecevalCfg = SecevalCfg()

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        # Environment beats YAML (which arrives through init kwargs).
        return env_settings, dotenv_settings, init_settings, file_secret_settings

    # ---- helpers -------------------------------------------------------
    def model(self, alias: str) -> ModelCfg:
        try:
            return self.models[alias]
        except KeyError as e:
            raise ConfigError(f"unknown model alias {alias!r}") from e

    def provider_for(self, alias: str) -> ProviderCfg:
        m = self.model(alias)
        try:
            return self.providers[m.provider]
        except KeyError as e:
            raise ConfigError(f"model {alias!r} references unknown provider {m.provider!r}") from e

    def limit(self, alias: str) -> LimitCfg:
        return self.limits.get(alias, LimitCfg())

    def api_key_for(self, alias: str) -> str | None:
        env = self.provider_for(alias).api_key_env
        secret = {"GROQ_API_KEY": self.groq_api_key, "GEMINI_API_KEY": self.gemini_api_key}.get(env)
        if secret is not None:
            return secret.get_secret_value()
        return os.environ.get(env)

    def _require(self, name: str, v: SecretStr | None) -> str:
        if v is None or len(v.get_secret_value()) < 32:
            raise ConfigError(f"{name} must be set (>= 32 chars). Run `make secrets`.")
        return v.get_secret_value()

    def require_jwt_secret(self) -> str:
        return self._require("WD_JWT_SECRET", self.jwt_secret)

    def require_audit_key(self) -> str:
        return self._require("WD_AUDIT_KEY", self.audit_key)

    def require_fp_key(self) -> str:
        return self._require("WD_FP_KEY", self.fp_key)

    def require_ops_token(self) -> str:
        return self._require("WD_OPS_TOKEN", self.ops_token)

    def demo_login_allowed(self) -> bool:
        """Demo login (mint a token for any directory user) is a local-only convenience.
        Allowed iff enabled AND (profile == "test" OR (profile == "local" AND bound to loopback))."""
        if not self.auth.demo_login_enabled:
            return False
        if self.profile == "test":
            return True
        return self.profile == "local" and self.api.host in {"127.0.0.1", "localhost", "::1"}

    def silo_collection(self, tenant_id: str) -> str:
        return f"{self.retrieval.silo_collection_prefix}_{tenant_id}"


def deep_merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge `over` into a copy of `base` (dicts merge, everything else replaces)."""
    out = dict(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    data = yaml.safe_load(path.read_text()) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path} must contain a mapping")
    return data


def load_settings(
    profile: str | None = None,
    config_dir: Path | str = Path("config"),
    overrides: dict[str, Any] | None = None,
) -> Settings:
    config_dir = Path(config_dir)
    profile = profile or os.environ.get("WD_PROFILE", "local")
    merged = _read_yaml(config_dir / "settings.yaml")
    prof_path = config_dir / "profiles" / f"{profile}.yaml"
    if not prof_path.exists():
        raise ConfigError(f"unknown profile {profile!r} (no {prof_path})")
    merged = deep_merge(merged, _read_yaml(prof_path))
    merged = deep_merge(merged, _read_yaml(config_dir / "limits.yaml"))
    if overrides:
        merged = deep_merge(merged, overrides)
    merged["profile"] = profile
    return Settings(**merged)
