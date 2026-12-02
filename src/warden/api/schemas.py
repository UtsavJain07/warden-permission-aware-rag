"""API-only request/response models. Request bodies use extra="forbid" (identity can never be smuggled in)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from warden.core.models import check_id


class ErrorBody(BaseModel):
    type: str
    request_id: str | None = None
    # 422 only: [{"loc": [...], "type": "..."}] — never input values or messages
    fields: list[dict[str, Any]] | None = None


class ErrorResponse(BaseModel):
    error: ErrorBody


class DemoLoginRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tenant_id: str = Field(min_length=1, max_length=80)
    user_id: str = Field(min_length=1, max_length=80)

    @field_validator("tenant_id", "user_id")
    @classmethod
    def _ids(cls, v: str) -> str:
        return check_id(v)


class DemoUserView(BaseModel):
    user_id: str
    display_name: str
    title: str = ""
    active: bool = True


class DemoTenantView(BaseModel):
    tenant_id: str
    name: str
    tenancy: str
    industry: str = ""
    users: list[DemoUserView] = []


class DemoUsersResponse(BaseModel):
    tenants: list[DemoTenantView]


class LoginUser(BaseModel):
    user_id: str
    tenant_id: str
    display_name: str
    title: str = ""


class DemoLoginResponse(BaseModel):
    token: str
    token_type: str = "bearer"
    expires_in: int
    user: LoginUser


class Capabilities(BaseModel):
    admin: bool  # may manage ACLs / delete docs in their own tenant
    audit: bool  # may read + verify their tenant's audit chain


class MeResponse(BaseModel):
    """The caller's OWN attributes (Principal.access_summary) — nothing about other users or documents."""

    user_id: str
    tenant_id: str
    display_name: str
    tenant_name: str
    tenancy: str
    access: dict[str, Any]
    capabilities: Capabilities


class HealthResponse(BaseModel):
    status: str
    checks: dict[str, Any] | None = None  # only with the ops token
