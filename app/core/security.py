"""API-key authentication.

Every protected request must send an `X-API-Key` header. The server never stores
the keys themselves, only their SHA-256 hashes, in the API_KEYS setting:

    API_KEYS=alice:admin:<sha256 hex>,bob:user:<sha256 hex>

Each entry is `user_id:role:hash`. Roles are "admin" (may ingest documents) and
"user" (may search and chat). Generate a key and its entry with:

    python -m scripts.create_api_key <user_id> [admin|user]

Plain SHA-256 (rather than bcrypt) is appropriate here because the keys are long
random tokens, not human-chosen passwords, so they cannot be brute-forced.
"""

import hashlib
import logging
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Annotated, Literal

from fastapi import Depends, HTTPException, Security, status
from fastapi.security import APIKeyHeader

from app.core.config import settings

logger = logging.getLogger(__name__)

Role = Literal["admin", "user"]
_ROLES: tuple[Role, ...] = ("admin", "user")

# user_id becomes part of the conversation-memory key ("<user_id>:<thread_id>"),
# so it is restricted to characters that cannot contain the ":" separator.
_USER_ID_PATTERN = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
_HASH_PATTERN = re.compile(r"^[0-9a-f]{64}$")

api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


@dataclass(frozen=True)
class Principal:
    """The authenticated caller of a request."""

    user_id: str
    role: Role

    @property
    def is_admin(self) -> bool:
        return self.role == "admin"


def hash_api_key(api_key: str) -> str:
    """SHA-256 hex digest of a key: what gets stored in API_KEYS."""
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()


@lru_cache(maxsize=4)
def parse_api_keys(raw: str) -> dict[str, Principal]:
    """Parses the API_KEYS setting into {key_hash: Principal}.
    Raises ValueError on any malformed entry so a typo fails at startup,
    not silently at request time. Cached per distinct raw string."""
    keys: dict[str, Principal] = {}
    for entry in filter(None, (e.strip() for e in raw.split(","))):
        parts = entry.split(":")
        if len(parts) != 3:
            raise ValueError(f"API_KEYS entry must be 'user_id:role:sha256', got {len(parts)} part(s)")
        user_id, role, key_hash = (p.strip() for p in parts)
        if not _USER_ID_PATTERN.match(user_id):
            raise ValueError(f"API_KEYS: invalid user_id {user_id!r} (allowed: letters, digits, _ . -)")
        if role not in _ROLES:
            raise ValueError(f"API_KEYS: invalid role {role!r} for user {user_id!r} (use 'admin' or 'user')")
        key_hash = key_hash.lower()
        if not _HASH_PATTERN.match(key_hash):
            raise ValueError(f"API_KEYS: hash for user {user_id!r} must be 64 hex characters (SHA-256)")
        if key_hash in keys:
            raise ValueError(f"API_KEYS: duplicate key hash for user {user_id!r}")
        keys[key_hash] = Principal(user_id=user_id, role=role)  # type: ignore[arg-type]  # role checked above
    return keys


def validate_api_key_config() -> None:
    """Called once at startup: fails fast on a malformed API_KEYS value and warns
    if none are configured (in which case every protected route returns 401)."""
    keys = parse_api_keys(settings.API_KEYS)
    if not keys:
        logger.warning("API_KEYS is empty: all protected endpoints will reject every request.")


_UNAUTHORIZED = HTTPException(
    status_code=status.HTTP_401_UNAUTHORIZED,
    detail="Missing or invalid API key",
    headers={"WWW-Authenticate": "ApiKey"},
)


async def get_current_user(api_key: Annotated[str | None, Security(api_key_header)]) -> Principal:
    """FastAPI dependency: resolves the X-API-Key header to a Principal or raises 401."""
    if not api_key:
        raise _UNAUTHORIZED
    principal = parse_api_keys(settings.API_KEYS).get(hash_api_key(api_key))
    if principal is None:
        raise _UNAUTHORIZED
    return principal


async def require_admin(user: Annotated[Principal, Depends(get_current_user)]) -> Principal:
    """FastAPI dependency: like get_current_user, but only admins pass (else 403)."""
    if not user.is_admin:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Admin API key required")
    return user


# Shorthands for route signatures, e.g. `async def route(user: CurrentUser): ...`
CurrentUser = Annotated[Principal, Depends(get_current_user)]
AdminUser = Annotated[Principal, Depends(require_admin)]
