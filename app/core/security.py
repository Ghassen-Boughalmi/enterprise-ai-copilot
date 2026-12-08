"""API-key authentication for the HTTP API.

Every protected request must send an `X-API-Key` header. The server never
stores the keys themselves, only their SHA-256 hashes, in the `api_keys`
setting (`API_KEYS` in `.env`):

    API_KEYS=alice:admin:<sha256 hex>,bob:user:<sha256 hex>

Each entry is `user_id:role:hash`. Roles are "admin" (may ingest documents)
and "user" (may search and chat). Generate a key and its entry with:

    python -m scripts.create_api_key <user_id> [admin|user]

Plain SHA-256 (rather than bcrypt) is appropriate because the keys are long
random tokens, not human-chosen passwords, so they cannot be brute-forced.

Typical usage example (in a route):

  async def route(user: security.CurrentUser) -> ...:
      ...
"""

import dataclasses
import functools
import hashlib
import logging
import re
from typing import Annotated, Literal, TypeAlias

import fastapi
from fastapi import security as fastapi_security

from app.core import config

_LOGGER = logging.getLogger(__name__)

Role: TypeAlias = Literal["admin", "user"]

# user_id becomes part of the conversation-memory key ("<user_id>:<thread>"),
# so it is restricted to characters that cannot contain the ":" separator.
USER_ID_PATTERN = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
_HASH_PATTERN = re.compile(r"^[0-9a-f]{64}$")

_API_KEY_HEADER = fastapi_security.APIKeyHeader(
    name="X-API-Key", auto_error=False
)


@dataclasses.dataclass(frozen=True)
class Principal:
    """The authenticated caller of a request.

    Attributes:
        user_id: The user's identifier from the `api_keys` setting.
        role: "admin" or "user".
    """

    user_id: str
    role: Role

    @property
    def is_admin(self) -> bool:
        """Whether this caller may use admin-only endpoints."""
        return self.role == "admin"


def hash_api_key(api_key: str) -> str:
    """Returns the SHA-256 hex digest of a key, as stored in `api_keys`."""
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()


def _parse_entry(entry: str) -> tuple[str, Principal]:
    """Parses one `user_id:role:sha256` entry into (key_hash, Principal).

    Raises:
        ValueError: The entry is malformed. The message never contains the
          hash itself.
    """
    parts = [part.strip() for part in entry.split(":")]
    if len(parts) != 3:
        raise ValueError(
            "API_KEYS entry must be 'user_id:role:sha256', "
            f"got {len(parts)} part(s)"
        )
    user_id, role, key_hash = parts
    if not USER_ID_PATTERN.match(user_id):
        raise ValueError(
            f"API_KEYS: invalid user_id {user_id!r} "
            "(allowed: letters, digits, _ . -)"
        )
    if role == "admin":
        principal = Principal(user_id=user_id, role="admin")
    elif role == "user":
        principal = Principal(user_id=user_id, role="user")
    else:
        raise ValueError(
            f"API_KEYS: invalid role {role!r} for user {user_id!r} "
            "(use 'admin' or 'user')"
        )
    key_hash = key_hash.lower()
    if not _HASH_PATTERN.match(key_hash):
        raise ValueError(
            f"API_KEYS: hash for user {user_id!r} must be 64 hex characters "
            "(SHA-256)"
        )
    return key_hash, principal


@functools.lru_cache(maxsize=4)
def parse_api_keys(raw: str) -> dict[str, Principal]:
    """Parses the `api_keys` setting.

    Results are cached per distinct `raw` string, so this is cheap to call on
    every request.

    Args:
        raw: Comma-separated `user_id:role:sha256` entries. Blank entries are
          ignored.

    Returns:
        A dict mapping each key's SHA-256 hash to its Principal.

    Raises:
        ValueError: An entry is malformed, or two entries share a key.
    """
    keys: dict[str, Principal] = {}
    for entry in raw.split(","):
        if not entry.strip():
            continue
        key_hash, principal = _parse_entry(entry)
        if key_hash in keys:
            raise ValueError(
                f"API_KEYS: duplicate key hash for user {principal.user_id!r}"
            )
        keys[key_hash] = principal
    return keys


def validate_api_key_config() -> None:
    """Checks the `api_keys` setting once at startup.

    Fails fast on a malformed value, and warns when no keys are configured
    (every protected endpoint then returns 401).

    Raises:
        ValueError: The setting is malformed.
    """
    if not parse_api_keys(config.get_settings().api_keys):
        _LOGGER.warning(
            "API_KEYS is empty: all protected endpoints will reject every "
            "request."
        )


def _unauthorized() -> fastapi.HTTPException:
    """Builds the 401 response for a missing or unknown key."""
    return fastapi.HTTPException(
        status_code=fastapi.status.HTTP_401_UNAUTHORIZED,
        detail="Missing or invalid API key",
        headers={"WWW-Authenticate": "ApiKey"},
    )


async def get_current_user(
    api_key: Annotated[str | None, fastapi.Security(_API_KEY_HEADER)],
) -> Principal:
    """FastAPI dependency that resolves the `X-API-Key` header to a caller.

    Args:
        api_key: The header value, or None if the header is missing.

    Returns:
        The caller's Principal.

    Raises:
        fastapi.HTTPException: 401, the key is missing or unknown.
    """
    if not api_key:
        raise _unauthorized()
    keys = parse_api_keys(config.get_settings().api_keys)
    principal = keys.get(hash_api_key(api_key))
    if principal is None:
        raise _unauthorized()
    return principal


async def require_admin(
    user: Annotated[Principal, fastapi.Depends(get_current_user)],
) -> Principal:
    """FastAPI dependency like `get_current_user` that only admits admins.

    Args:
        user: The authenticated caller.

    Returns:
        The caller's Principal.

    Raises:
        fastapi.HTTPException: 401 for a missing or unknown key, 403 for a
          valid key without the admin role.
    """
    if not user.is_admin:
        raise fastapi.HTTPException(
            status_code=fastapi.status.HTTP_403_FORBIDDEN,
            detail="Admin API key required",
        )
    return user


# Route-signature shorthand: `async def route(user: CurrentUser): ...`.
CurrentUser: TypeAlias = Annotated[Principal, fastapi.Depends(get_current_user)]
