#!/usr/bin/env python3
"""Generates a new API key for a user.

Prints the key (give it to the user; it is shown only once and never stored)
and the `user_id:role:sha256` entry to append to API_KEYS in `.env`. Works
before `.env` exists. Run from the project root:

  python -m scripts.create_api_key <user_id> [admin|user]
"""

import argparse
import secrets

from app.core import security


def make_key() -> str:
    """Returns a new 256-bit random, URL-safe key."""
    return secrets.token_urlsafe(32)


def key_entry(user_id: str, role: str, api_key: str) -> str:
    """Returns the API_KEYS entry for a key, hashed like the server does."""
    return f"{user_id}:{role}:{security.hash_api_key(api_key)}"


def main() -> None:
    """Parses the arguments and prints a new key with its entry."""
    parser = argparse.ArgumentParser(
        description="Generate an API key for the Enterprise AI Co-Pilot."
    )
    parser.add_argument("user_id", help="letters, digits, _ . - (max 64 chars)")
    parser.add_argument(
        "role", nargs="?", default="user", choices=["admin", "user"]
    )
    args = parser.parse_args()

    if not security.USER_ID_PATTERN.match(args.user_id):
        parser.error(
            "user_id may only contain letters, digits, '_', '.' and '-' "
            "(max 64 chars)"
        )

    api_key = make_key()
    print(
        f"API key for {args.user_id!r} ({args.role}). "
        "Shown once only, store it safely:\n"
    )
    print(f"    {api_key}\n")
    print("Add this entry to API_KEYS in .env (comma-separate entries):\n")
    print(f"    {key_entry(args.user_id, args.role, api_key)}\n")
    print("Then restart the app. Send the key in the X-API-Key header.")


if __name__ == "__main__":
    main()
