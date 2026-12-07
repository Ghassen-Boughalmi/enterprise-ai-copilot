"""Generates a new API key for a user.

Usage (from the project root):
    python -m scripts.create_api_key <user_id> [admin|user]

Prints the key (give it to the user; it is shown only once and never stored) and
the `user_id:role:sha256` entry to append to API_KEYS in your .env file.

Deliberately does not import app settings, so it works before .env exists.
"""

import argparse
import hashlib
import re
import secrets

_USER_ID_PATTERN = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")  # same rule as app/core/security.py


def make_key() -> str:
    """A 256-bit random, URL-safe token."""
    return secrets.token_urlsafe(32)


def key_entry(user_id: str, role: str, api_key: str) -> str:
    """The API_KEYS entry for this key (must match app.core.security.hash_api_key)."""
    return f"{user_id}:{role}:{hashlib.sha256(api_key.encode('utf-8')).hexdigest()}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate an API key for the Enterprise AI Co-Pilot.")
    parser.add_argument("user_id", help="letters, digits, _ . - (max 64 chars)")
    parser.add_argument("role", nargs="?", default="user", choices=["admin", "user"])
    args = parser.parse_args()

    if not _USER_ID_PATTERN.match(args.user_id):
        parser.error("user_id may only contain letters, digits, '_', '.' and '-' (max 64 chars)")

    api_key = make_key()
    print(f"API key for '{args.user_id}' ({args.role}). Shown once only, store it safely:\n")
    print(f"    {api_key}\n")
    print("Add this entry to API_KEYS in .env (comma-separate multiple entries):\n")
    print(f"    {key_entry(args.user_id, args.role, api_key)}\n")
    print("Then restart the app. Send the key in the X-API-Key header.")


if __name__ == "__main__":
    main()
