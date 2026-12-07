"""
backend/scripts/set_admin.py — Promote (or demote) a local user's RBAC role in Postgres.

Usage:
    cd backend; .\.venv\Scripts\Activate.ps1
    python scripts/set_admin.py user@example.com
    python scripts/set_admin.py user@example.com --role user
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

backend_dir = Path(__file__).resolve().parent.parent
if str(backend_dir) not in sys.path:
    sys.path.insert(0, str(backend_dir))

from sqlalchemy import text  # noqa: E402

from app.db.engine import dispose_engine, get_engine  # noqa: E402


async def update_user_role(email: str, role: str) -> None:
    engine = get_engine()
    try:
        async with engine.begin() as conn:
            res = await conn.execute(
                text(
                    "UPDATE users "
                    "SET role = :role "
                    "WHERE lower(email) = lower(:email) "
                    "RETURNING id, email, name, role"
                ),
                {"role": role, "email": email.strip()},
            )
            row = res.first()
            if row is None:
                print(f"No user found in users table with email: {email}")
                sys.exit(1)
            print(f"Updated user: id={row[0]} email={row[1]} name={row[2]} role={row[3]}")
    finally:
        await dispose_engine()


def main() -> None:
    parser = argparse.ArgumentParser(description="Set a local user's RBAC role.")
    parser.add_argument("email", help="Email address of the signed-up user")
    parser.add_argument("--role", default="admin", choices=["admin", "user"])
    args = parser.parse_args()
    asyncio.run(update_user_role(args.email, args.role))


if __name__ == "__main__":
    main()
