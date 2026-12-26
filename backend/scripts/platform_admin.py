"""
Make an existing account a platform admin (approves accounts, sees the System page):

    python -m scripts.platform_admin you@example.com
"""

import argparse
import sys

from app.core.errors import NotFound
from app.db.session import get_sessionmaker
from app.services import accounts


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m scripts.platform_admin")
    parser.add_argument("email")
    args = parser.parse_args(argv)
    with get_sessionmaker()() as db:
        try:
            user = accounts.make_platform_admin(db, args.email)
        except NotFound:
            print(f"No account with the email {args.email}", file=sys.stderr)
            return 1
        db.commit()
        print(f"{user.email} is now a platform admin")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
