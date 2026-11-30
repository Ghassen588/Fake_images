"""FORGESCAN administration (run on the server).

    python manage.py create-user NAME --role admin
    python manage.py reset-password NAME
    python manage.py verify-audit
    python manage.py purge              # apply the retention limits now
"""
import argparse
import getpass
import sys

from app.core import config, db
from app.services import accounts, audit, cases


def _ask_password() -> str:
    first = getpass.getpass("Password (12 characters or more): ")
    if first != getpass.getpass("Repeat: "):
        raise accounts.AccountError("The passwords do not match.")
    return first


def main() -> int:
    parser = argparse.ArgumentParser(description="FORGESCAN administration")
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("create-user")
    c.add_argument("username")
    c.add_argument("--role", choices=accounts.ROLES, default="analyst")
    r = sub.add_parser("reset-password")
    r.add_argument("username")
    sub.add_parser("verify-audit")
    sub.add_parser("purge")
    args = parser.parse_args()

    db.init()
    try:
        if args.command == "create-user":
            user = accounts.create_user(args.username, _ask_password(), args.role, "cli")
            print(f"Created {user['username']} ({user['role']}). Data folder: {config.settings.data_dir}")
        elif args.command == "reset-password":
            user = next((u for u in accounts.list_users() if u["username"].lower() == args.username.lower()), None)
            if user is None:
                raise accounts.AccountError("No such user.")
            accounts.update_user(user["id"], "cli", password=_ask_password())
            print("Password changed; the user was signed out everywhere.")
        elif args.command == "verify-audit":
            result = audit.verify()
            print(f"Audit log intact: {result['intact']} ({result['entries']} entries checked"
                  + (f", broken at entry {result['broken_at']})" if result["broken_at"] else ")"))
            return 0 if result["intact"] else 1
        elif args.command == "purge":
            print(cases.purge())
    except accounts.AccountError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
