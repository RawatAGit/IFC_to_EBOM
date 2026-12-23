"""Who may see which results: companies, their logins and the runs granted to them.

usage: python tools/logins.py list
       python tools/logins.py add-company NAME
       python tools/logins.py add-login USER COMPANY         (prints the new password once)
       python tools/logins.py reset USER                     (prints a new password once)
       python tools/logins.py remove USER
       python tools/logins.py grant COMPANY PACK TAG
       python tools/logins.py revoke COMPANY PACK TAG

The database remains outside this folder, so agents and backups of the project never hold it (MEP_LOGINS_DB overrides the path).
Only password hashes are stored. A company sees only the runs granted to it.
"""
from __future__ import annotations

import os
import secrets
import sqlite3
import sys
from pathlib import Path

from argon2 import PasswordHasher
from argon2.exceptions import VerificationError, InvalidHashError

HASHER = PasswordHasher()
TABLES = """
create table if not exists companies (name text primary key);
create table if not exists logins (user text primary key, company text not null references companies(name), hash text not null);
create table if not exists grants (company text not null references companies(name), pack text not null, tag text not null,
                                   primary key (company, pack, tag));
"""


def path() -> Path:
    return Path(os.environ.get("MEP_LOGINS_DB") or Path.home() / ".config" / "mep_demo" / "logins.db")


def db() -> sqlite3.Connection:
    p = path()
    p.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    con = sqlite3.connect(p)
    con.execute("pragma foreign_keys = on")
    con.executescript(TABLES)
    p.chmod(0o600)
    return con


def add_company(name: str) -> None:
    with db() as con:
        con.execute("insert or ignore into companies values (?)", (name,))


def add_login(user: str, company: str) -> str:
    password = secrets.token_urlsafe(12)
    with db() as con:
        con.execute("insert into logins values (?, ?, ?)", (user, company, HASHER.hash(password)))
    return password


def reset(user: str) -> str:
    password = secrets.token_urlsafe(12)
    with db() as con:
        if not con.execute("update logins set hash = ? where user = ?", (HASHER.hash(password), user)).rowcount:
            raise SystemExit(f"no login {user}")
    return password


def remove(user: str) -> None:
    with db() as con:
        con.execute("delete from logins where user = ?", (user,))


def grant(company: str, pack: str, tag: str) -> None:
    with db() as con:
        con.execute("insert or ignore into grants values (?, ?, ?)", (company, pack, tag))


def revoke(company: str, pack: str, tag: str) -> None:
    with db() as con:
        con.execute("delete from grants where company = ? and pack = ? and tag = ?", (company, pack, tag))


def check(user: str, password: str) -> str | None:
    """The company of a correct login, else None."""
    row = db().execute("select company, hash from logins where user = ?", (user.strip(),)).fetchone()
    try:
        return row[0] if row and HASHER.verify(row[1], password) else None
    except (VerificationError, InvalidHashError):
        return None


def granted(company: str) -> list[tuple[str, str]]:
    return db().execute("select pack, tag from grants where company = ? order by pack, tag", (company,)).fetchall()


def show() -> None:
    con = db()
    for (name,) in con.execute("select name from companies order by name").fetchall():
        users = [u for (u,) in con.execute("select user from logins where company = ? order by user", (name,))]
        print(f"{name}: logins {users or 'none'}, runs {granted(name) or 'none'}")


def main(argv: list[str]) -> None:
    cmd, *a = argv or ["list"]
    if cmd == "list":
        show()
    elif cmd in ("add-login", "reset"):
        print((add_login if cmd == "add-login" else reset)(*a))
    else:
        {"add-company": add_company, "remove": remove, "grant": grant, "revoke": revoke}[cmd](*a)


if __name__ == "__main__":
    main(sys.argv[1:])
