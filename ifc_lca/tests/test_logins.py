"""Logins: a company gets in with its own password and sees only what was granted to it."""
import pytest

from tools import logins


@pytest.fixture(autouse=True)
def database(tmp_path, monkeypatch):
    monkeypatch.setenv("MEP_LOGINS_DB", str(tmp_path / "logins.db"))


def test_login_and_wrong_password():
    logins.add_company("acme")
    password = logins.add_login("anna", "acme")
    assert logins.check("anna", password) == "acme"
    assert logins.check("anna", "wrong") is None
    assert logins.check("nobody", password) is None


def test_only_a_hash_is_stored():
    logins.add_company("acme")
    password = logins.add_login("anna", "acme")
    assert password.encode() not in logins.path().read_bytes()


def test_a_new_password_replaces_the_old():
    logins.add_company("acme")
    old = logins.add_login("anna", "acme")
    new = logins.reset("anna")
    assert logins.check("anna", old) is None and logins.check("anna", new) == "acme"


def test_companies_see_only_their_own_runs():
    for name in ("acme", "beta", "other"):
        logins.add_company(name)
    logins.grant("acme", "pack_a", "run_1")
    logins.grant("beta", "pack_b", "run_9")
    assert logins.granted("acme") == [("pack_a", "run_1")]
    assert logins.granted("beta") == [("pack_b", "run_9")]
    assert logins.granted("other") == []
    logins.revoke("acme", "pack_a", "run_1")
    assert logins.granted("acme") == []


def test_a_login_needs_a_known_company():
    with pytest.raises(Exception):
        logins.add_login("anna", "unknown")


def test_results_page_asks_for_a_login_before_it_reads_a_run():
    page = (logins.Path(__file__).resolve().parents[2] / "app" / "pages" / "3_Results.py").read_text(encoding="utf-8")
    assert page.index("c.login_gate()") < page.index("c.run_dir(pack, tag)")
