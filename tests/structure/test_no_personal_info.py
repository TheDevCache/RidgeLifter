"""Nothing that identifies a person goes into the repository (user, 2026-10-10: strip personal information before anything is uploaded).

Scans every file git would track (the .gitignore applies) for: e-mail addresses, home-folder paths of a real user name, absolute paths on this machine or the build sandbox, and
secret-looking tokens. Names of people are not written here (this file is public too): put them, one per line, in `tests/pii_names.local.txt`, which is git-ignored, and they are
scanned for as well. Pure Python, no engine needed.
"""

from __future__ import annotations

import fnmatch
import re
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

SKIP_DIRS = {".git", "node_modules", "__pycache__", "out", "projects", "references", "_backups", "_to_delete", ".pytest_cache", ".ruff_cache", "mesh_rebuild", "v5_build", "v6_apply"}
SKIP_FILES = {"package-lock.json", "data_root.txt"}  # data_root.txt is local-only (git-ignored) and holds this machine's data folder
TEXT_SUFFIXES = {".py", ".ts", ".js", ".css", ".html", ".json", ".md", ".txt", ".toml", ".bat", ".ini", ".cfg", ".yml", ".yaml", ".lock", ".svg", ".map"}

EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
ALLOWED_EMAIL_DOMAINS = {"example.com", "example.org", "example.invalid", "users.noreply.github.com", "anthropic.com"}
ALLOWED_EMAILS = {"noreply@example.invalid", "noreply@anthropic.com"}
USER_PATHS = [
    re.compile(r"[A-Za-z]:\\Users\\([^\\/\s\"'<>%]+)", re.I),
    re.compile(r"/Users/([^/\s\"'<>]+)"),
    re.compile(r"/home/([^/\s\"'<>]+)"),
]
PLACEHOLDER_USERS = {"yourname", "you", "user", "username", "name", "public", "default", "<user>", "%username%", "example", "me", "someone", "your_name"}
MACHINE_PATHS = [re.compile(r"/sessions/[A-Za-z0-9_-]+"), re.compile(r"/mnt/user-data/uploads/[A-Za-z]"), re.compile(r"\b[D-Z]:\\Projects\\", re.I)]
SECRETS = [re.compile(r"ghp_[A-Za-z0-9]{20,}"), re.compile(r"github_pat_[A-Za-z0-9_]{20,}"), re.compile(r"sk-[A-Za-z0-9]{20,}"), re.compile(r"AKIA[0-9A-Z]{16}"), re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")]


def _files() -> list[Path]:
    try:
        out = subprocess.run(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"], cwd=REPO, capture_output=True, check=True).stdout
        names = [n for n in out.decode("utf-8", "replace").split("\0") if n]
        return [REPO / n for n in names if (REPO / n).is_file()]
    except Exception:  # noqa: BLE001: no git here (or not a repository): walk the folder with the same skips
        res = []
        for p in REPO.rglob("*"):
            if p.is_file() and not (set(p.relative_to(REPO).parts) & SKIP_DIRS):
                res.append(p)
        return res


def _private_names() -> list[str]:
    f = REPO / "tests" / "pii_names.local.txt"
    if not f.exists():
        return []
    return [ln.strip() for ln in f.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.startswith("#")]


def scan(files: list[Path] | None = None) -> list[str]:
    found: list[str] = []
    names = _private_names()
    name_res = [re.compile(r"(?<![A-Za-z])" + re.escape(n) + r"(?![a-z])", re.I) for n in names]
    for p in files if files is not None else _files():
        rel = p.relative_to(REPO).as_posix()
        if p.name in SKIP_FILES or p.name.endswith(".local.txt") or p == Path(__file__).resolve() or (set(p.relative_to(REPO).parts) & SKIP_DIRS):  # this file holds the patterns themselves
            continue
        if p.suffix.lower() not in TEXT_SUFFIXES and p.suffix != "":
            continue
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for i, line in enumerate(text.splitlines(), 1):
            if len(line) > 4000:  # minified bundles: scanned in chunks below
                chunks = [line[j : j + 2000] for j in range(0, len(line), 1900)]
            else:
                chunks = [line]
            for ch in chunks:
                for m in EMAIL.finditer(ch):
                    addr = m.group(0).lower()
                    if addr in ALLOWED_EMAILS or addr.split("@")[1] in ALLOWED_EMAIL_DOMAINS:
                        continue
                    if re.search(r"\.(png|jpg|jpeg|gif|svg|webp|woff2?|css|js)$", addr):  # asset names like icon@2x.png
                        continue
                    found.append(f"{rel}:{i}: e-mail address {addr}")
                for rx in USER_PATHS:
                    for m in rx.finditer(ch):
                        if m.group(1).lower() not in PLACEHOLDER_USERS:
                            found.append(f"{rel}:{i}: home-folder path of user {m.group(1)!r}")
                for rx in MACHINE_PATHS:
                    if rx.search(ch):
                        found.append(f"{rel}:{i}: absolute path on a private machine or sandbox")
                for rx in SECRETS:
                    if rx.search(ch):
                        found.append(f"{rel}:{i}: secret-looking token")
                for n, rx in zip(names, name_res):
                    if rx.search(ch):
                        found.append(f"{rel}:{i}: private name from pii_names.local.txt ({n[:1]}...)")
    return found


def test_no_personal_information_in_tracked_files():
    found = scan()
    assert not found, "personal information would be published:\n" + "\n".join(found[:40])


def test_the_local_names_file_is_git_ignored():
    gi = (REPO / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert any(fnmatch.fnmatch("tests/pii_names.local.txt", ln.strip().rstrip("/")) or ln.strip() == "*.local.txt" for ln in gi)


def test_commit_identity_is_not_a_person():
    """The repository's own author config, when there is one, must be the neutral identity (a real name or address in the commit history would be published with the code)."""
    try:
        name = subprocess.run(["git", "config", "--local", "user.name"], cwd=REPO, capture_output=True).stdout.decode().strip()
        mail = subprocess.run(["git", "config", "--local", "user.email"], cwd=REPO, capture_output=True).stdout.decode().strip()
    except Exception:  # noqa: BLE001: no git
        return
    if mail:
        assert mail.split("@")[-1] in ALLOWED_EMAIL_DOMAINS, f"the repository author address {mail!r} is not a noreply address"
