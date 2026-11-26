"""Before publishing: lists what git would publish and flags anything that looks private. Run from the repository root: python scripts/release_check.py

It reads `git ls-files` (so commit or `git add` first), prints the count by folder, and exits 1 when a file name or the file content matches something private
(Gemini pictures, Tripo meshes, game-project files, backups, the local name list, personal paths). The game project's name and 📄 design-page references fail it too, anywhere outside _to_delete/, .git/ and docs/images/."""

from __future__ import annotations

import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BAD_NAME = re.compile(r"(gemini|tripo|_to_delete|_backups|\.local\.|data_root\.txt|\.glb$|\.fbx$|\.uproject$|\.uasset$|_REVIEW\.md$|_WISHLIST\.md$)", re.I)
BAD_TEXT = re.compile(r"(C:\\Users\\(?!YourName)|/ho" r"me/[a-z]+/|E:\\Projects|\.uproject|ridgelifter-dev@)", re.I)
PRIVATE_NAME = re.compile("air" "born|📄", re.I)  # the game project's name and the private design-doc marker; written split so this file does not match itself
SKIP_TEXT = (".png", ".jpg", ".jpeg", ".lock", ".woff", ".woff2")
PICTURE = re.compile(r"\.(png|jpe?g|webp|gif|tiff?|obj|glb|fbx)$", re.I)
PICTURE_OK = ("docs/images/", "editor/dist/", "examples/")  # the pictures that are meant to ship
BAD_NAME_EXTRA = re.compile(r"\.reference\.json$", re.I)


def main() -> int:
    files = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split("\n")
    files = [f for f in files if f]
    print(f"{len(files)} files would be published")
    for top, n in Counter(f.split("/")[0] for f in files).most_common():
        print(f"  {n:4d}  {top}")
    bad = []
    for f in files:
        if f == "scripts/release_check.py":
            continue
        if PICTURE.search(f) and not f.startswith(PICTURE_OK):
            bad.append(f"picture or mesh outside the shipped folders: {f}")
            continue
        if BAD_NAME.search(f) or BAD_NAME_EXTRA.search(f):
            bad.append(f"name: {f}")
            continue
        if f.startswith("editor/dist/") or f.endswith(SKIP_TEXT):
            continue
        try:
            text = (ROOT / f).read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        if BAD_TEXT.search(text):
            bad.append(f"content: {f}")
        if PRIVATE_NAME.search(text):
            bad.append(f"names the game project or a private design page: {f}")
    for b in bad:
        print("PRIVATE?", b)
    print("OK" if not bad else f"{len(bad)} problem(s)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
