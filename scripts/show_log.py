"""Print a log from the data folder's out/ (where the golden scripts write): python scripts\\show_log.py golden_check.txt"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ridgelifter.paths import data_root  # noqa: E402

p = data_root() / "out" / sys.argv[1]
print(p.read_text(encoding="utf-8") if p.is_file() else f"(no {p})")
