"""Start the RidgeLifter engine and editor:  python ridgelifter.py  (RidgeLifter.bat does this). The code is in ridgelifter/launch.py.

    python ridgelifter.py                      # http://127.0.0.1:8765 , opens the editor if one is built
    python ridgelifter.py --project my_island  # open projects/my_island.rl.json
    python ridgelifter.py --port 8800 --no-browser
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ridgelifter.launch import main  # noqa: E402  (the package, not this script: a folder named ridgelifter wins over ridgelifter.py)

if __name__ == "__main__":
    raise SystemExit(main())
