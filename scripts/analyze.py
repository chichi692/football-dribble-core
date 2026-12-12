"""薄壳：scripts/analyze.py → dribble_analyzer.cli.main。

运行方式:
    python scripts/analyze.py --input D:/clips/downloads/roulette --output out --no-video
"""
import sys
from pathlib import Path

# 让 import 找到 src/
_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
sys.path.insert(0, str(_ROOT / "src"))

from dribble_analyzer.cli import main

if __name__ == "__main__":
    main()
