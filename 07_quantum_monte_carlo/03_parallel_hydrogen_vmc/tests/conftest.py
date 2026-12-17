import sys
from pathlib import Path

chapter = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(chapter))
sys.path.insert(0, str(chapter / "solutions"))
