"""Run v9 from repository code; see docs/E10-v9-dual-visual.md."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kira_audit.v9.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
