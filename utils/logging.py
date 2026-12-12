from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict


def append_metrics(path: str | Path, row: Dict[str, Any], overwrite: bool = False) -> None:
    """Append a metrics dictionary row to a CSV file, or overwrite it cleanly."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "w" if overwrite or not path.exists() else "a"
    write_header = mode == "w"
    with path.open(mode, newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            writer.writeheader()
        writer.writerow(row)
