from __future__ import annotations

import argparse
from pathlib import Path


README_NOTE = """Place Stanford Cars images under data/raw/cars.
This helper prepares the folder structure for local-first development.
"""


def parse_args():
    parser = argparse.ArgumentParser(description="Prepare dataset folders")
    parser.add_argument("--output", default="data/raw/cars")
    return parser.parse_args()


def main():
    args = parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    note = out / "README.txt"
    if not note.exists():
        note.write_text(README_NOTE, encoding="utf-8")
    print(f"Dataset directory ready: {out}")


if __name__ == "__main__":
    main()
