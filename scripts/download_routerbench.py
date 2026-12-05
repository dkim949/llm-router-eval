"""Download RouterBench into data/routerbench/. Does not commit the file.

The Hugging Face dataset card has no license field. This script only fetches
a local copy for the person running it.
"""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

FILES = {
    "0shot": "routerbench_0shot.pkl",
    "5shot": "routerbench_5shot.pkl",
    "raw": "routerbench_raw.pkl",
}
BASE = "https://huggingface.co/datasets/withmartian/routerbench/resolve/main"


def destination(which: str, root: Path) -> Path:
    return root / "data" / "routerbench" / FILES[which]


def download(which: str, root: Path) -> Path:
    path = destination(which, root)
    path.parent.mkdir(parents=True, exist_ok=True)
    url = f"{BASE}/{FILES[which]}?download=true"
    print(f"Downloading {url}")
    print(f"Writing {path}")
    urllib.request.urlretrieve(url, path)  # noqa: S310
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--which", choices=sorted(FILES), default="0shot")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="repository root",
    )
    args = parser.parse_args()
    path = download(args.which, args.root)
    print(f"Saved {path} ({path.stat().st_size} bytes). It is gitignored.")


if __name__ == "__main__":
    main()
