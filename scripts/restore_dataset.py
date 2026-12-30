import hashlib
from pathlib import Path
from urllib.request import urlopen

import yaml


ROOT = Path(__file__).resolve().parents[1]

DATASET = ROOT / "data/raw/processed.cleveland.txt"
POINTER = ROOT / "data/raw/processed.cleveland.txt.dvc"

URL = (
    "https://archive.ics.uci.edu/ml/"
    "machine-learning-databases/heart-disease/"
    "processed.cleveland.data"
)


def main():
    metadata = yaml.safe_load(
        POINTER.read_text(encoding="utf-8")
    )["outs"][0]

    expected_hash = metadata["md5"]
    expected_size = metadata["size"]

    if DATASET.exists():
        content = DATASET.read_bytes()
    else:
        print("Downloading Cleveland dataset...")

        with urlopen(URL, timeout=60) as response:
            content = response.read()

    actual_hash = hashlib.md5(content).hexdigest()

    if actual_hash != expected_hash:
        raise RuntimeError(
            f"Dataset hash mismatch: {actual_hash}"
        )

    if len(content) != expected_size:
        raise RuntimeError("Dataset size mismatch")

    DATASET.parent.mkdir(parents=True, exist_ok=True)
    DATASET.write_bytes(content)

    print("Dataset restored successfully")
    print(f"MD5: {actual_hash}")
    print(f"Size: {len(content)} bytes")


if __name__ == "__main__":
    main()