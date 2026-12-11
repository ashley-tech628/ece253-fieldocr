"""Fetch the pinned IIIT5K test mirror for controlled OCR experiments."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import requests


REPO = "MiXaiLL76/IIIT5K_OCR"
REVISION = "d0a25a5bd51d121ae00ac59bfbabdc15381bd9f5"
FILES = {
    "data/test-00000-of-00001.parquet": "iiit5k_test.parquet",
    "data/test_numbers-00000-of-00001.parquet": "iiit5k_test_numbers.parquet",
}
DATA_DIR = Path(__file__).resolve().parent / "data"


def download(filename: str, local_name: str) -> dict[str, str | int]:
    url = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{filename}"
    out = DATA_DIR / local_name
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if out.exists():
        digest = hashlib.sha256(out.read_bytes()).hexdigest()
        return {"source_file": filename, "local_name": local_name, "sha256": digest, "bytes": out.stat().st_size}
    temp = out.with_suffix(".download")
    digest = hashlib.sha256()
    with requests.get(url, stream=True, timeout=(30, 120)) as response:
        response.raise_for_status()
        with temp.open("wb") as handle:
            for chunk in response.iter_content(1024 * 1024):
                if chunk:
                    handle.write(chunk)
                    digest.update(chunk)
    temp.replace(out)
    return {"source_file": filename, "local_name": local_name, "sha256": digest.hexdigest(), "bytes": out.stat().st_size}


def main() -> None:
    files = [download(filename, local_name) for filename, local_name in FILES.items()]
    provenance = {
        "source_dataset": REPO,
        "revision": REVISION,
        "files": files,
        "note": "Third-party mirror of IIIT5K; not independently verified against original author archive.",
    }
    (DATA_DIR / "iiit5k_test_provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    main()
