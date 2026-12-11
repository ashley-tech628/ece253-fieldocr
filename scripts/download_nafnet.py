"""Download the authors' NAFNet-GoPro-width32 checkpoint from Google Drive."""

from __future__ import annotations

import hashlib
import json
from html.parser import HTMLParser
from pathlib import Path

import requests


FILE_ID = "1Fr2QadtDCEXg6iwWX8OzeZLbHOx2t5Bj"
SOURCE = f"https://drive.google.com/uc?export=download&id={FILE_ID}"
OUT = Path(__file__).resolve().parent / "models" / "NAFNet-GoPro-width32.pth"


class DownloadForm(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.action = ""
        self.fields: dict[str, str] = {}

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        if tag == "form" and values.get("id") == "download-form":
            self.action = values.get("action") or ""
        if tag == "input" and values.get("type") == "hidden":
            name = values.get("name")
            if name:
                self.fields[name] = values.get("value") or ""


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists():
        print(f"Already present: {OUT} ({OUT.stat().st_size} bytes)")
        return
    session = requests.Session()
    warning = session.get(SOURCE, timeout=30)
    warning.raise_for_status()
    form = DownloadForm()
    form.feed(warning.text)
    if not form.action or form.fields.get("id") != FILE_ID:
        raise RuntimeError("Google Drive download confirmation form not found")
    digest = hashlib.sha256()
    temp = OUT.with_suffix(".download")
    with session.get(form.action, params=form.fields, stream=True, timeout=(30, 120)) as response:
        response.raise_for_status()
        if "text/html" in response.headers.get("Content-Type", ""):
            raise RuntimeError("Expected checkpoint bytes; received HTML")
        with temp.open("wb") as handle:
            for chunk in response.iter_content(1024 * 1024):
                if chunk:
                    handle.write(chunk)
                    digest.update(chunk)
    temp.replace(OUT)
    record = {"source": SOURCE, "file_id": FILE_ID, "bytes": OUT.stat().st_size, "sha256": digest.hexdigest()}
    (OUT.parent / "nafnet_provenance.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
