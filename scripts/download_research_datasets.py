from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable

import requests

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "data" / "mental_health" / "dataset_catalog.json"


def md5sum(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_dataset(item: dict, force: bool = False) -> dict:
    if item.get("external_only") or not item.get("download_url"):
        return {"id": item["id"], "status": "external_only" if item.get("external_only") else "bundled", "path": item.get("local_path", "")}

    target = ROOT / item["local_path"]
    target.parent.mkdir(parents=True, exist_ok=True)
    expected = item.get("checksum_md5")

    if target.exists() and not force:
        if not expected or md5sum(target) == expected:
            return {"id": item["id"], "status": "already_present", "path": str(target.relative_to(ROOT))}

    headers = {"User-Agent": "WellAI-Education-Research/1.0"}
    with requests.get(item["download_url"], stream=True, timeout=120, allow_redirects=True, headers=headers) as response:
        response.raise_for_status()
        with target.open("wb") as f:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)

    if expected:
        actual = md5sum(target)
        if actual != expected:
            target.unlink(missing_ok=True)
            raise RuntimeError(f"Checksum mismatch for {item['id']}: expected {expected}, got {actual}")

    return {"id": item["id"], "status": "downloaded", "path": str(target.relative_to(ROOT)), "bytes": target.stat().st_size}


def sync_datasets(ids: Iterable[str] | None = None, force: bool = False) -> list[dict]:
    catalog = json.loads(CATALOG.read_text(encoding="utf-8"))
    wanted = set(ids or [])
    results = []
    for item in catalog:
        if wanted and item["id"] not in wanted:
            continue
        try:
            results.append(download_dataset(item, force=force))
        except Exception as exc:
            results.append({"id": item["id"], "status": "error", "error": str(exc)})
    return results


if __name__ == "__main__":
    for result in sync_datasets():
        print(result)
