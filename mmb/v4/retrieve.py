"""Recoverable, allowlisted public model and dataset retrieval. Never record redirected URLs."""

import concurrent.futures as cf
import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from urllib.parse import urlparse

import requests

BASE = Path(os.environ["MMB_Y"])
OUT = Path(os.environ["MMB_OUT"])
LOCK = Path(__file__).with_name("sources.json")
CAT = json.loads(LOCK.read_text(encoding="utf-8"))
HOSTS = {
    "huggingface.co",
    "zenodo.org",
    "www.kaggle.com",
    "storage.googleapis.com",
    "api.kaggle.com",
    "raw.githubusercontent.com",
    "pypi.org",
    "files.pythonhosted.org",
}


def collect(row):
    rec = dict(row)
    try:
        url = row["url"]
        label = row["key"]
        assert urlparse(url).scheme == "https" and urlparse(url).hostname in HOSTS
        assert Path(row["file"]).name == row["file"] and label.isalnum()
        directory = (
            BASE
            / (
                "models/marine-mammal-bench/baselines/v4"
                if row in CAT["models"]
                else "datasets/marine-mammal-bench/v4_external"
            )
            / label
        )
        directory.mkdir(parents=True, exist_ok=True)
        final = directory / row["file"]
        assert final.resolve() == final
        part = final.with_name(final.name + ".part")
        for i in range(4):
            try:
                if not final.exists():
                    assert shutil.disk_usage(directory).free > max(
                        12 * 2**30, int(row.get("size", 0)) + 8 * 2**30
                    )
                    n = part.stat().st_size if part.is_file() else 0
                    if not (n and n == row.get("size")):
                        headers = (
                            {"Range": f"bytes={n}-"}
                            if n and row.get("size") and (row.get("sha256") or row.get("md5"))
                            else {}
                        )
                        with requests.get(
                            url, timeout=(25, 90), stream=True, headers=headers
                        ) as res:
                            rec["status"] = res.status_code
                            res.raise_for_status()
                            if res.status_code == 206:
                                assert res.headers["Content-Range"].startswith(f"bytes {n}-")
                            assert "text/html" not in res.headers.get("Content-Type", "")
                            with part.open("ab" if res.status_code == 206 else "wb") as h:
                                for b in res.iter_content(1024 * 1024):
                                    h.write(b)
                                    if h.tell() > row.get("size", 1_500_000_000):
                                        raise ValueError("size")
                file = final if final.exists() else part
                sh = hashlib.sha256()
                md = hashlib.md5()
                with file.open("rb") as h:
                    for chunk in iter(lambda: h.read(4 * 1024 * 1024), b""):
                        sh.update(chunk)
                        md.update(chunk)
                rec["bytes"] = file.stat().st_size
                assert 0 < rec["bytes"] == row.get("size", rec["bytes"])
                assert md.hexdigest() == row.get("md5", md.hexdigest())
                assert sh.hexdigest() == row.get("sha256", sh.hexdigest())
                rec.update(digest=sh.hexdigest(), ok=True)
                if file != final:
                    os.replace(part, final)
                rec.pop("error", None)
                return rec
            except Exception as e:
                rec.update(ok=False, error=type(e).__name__)
                if rec.get("status") in (403, 401, 404):
                    break
                time.sleep(2**i)
    except Exception as e:
        rec.update(ok=False, error=type(e).__name__)
    return rec


def main():
    all_items = CAT["models"] + CAT["extra"]
    results = []
    print(json.dumps(dict(stage="sources", count=len(all_items), workers=2)), flush=True)
    with cf.ThreadPoolExecutor(2) as pool:
        jobs = {pool.submit(collect, r) for r in all_items}
        while jobs:
            done, jobs = cf.wait(jobs, timeout=55, return_when=cf.FIRST_COMPLETED)
            for job in done:
                r = job.result()
                results.append(r)
                print(
                    json.dumps(
                        {k: r.get(k) for k in ["key", "file", "ok", "bytes", "status", "error"]}
                    ),
                    flush=True,
                )
            if not done:
                print(json.dumps(dict(stage="streaming", remaining=len(jobs))), flush=True)
            (OUT / "receipts.json").write_text(json.dumps(results, sort_keys=True), encoding="utf8")
    print(
        json.dumps(
            dict(
                total=len(results),
                failed=sum(not r["ok"] for r in results),
                bytes=sum(r.get("bytes", 0) for r in results),
            )
        ),
        flush=True,
    )
    assert len(results) == len(all_items)
    if not any(r["ok"] for r in results):
        raise RuntimeError("all sources failed")


if __name__ == "__main__":
    main()
