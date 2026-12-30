#!/usr/bin/env python3
"""Parallel range downloader for speridlabs/iris-360 int8 weights from hf-mirror.

hf-mirror redirects large files to a throttled CDN (~1 MB/s per connection), so download
each file with multiple HTTP Range workers, verify the LFS sha256 (or git blob sha1 for
small files), and write atomically to the final path.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import sys
import threading
import time
from pathlib import Path
from urllib.parse import quote

import requests

REPO = "speridlabs/iris-360"
API = f"https://hf-mirror.com/api/models/{REPO}/tree/main"
BASE = f"https://hf-mirror.com/{REPO}/resolve/main"
DIRS = [
    "text_encoder-int8",
    "tokenizer",
    "vae",
    "scheduler",
    "Iris-360-dev-int8",
    "Iris-360-fast-int8",
]
ROOT_FILES = ["LICENSE.md", "LICENSE-FLUX.md", "README.md"]
WORKERS = 16
CHUNK = 32 * 1024 * 1024
THREAD_LOCAL = threading.local()


def session() -> requests.Session:
    if not hasattr(THREAD_LOCAL, "s"):
        s = requests.Session()
        s.headers.update({"User-Agent": "iris360-installer/1.0"})
        THREAD_LOCAL.s = s
    return THREAD_LOCAL.s


def get_json(url: str) -> list[dict]:
    for attempt in range(5):
        try:
            r = requests.get(url, timeout=30)
            r.raise_for_status()
            return r.json()
        except Exception as exc:
            if attempt == 4:
                raise
            print(f"manifest retry {attempt + 1}: {exc}", flush=True)
            time.sleep(2 * (attempt + 1))
    raise AssertionError("unreachable")


def manifest() -> list[dict]:
    entries: list[dict] = []
    for d in DIRS:
        for item in get_json(f"{API}/{quote(d)}?expand=true"):
            if item.get("type") != "file":
                continue
            lfs = item.get("lfs")
            entries.append(
                {
                    "path": item["path"],
                    "size": int(item["size"]),
                    "sha256": lfs["oid"] if lfs else None,
                    "git_oid": None if lfs else item["oid"],
                }
            )
    for name in ROOT_FILES:
        # Root files are tiny; fetch metadata from the root tree listing.
        pass
    root = {x["path"]: x for x in get_json(f"{API}") if x.get("type") == "file"}
    for name in ROOT_FILES:
        item = root[name]
        entries.append(
            {
                "path": name,
                "size": int(item["size"]),
                "sha256": None,
                "git_oid": item["oid"],
            }
        )
    return entries


def git_blob_sha1(path: Path) -> str:
    data = path.read_bytes()
    h = hashlib.sha1()
    h.update(f"blob {len(data)}\0".encode())
    h.update(data)
    return h.hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(8 * 1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def fetch_chunk(item: dict, start: int, end: int, part: Path, fd: int) -> int:
    url = f"{BASE}/{quote(item['path'])}"
    want = end - start + 1
    last_exc: Exception | None = None
    for attempt in range(5):
        try:
            s = session()
            r = s.get(
                url,
                headers={"Range": f"bytes={start}-{end}"},
                stream=True,
                timeout=(20, 180),
                allow_redirects=True,
            )
            try:
                if r.status_code not in (200, 206):
                    raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
                if r.status_code == 200 and start != 0:
                    raise RuntimeError("server ignored Range")
                written = 0
                for block in r.iter_content(chunk_size=1024 * 1024):
                    if not block:
                        continue
                    os.pwrite(fd, block, start + written)
                    written += len(block)
                if written != want:
                    raise RuntimeError(f"short range: got {written}, want {want}")
                return want
            finally:
                r.close()
        except Exception as exc:
            last_exc = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"chunk failed {item['path']} {start}-{end}: {last_exc}")


def download_large(item: dict, part: Path) -> None:
    size = item["size"]
    done_file = part.with_suffix(part.suffix + ".done")
    done: set[int] = set()
    if done_file.exists():
        try:
            done = set(json.loads(done_file.read_text()).get("chunks", []))
        except Exception:
            done = set()
    fd = os.open(part, os.O_RDWR | os.O_CREAT)
    os.ftruncate(fd, size)
    try:
        n_chunks = (size + CHUNK - 1) // CHUNK
        pending = [
            i for i in range(n_chunks)
            if i not in done
        ]
        t0 = time.time()
        last_log = 0.0
        completed = len(done)
        if pending:
            with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as pool:
                futures = {
                    pool.submit(
                        fetch_chunk,
                        item,
                        i * CHUNK,
                        min(size - 1, (i + 1) * CHUNK - 1),
                        part,
                        fd,
                    ): i
                    for i in pending
                }
                for fut in concurrent.futures.as_completed(futures):
                    i = futures[fut]
                    fut.result()
                    done.add(i)
                    completed += 1
                    done_file.write_text(json.dumps({"chunks": sorted(done)}))
                    now = time.time()
                    if now - last_log > 15 or completed == n_chunks:
                        elapsed = max(now - t0, 1e-6)
                        mbps = (completed * CHUNK / 1e6) / elapsed
                        print(
                            f"  {item['path']}: {completed}/{n_chunks} chunks "
                            f"({100 * completed / n_chunks:.1f}%) ~{mbps:.1f} MB/s",
                            flush=True,
                        )
                        last_log = now
        os.fsync(fd)
    finally:
        os.close(fd)


def download_small(item: dict, part: Path) -> None:
    url = f"{BASE}/{quote(item['path'])}"
    data = None
    for attempt in range(5):
        try:
            r = requests.get(url, timeout=(20, 120))
            if r.status_code != 200:
                raise RuntimeError(f"HTTP {r.status_code}")
            data = r.content
            break
        except Exception as exc:
            if attempt == 4:
                raise RuntimeError(f"failed {item['path']}: {exc}") from exc
            time.sleep(1.5 * (attempt + 1))
    assert data is not None
    if len(data) != item["size"]:
        raise RuntimeError(f"size mismatch {item['path']}: {len(data)} != {item['size']}")
    part.write_bytes(data)


def main() -> int:
    parser = argparse.ArgumentParser(description="Download iris-360 weights from hf-mirror.")
    parser.add_argument(
        "--dest",
        type=Path,
        default=Path("iris-360"),
        help="destination directory (default: ./iris-360)",
    )
    args = parser.parse_args()
    dest = args.dest.expanduser()
    dest.mkdir(parents=True, exist_ok=True)
    entries = manifest()
    entries.sort(key=lambda x: x["size"])
    total = sum(x["size"] for x in entries)
    print(f"{len(entries)} files, {total / 1e9:.2f} GB -> {dest}", flush=True)
    started = time.time()
    done_bytes = 0
    for item in entries:
        rel = item["path"]
        final = dest / rel
        final.parent.mkdir(parents=True, exist_ok=True)
        ok = False
        if final.exists() and final.stat().st_size == item["size"]:
            if item["sha256"]:
                ok = sha256_file(final) == item["sha256"]
            elif item["git_oid"]:
                ok = git_blob_sha1(final) == item["git_oid"]
            if ok:
                print(f"SKIP verified {rel}", flush=True)
                done_bytes += item["size"]
                continue
        part = final.with_name(final.name + ".part")
        t0 = time.time()
        if item["size"] <= 8 * 1024 * 1024:
            download_small(item, part)
        else:
            download_large(item, part)
            print(f"VERIFY {rel} sha256...", flush=True)
            got = sha256_file(part)
            if item["sha256"] and got != item["sha256"]:
                raise RuntimeError(f"sha256 mismatch {rel}: {got} != {item['sha256']}")
        if not item["sha256"] and item["git_oid"]:
            got = git_blob_sha1(part)
            if got != item["git_oid"]:
                raise RuntimeError(f"git blob mismatch {rel}: {got} != {item['git_oid']}")
        os.replace(part, final)
        part.with_suffix(part.suffix + ".done").unlink(missing_ok=True)
        done_bytes += item["size"]
        elapsed = time.time() - started
        print(
            f"DONE {rel} {item['size'] / 1e6:.1f} MB in {time.time() - t0:.1f}s | "
            f"total {done_bytes / 1e9:.2f}/{total / 1e9:.2f} GB, {elapsed / 60:.1f} min",
            flush=True,
        )
    print(f"ALL DONE in {(time.time() - started) / 60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
