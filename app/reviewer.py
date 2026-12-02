"""Local review process: polls the API, claims each published result at most
once, reads the mask out of shared memory (optionally slowly), verifies the
digest and releases the claim.

It runs as its own process next to the API and needs the same ``/dev/shm``
namespace, which ``ipc: shareable`` provides in Compose.

    python -m app.reviewer --base-url http://localhost:8000 \\
        --shm-prefix demo --delay-ms 150 --chunk 1024
"""

from __future__ import annotations

import argparse
import hashlib
import mmap
import os
import sys
import time
from multiprocessing import shared_memory

import numpy as np

from . import compact


class ReadOnlySegment:
    """Read-only view of a POSIX shared-memory segment.

    ``multiprocessing.shared_memory.SharedMemory`` registers every attachment
    with the resource tracker, which *unlinks* the segment when the tracking
    process exits -- a reviewer shutting down would therefore delete the API's
    slots.  Opening ``/dev/shm/<name>`` directly avoids that entirely.  On
    platforms without ``/dev/shm`` we fall back to the stdlib class.
    """

    def __init__(self, name: str, size: int) -> None:
        self._raw = None
        self._fd = None
        self._shm = None
        path = os.path.join("/dev/shm", name.lstrip("/"))
        if os.path.exists(path):
            self._fd = os.open(path, os.O_RDONLY)
            try:
                self._map = mmap.mmap(self._fd, size, access=mmap.ACCESS_READ)
            except Exception:
                os.close(self._fd)
                self._fd = None
                raise
        else:  # pragma: no cover - non-POSIX fallback
            self._shm = shared_memory.SharedMemory(name=name, create=False, size=size)
            self._map = self._shm.buf

    def read(self, offset: int, length: int) -> bytes:
        return bytes(self._map[offset: offset + length])

    def close(self) -> None:
        if self._fd is not None:
            self._map.close()
            os.close(self._fd)
            self._fd = None
        elif self._shm is not None:
            self._shm.close()
            self._shm = None


def get_json(session, url: str):
    response = session.get(url, timeout=10)
    response.raise_for_status()
    return response.json()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-url",
        default=os.environ.get("API_BASE_URL", "http://127.0.0.1:8000"),
    )
    parser.add_argument("--interval", type=float, default=0.5)
    parser.add_argument("--chunk", type=int, default=1024)
    parser.add_argument("--delay-ms", type=int, default=150)
    parser.add_argument("--max-results", type=int, default=0,
                        help="stop after this many reviewed results (0 = forever)")
    parser.add_argument("--once", action="store_true", help="poll once and exit")
    args = parser.parse_args(argv)

    import httpx

    session = httpx.Client()
    print(f"[reviewer] watching {args.base_url}", flush=True)
    seen: set[str] = set()
    reviewed = 0

    while True:
        try:
            payload = get_json(session, f"{args.base_url}/api/results")
        except Exception as exc:
            print(f"[reviewer] poll failed: {exc}", flush=True)
            if args.once:
                return 1
            time.sleep(args.interval)
            continue

        for item in payload.get("results", []):
            rid = item["result_id"]
            if rid in seen:
                continue
            seen.add(rid)
            if review_one(session, args, item):
                reviewed += 1
            if args.max_results and reviewed >= args.max_results:
                return 0

        if args.once:
            return 0
        time.sleep(args.interval)


def review_one(session, args, item: dict) -> bool:
    rid = item["result_id"]
    claim = None
    try:
        response = session.post(f"{args.base_url}/api/results/{rid}/claim", timeout=10)
        if response.status_code != 200:
            print(f"[reviewer] {rid[:8]} claim rejected: {response.text}", flush=True)
            return False
        claim = response.json()
        shm_name = claim["shm_name"]
        size = claim["size"]
        expected = claim["digest"]
        width, height = claim["width"], claim["height"]
        encoding = claim.get("encoding", compact.ENCODING_RAW)
        segment_size = claim.get("segment_size", size)

        # Read the shared segment directly from the claim info.  In compact
        # mode the segment is short; decode span by span so the hash is built
        # over the original mask while only the current chunk is expanded.
        digest = hashlib.sha256()
        collected = bytearray()
        offset = 0
        if encoding == compact.ENCODING_RAW:
            while offset < size:
                length = min(args.chunk, size - offset)
                # Re-attach per chunk: this mimics independent readers and
                # proves the claim (not the local mapping) keeps the slot.
                view = ReadOnlySegment(shm_name, size)
                try:
                    chunk = view.read(offset, length)
                finally:
                    view.close()
                collected.extend(chunk)
                digest.update(chunk)
                offset += len(chunk)
                if args.delay_ms:
                    time.sleep(args.delay_ms / 1000.0)
        else:
            # Attach to the compact segment; the whole encoded payload is at
            # most ceil(pixels/8) bytes (and <=128 for RLE).  Each slow-read
            # iteration still only decodes the current logical chunk.
            segment = ReadOnlySegment(shm_name, segment_size)
            try:
                encoded = segment.read(0, segment_size)
            finally:
                segment.close()
            while offset < size:
                end = min(offset + args.chunk, size)
                chunk = compact.decode_span(
                    encoding,
                    encoded,
                    start=offset,
                    end=end,
                    pixel_count=size,
                )
                if not chunk:
                    break
                collected.extend(chunk)
                digest.update(chunk)  # hash over original mask bytes
                offset += len(chunk)
                if args.delay_ms:
                    time.sleep(args.delay_ms / 1000.0)

        # Only now, after the full read, compare against the claim digest.
        ok = digest.hexdigest() == expected
        defects = int(np.count_nonzero(
            np.frombuffer(bytes(collected), dtype=np.uint8).reshape(height, width)
        ))
        verdict = "OK" if ok else "DIGEST-MISMATCH"
        print(
            f"[reviewer] {rid[:8]} {verdict} enc={encoding} "
            f"segment={segment_size}B logical={len(collected)}B "
            f"defects={defects} ({width}x{height})",
            flush=True,
        )
        return ok
    except Exception as exc:
        print(f"[reviewer] {rid[:8]} error: {exc}", flush=True)
        return False
    finally:
        if claim is not None:
            try:
                released = session.post(
                    f"{args.base_url}/api/results/{rid}/release",
                    json={"claim_token": claim["claim_token"]},
                    timeout=10,
                ).json()
                print(
                    f"[reviewer] {rid[:8]} release released={released.get('released')}",
                    flush=True,
                )
            except Exception as exc:
                print(f"[reviewer] {rid[:8]} release failed: {exc}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
