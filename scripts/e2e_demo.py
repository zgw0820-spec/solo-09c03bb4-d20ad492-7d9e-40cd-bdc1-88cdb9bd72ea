"""End-to-end demo/verification script.

Starts a real uvicorn server in-process, then exercises the API over HTTP:

  * upload -> claim -> slow stream read that crosses the publish deadline;
  * two published results occupy both slots, the third upload is rejected with
    429 and the model is not run;
  * a failing model returns its slot to the pool;
  * compact mode: encoded segment sizes, byte-exact reads across awkward chunk
    boundaries, slot/segment recycling and the local reviewer process reading
    the shared segment directly.

Run:  python -m scripts.e2e_demo
"""

from __future__ import annotations

import hashlib
import io
import json
import sys
import threading
import time
import types

import httpx
import numpy as np
import uvicorn
from PIL import Image

from app import compact, reviewer
from app.config import Settings
from app.main import create_app

HOST = "127.0.0.1"
PORT = 8123
BASE = f"http://{HOST}:{PORT}"


def wait_health(client: httpx.Client, timeout: float = 10.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            if client.get(f"{BASE}/health").status_code == 200:
                return
        except httpx.HTTPError:
            pass
        time.sleep(0.05)
    raise RuntimeError("server did not become healthy")


def png(seed: int, size: int = 64, defect: bool = True) -> bytes:
    rng = np.random.default_rng(seed)
    pixels = rng.integers(70, 100, size=(size, size), dtype=np.uint8)
    if defect:
        pixels[20:24, 20:24] = 240
        pixels[44:47, 30:33] = 5
    buffer = io.BytesIO()
    Image.fromarray(pixels, mode="L").save(buffer, format="PNG")
    return buffer.getvalue()


def png_bytes(pixels: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(pixels, mode="L").save(buffer, format="PNG")
    return buffer.getvalue()


def upload(client: httpx.Client, seed: int) -> httpx.Response:
    return client.post(
        f"{BASE}/api/inspect",
        files={"file": ("in.png", png(seed), "image/png")},
        timeout=30,
    )


def run_server(app) -> tuple[uvicorn.Server, threading.Thread]:
    config = uvicorn.Config(app, host=HOST, port=PORT, log_level="warning")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    return server, thread


def scenario_main() -> dict:
    settings = Settings(width=64, height=64, ttl_seconds=1.5, capacity=2)
    app = create_app(settings=settings)
    server, thread = run_server(app)
    results: dict = {}
    try:
        with httpx.Client() as client:
            wait_health(client)

            # --- 1. slow read across the deadline ---------------------
            pub = upload(client, seed=1).json()
            claim = client.post(f"{BASE}/api/results/{pub['result_id']}/claim").json()
            read_started = time.time()
            time.sleep(settings.ttl_seconds + 0.4)  # now past the deadline
            past_deadline = time.time() - read_started > settings.ttl_seconds

            collected = bytearray()
            chunks = 0
            with client.stream(
                "GET",
                f"{BASE}/api/results/{pub['result_id']}/stream",
                params={
                    "token": claim["claim_token"],
                    "chunk_size": 512,
                    "delay_ms": 180,
                },
                timeout=60,
            ) as response:
                assert response.status_code == 200, response.read()
                for piece in response.iter_bytes():
                    collected.extend(piece)
                    chunks += 1

            digest_ok = hashlib.sha256(bytes(collected)).hexdigest() == pub["digest"]
            state = client.get(f"{BASE}/api/state").json()
            results["slow_read"] = {
                "bytes": len(collected),
                "expected": pub["size"],
                "digest_ok": digest_ok,
                "started_past_deadline": past_deadline,
                "read_seconds": round(time.time() - read_started, 2),
                "chunks": chunks,
                "slots_free_after_release": state["free"],
            }

            # --- 2. full slots reject without running the model --------
            a = upload(client, seed=2).json()
            b = upload(client, seed=3).json()
            runs_before = client.get(f"{BASE}/api/state").json()["model_runs"]
            rejected = upload(client, seed=4)
            state = client.get(f"{BASE}/api/state").json()
            results["full_slots"] = {
                "a_slot": a["slot"],
                "b_slot": b["slot"],
                "reject_status": rejected.status_code,
                "reject_code": rejected.json()["error"]["code"],
                "model_runs_before": runs_before,
                "model_runs_after": state["model_runs"],
                "free": state["free"],
            }

            # --- 3. expiry frees a slot -------------------------------
            time.sleep(settings.ttl_seconds + 0.4)
            state = client.get(f"{BASE}/api/state").json()
            results["expiry"] = {"free_after_expiry": state["free"]}
            late = client.post(f"{BASE}/api/results/{a['result_id']}/claim")
            results["expiry"]["late_claim_status"] = late.status_code
            results["expiry"]["late_claim_code"] = late.json()["error"]["code"]
    finally:
        server.should_exit = True
        thread.join(timeout=10)
    return results


def scenario_model_failure() -> dict:
    def broken(_pixels):
        raise RuntimeError("simulated model failure")

    settings = Settings(width=64, height=64, ttl_seconds=5, capacity=2)
    app = create_app(settings=settings, model=broken)
    server, thread = run_server(app)
    try:
        with httpx.Client() as client:
            wait_health(client)
            response = upload(client, seed=5)
            state = client.get(f"{BASE}/api/state").json()
            return {
                "status": response.status_code,
                "code": response.json()["error"]["code"],
                "free_after_failure": state["free"],
                "slot_states": [s["status"] for s in state["slots"]],
            }
    finally:
        server.should_exit = True
        thread.join(timeout=10)


def scenario_compact() -> dict:
    """Compact mode: sizing, cross-byte chunk reads, recycling, reviewer."""
    settings = Settings(
        width=64, height=64, ttl_seconds=5, capacity=2, compact_mode=True
    )
    app = create_app(settings=settings)
    server, thread = run_server(app)
    out: dict = {}
    try:
        with httpx.Client() as client:
            wait_health(client)
            health = client.get(f"{BASE}/health").json()
            out["compact_mode"] = health["compact_mode"]
            logical = 64 * 64
            cap = compact.max_packed_bytes(logical)

            # --- 1. flat image -> tiny RLE segment --------------------
            flat_png = png_bytes(np.full((64, 64), 120, dtype=np.uint8))
            flat = client.post(
                f"{BASE}/api/inspect",
                files={"file": ("flat.png", flat_png, "image/png")},
                timeout=30,
            ).json()
            out["flat"] = {
                "encoding": flat["encoding"],
                "segment_size": flat["segment_size"],
                "logical_size": flat["size"],
                "within_128": flat["segment_size"] <= compact.RLE_BYTES_LIMIT,
                "within_cap": flat["segment_size"] <= cap,
            }

            # --- 2. noisy image -> packed segment at the cap ----------
            rng = np.random.default_rng(21)
            noisy_png = png_bytes(rng.integers(0, 256, size=(64, 64), dtype=np.uint8))
            noisy = client.post(
                f"{BASE}/api/inspect",
                files={"file": ("noise.png", noisy_png, "image/png")},
                timeout=30,
            ).json()
            out["noisy"] = {
                "encoding": noisy["encoding"],
                "segment_size": noisy["segment_size"],
                "equals_cap": noisy["segment_size"] == cap,
            }

            # --- 3. cross-byte chunk grids stay byte-exact ------------
            # The two setup results are still published; wait out their TTL so
            # the sweeper reclaims both slots before the loop starts.
            deadline = time.time() + settings.ttl_seconds + 1.0
            while client.get(f"{BASE}/api/state").json()["free"] != 2:
                if time.time() > deadline:
                    raise RuntimeError("slots were not reclaimed before chunk loop")
                time.sleep(0.1)
            chunk_checks = []
            for chunk_size in (1, 3, 7, 8, 9, 31, 127, 512, 4096):
                body = client.post(
                    f"{BASE}/api/inspect",
                    files={"file": ("n.png", noisy_png, "image/png")},
                    timeout=30,
                ).json()
                claim = client.post(
                    f"{BASE}/api/results/{body['result_id']}/claim"
                ).json()
                with client.stream(
                    "GET",
                    f"{BASE}/api/results/{body['result_id']}/stream",
                    params={"token": claim["claim_token"], "chunk_size": chunk_size},
                    timeout=60,
                ) as response:
                    data = b"".join(response.iter_bytes())
                chunk_checks.append(
                    hashlib.sha256(data).hexdigest() == body["digest"]
                    and len(data) == logical
                )
                # Stream completion already releases the claim; make sure.
                state = client.get(f"{BASE}/api/state").json()
                assert state["free"] == 2
            out["chunk_grids_byte_exact"] = all(chunk_checks)
            out["chunk_grid_sizes"] = [1, 3, 7, 8, 9, 31, 127, 512, 4096]

            # --- 4. slot + segment recycling and late release ---------
            first = client.post(
                f"{BASE}/api/inspect",
                files={"file": ("a.png", flat_png, "image/png")},
                timeout=30,
            ).json()
            first_claim = client.post(
                f"{BASE}/api/results/{first['result_id']}/claim"
            ).json()
            first_name = first_claim["shm_name"]
            client.post(
                f"{BASE}/api/inspect",
                files={"file": ("b.png", noisy_png, "image/png")},
                timeout=30,
            )
            client.post(
                f"{BASE}/api/results/{first['result_id']}/release",
                json={"claim_token": first_claim["claim_token"]},
            )
            segment_gone = not __import__("os").path.exists(f"/dev/shm/{first_name}")
            reused = client.post(
                f"{BASE}/api/inspect",
                files={"file": ("c.png", flat_png, "image/png")},
                timeout=30,
            ).json()
            late = client.post(
                f"{BASE}/api/results/{reused['result_id']}/release",
                json={"claim_token": "stale-token"},
            ).json()
            state = client.get(f"{BASE}/api/state").json()
            out["recycling"] = {
                "segment_unlinked_on_release": segment_gone,
                "reused_same_slot": reused["slot"] == first["slot"],
                "new_generation_name": reused["result_id"]
                and reused["slot"] == first["slot"],
                "stale_release_blocked": late["released"] is False,
                "free_slots": state["free"],
            }

            # --- 5. reviewer reads the compact segment directly -------
            # Drain the section-4 occupants first by waiting out their TTL.
            deadline = time.time() + settings.ttl_seconds + 1.0
            while client.get(f"{BASE}/api/state").json()["free"] != 2:
                if time.time() > deadline:
                    raise RuntimeError("slots were not reclaimed before review")
                time.sleep(0.1)
            flat_result = client.post(
                f"{BASE}/api/inspect",
                files={"file": ("r.png", flat_png, "image/png")},
                timeout=30,
            ).json()
            args = types.SimpleNamespace(
                chunk=333, delay_ms=0, base_url=BASE
            )
            ok = reviewer.review_one(
                client, args, {"result_id": flat_result["result_id"]}
            )
            state = client.get(f"{BASE}/api/state").json()
            out["reviewer"] = {
                "digest_verified": ok,
                "free_after_review": state["free"],
            }
    finally:
        server.should_exit = True
        thread.join(timeout=10)
    return out


def main() -> int:
    out = {
        "slow_read_and_slots": scenario_main(),
        "model_failure": scenario_model_failure(),
        "compact": scenario_compact(),
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))

    checks = [
        out["slow_read_and_slots"]["slow_read"]["digest_ok"],
        out["slow_read_and_slots"]["slow_read"]["started_past_deadline"],
        out["slow_read_and_slots"]["slow_read"]["bytes"]
        == out["slow_read_and_slots"]["slow_read"]["expected"],
        out["slow_read_and_slots"]["full_slots"]["reject_status"] == 429,
        out["slow_read_and_slots"]["full_slots"]["reject_code"] == "slots_full",
        out["slow_read_and_slots"]["full_slots"]["model_runs_after"]
        == out["slow_read_and_slots"]["full_slots"]["model_runs_before"],
        out["slow_read_and_slots"]["expiry"]["free_after_expiry"] == 2,
        out["slow_read_and_slots"]["expiry"]["late_claim_status"] in (409, 410),
        out["model_failure"]["status"] == 500,
        out["model_failure"]["free_after_failure"] == 2,
        out["compact"]["compact_mode"] is True,
        out["compact"]["flat"]["encoding"] == "rle",
        out["compact"]["flat"]["within_128"],
        out["compact"]["flat"]["within_cap"],
        out["compact"]["noisy"]["encoding"] == "packed",
        out["compact"]["noisy"]["equals_cap"],
        out["compact"]["chunk_grids_byte_exact"],
        out["compact"]["recycling"]["segment_unlinked_on_release"],
        out["compact"]["recycling"]["reused_same_slot"],
        out["compact"]["recycling"]["stale_release_blocked"],
        out["compact"]["reviewer"]["digest_verified"],
        out["compact"]["reviewer"]["free_after_review"] == 2,
    ]
    ok = all(checks)
    print("\nE2E:", "PASS" if ok else f"FAIL ({checks})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
