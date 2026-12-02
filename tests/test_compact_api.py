"""HTTP-level tests for compact-mode publishing, chunk reads and slot reuse."""

import hashlib
import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import model
from app.config import Settings
from app.main import create_app


def png(pixels: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(pixels, mode="L").save(buffer, format="PNG")
    return buffer.getvalue()


def image(size: int = 16, seed: int = 0, defect: bool = True) -> bytes:
    rng = np.random.default_rng(seed)
    pixels = rng.integers(80, 110, size=(size, size), dtype=np.uint8)
    if defect:
        pixels[3:6, 3:6] = 250
    return png(pixels)


def settings(**overrides) -> Settings:
    base = dict(width=16, height=16, ttl_seconds=5.0, capacity=2, compact_mode=True)
    base.update(overrides)
    return Settings(**base)


@pytest.fixture
def client():
    application = create_app(settings=settings())
    with TestClient(application) as c:
        yield application, c


def inspect(c, seed=0, defect=True):
    return c.post(
        "/api/inspect",
        files={"file": ("in.png", image(16, seed, defect), "image/png")},
    )


def test_health_and_state_announce_compact_mode(client):
    app, c = client
    assert c.get("/health").json()["compact_mode"] is True
    state = c.get("/api/state").json()
    assert state["compact_mode"] is True
    assert state["compact_cap_bytes"] == 32  # ceil(256 / 8)


def test_inspect_reports_encoding_and_actual_segment_size(client):
    _, c = client
    body = inspect(c).json()
    assert body["size"] == 256  # logical mask size unchanged
    assert body["encoding"] in {"packed", "rle"}
    assert body["segment_size"] <= 32
    claim = c.post(f"/api/results/{body['result_id']}/claim").json()
    assert claim["encoding"] == body["encoding"]
    assert claim["segment_size"] == body["segment_size"]
    assert claim["size"] == 256
    assert claim["digest"] == body["digest"]


def test_flat_mask_compresses_to_a_tiny_segment(client):
    _, c = client
    flat = np.full((16, 16), 120, dtype=np.uint8)  # model yields an all-zero mask
    res = c.post(
        "/api/inspect",
        files={"file": ("flat.png", png(flat), "image/png")},
    )
    body = res.json()
    assert body["stats"]["defect_pixels"] == 0
    assert body["encoding"] == "rle"
    assert body["segment_size"] <= 128
    assert body["segment_size"] < body["size"]


def test_stream_returns_original_mask_bytes_for_any_chunk_grid(client):
    _, c = client
    # Chunk sizes that deliberately split packed bytes and RLE runs.  Each
    # completed stream releases its claim, so re-publish per iteration.
    digest_seen = None
    for chunk_size in (1, 3, 7, 8, 9, 31, 64, 100, 256):
        body = inspect(c, seed=9).json()
        claim = c.post(f"/api/results/{body['result_id']}/claim").json()
        with c.stream(
            "GET",
            f"/api/results/{body['result_id']}/stream",
            params={"token": claim["claim_token"], "chunk_size": chunk_size},
        ) as response:
            assert response.status_code == 200
            assert response.headers["x-mask-encoding"] == body["encoding"]
            assert response.headers["x-mask-segment-size"] == str(body["segment_size"])
            data = b"".join(response.iter_bytes())
        assert len(data) == 256
        assert hashlib.sha256(data).hexdigest() == body["digest"]
        digest_seen = digest_seen or body["digest"]
        assert body["digest"] == digest_seen  # deterministic model
    assert c.get("/api/state").json()["free"] == 2


def test_random_offset_reads_via_manager_match_raw_mask(client):
    app, c = client
    body = inspect(c, seed=3).json()
    claim = c.post(f"/api/results/{body['result_id']}/claim").json()
    manager = app.state.slots
    raw = manager.drain(body["result_id"], claim["claim_token"], chunk_size=256)
    # Release and re-claim is impossible, so validate spans on the held claim.
    rng = np.random.default_rng(2)
    for _ in range(25):
        offset = int(rng.integers(0, 256))
        length = int(rng.integers(1, 257 - offset))
        part = manager.read_chunk(
            body["result_id"], claim["claim_token"], offset, length
        )
        assert part == raw[offset : offset + length]
    assert hashlib.sha256(raw).hexdigest() == body["digest"]


def test_slot_reuse_after_release_keeps_new_mask_intact(client):
    _, c = client
    first = inspect(c, seed=1).json()
    first_claim = c.post(f"/api/results/{first['result_id']}/claim").json()
    inspect(c, seed=2)  # occupy the second slot
    assert c.post(
        f"/api/results/{first['result_id']}/release",
        json={"claim_token": first_claim["claim_token"]},
    ).json()["released"] is True

    new = inspect(c, seed=3).json()
    assert new["slot"] == first["slot"]
    # Delayed release from the old claim must be a no-op on the new occupant.
    late = c.post(
        f"/api/results/{first['result_id']}/release",
        json={"claim_token": first_claim["claim_token"]},
    ).json()
    assert late["released"] is False

    new_claim = c.post(f"/api/results/{new['result_id']}/claim").json()
    res = c.get(
        f"/api/results/{new['result_id']}/mask",
        params={"token": new_claim["claim_token"]},
    )
    assert res.status_code == 200
    assert hashlib.sha256(res.content).hexdigest() == new["digest"]


def test_slow_read_on_one_slot_leaves_other_slot_accepting(client):
    _, c = client
    first = inspect(c, seed=4).json()
    claim = c.post(f"/api/results/{first['result_id']}/claim").json()
    # First slot held; second slot must still take an order.
    second = inspect(c, seed=5)
    assert second.status_code == 200
    assert second.json()["slot"] != first["slot"]

    with c.stream(
        "GET",
        f"/api/results/{first['result_id']}/stream",
        params={"token": claim["claim_token"], "chunk_size": 33, "delay_ms": 1},
    ) as response:
        data = b"".join(response.iter_bytes())
    assert hashlib.sha256(data).hexdigest() == first["digest"]


def test_full_slots_429_does_not_run_model_in_compact_mode(client):
    app, c = client
    runs = {"count": 0}

    def counting_model(pixels):
        runs["count"] += 1
        return model.infer(pixels)

    app.state.model = counting_model
    assert inspect(c, seed=0).status_code == 200
    assert inspect(c, seed=1).status_code == 200
    rejected = inspect(c, seed=2)
    assert rejected.status_code == 429
    assert rejected.json()["error"]["code"] == "slots_full"
    assert runs["count"] == 2


def test_model_failure_returns_compact_slot(client):
    app, c = client

    def broken(_pixels):
        raise RuntimeError("boom")

    app.state.model = broken
    res = inspect(c)
    assert res.status_code == 500
    state = c.get("/api/state").json()
    assert state["free"] == 2
    assert all(s["status"] == "free" for s in state["slots"])
    # No segment leaked into /dev/shm for the failed order.
    import os

    prefix = app.state.slots.prefix
    assert not [n for n in os.listdir("/dev/shm") if n.startswith(prefix)]


def test_expired_unclaimed_compact_result_reclaims_segment(client):
    app = create_app(settings=settings(ttl_seconds=0.3))
    with TestClient(app) as c:
        import os
        import time

        body = inspect(c).json()
        prefix = app.state.slots.prefix
        time.sleep(0.5)
        state = c.get("/api/state").json()
        assert state["free"] == 2
        assert not [n for n in os.listdir("/dev/shm") if n.startswith(prefix)]
        res = c.post(f"/api/results/{body['result_id']}/claim")
        assert res.status_code == 410
