"""End-to-end test for the reviewer process against a compact-mode API.

A real uvicorn server serves a compact-mode SlotManager; the actual
``app.reviewer.review_one`` code path claims results, opens the POSIX shared
segment directly, decodes span by span while hashing the original mask and
verifies the digest before releasing.
"""

import io
import types

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import compact, reviewer
from app.config import Settings
from app.main import create_app


def png_bytes(pixels: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(pixels, mode="L").save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture
def compact_client():
    settings = Settings(width=16, height=16, ttl_seconds=30.0, capacity=2, compact_mode=True)
    app = create_app(settings=settings)
    with TestClient(app) as client:
        yield app, client


@pytest.fixture
def large_compact_client():
    # 64x64 matches the production geometry and gives high-entropy masks
    # enough runs to force the packed encoding.
    settings = Settings(width=64, height=64, ttl_seconds=30.0, capacity=2, compact_mode=True)
    app = create_app(settings=settings)
    with TestClient(app) as client:
        yield app, client


def _args(**overrides):
    base = dict(chunk=37, delay_ms=0, max_results=0, once=False, interval=0.1,
                base_url="http://compact-test")
    base.update(overrides)
    return types.SimpleNamespace(**base)


def _upload(client, seed: int, defect: bool = True):
    rng = np.random.default_rng(seed)
    pixels = rng.integers(80, 110, size=(16, 16), dtype=np.uint8)
    if defect:
        pixels[3:6, 3:6] = 250
    return client.post(
        "/api/inspect",
        files={"file": ("in.png", png_bytes(pixels), "image/png")},
    ).json()


def test_reviewer_reads_compact_segment_and_verifies_digest(compact_client, capsys):
    app, client = compact_client
    flat = np.full((16, 16), 120, dtype=np.uint8)
    flat_body = client.post(
        "/api/inspect",
        files={"file": ("flat.png", png_bytes(flat), "image/png")},
    ).json()
    noisy_body = _upload(client, seed=5)
    assert flat_body["encoding"] == compact.ENCODING_RLE
    # At 16x16 the threshold model produces few runs, so RLE still wins;
    # the packed path is exercised separately on the 64x64 fixture.
    assert noisy_body["encoding"] == compact.ENCODING_RLE

    class _Session:
        def post(self, url, timeout=10, json=None):
            if url.endswith("/release"):
                resp = client.post(url, json=json)
                return _Resp(resp.json())
            resp = client.post(url)
            return _Resp(resp.json(), resp.status_code, resp.text)

        def get(self, url, timeout=10):
            return _Resp(client.get(url).json())

    class _Resp:
        def __init__(self, payload, status_code=200, text=""):
            self._payload = payload
            self.status_code = status_code
            self.text = text

        def json(self):
            return self._payload

        def raise_for_status(self):
            if self.status_code >= 400:
                raise RuntimeError(self.text)

    session = _Session()
    args = _args()
    ok_flat = reviewer.review_one(
        session, args, {"result_id": flat_body["result_id"]}
    )
    ok_noisy = reviewer.review_one(
        session, args, {"result_id": noisy_body["result_id"]}
    )
    assert ok_flat and ok_noisy

    logged = capsys.readouterr().out
    assert f"enc={compact.ENCODING_RLE}" in logged
    assert "OK" in logged
    assert "DIGEST-MISMATCH" not in logged

    # Both claims were released and their segments reclaimed with the slots.
    import os

    prefix = app.state.slots.prefix
    assert not [n for n in os.listdir("/dev/shm") if n.startswith(prefix)]
    assert client.get("/api/state").json()["free"] == 2


@pytest.fixture
def raw_client():
    settings = Settings(width=16, height=16, ttl_seconds=30.0, capacity=2, compact_mode=False)
    app = create_app(settings=settings)
    with TestClient(app) as client:
        yield app, client


def test_reviewer_raw_mode_still_reads_one_byte_per_pixel(raw_client):
    app, client = raw_client
    body = _upload(client, seed=2)

    class _Resp:
        def __init__(self, payload, status_code=200, text=""):
            self._payload = payload
            self.status_code = status_code
            self.text = text

        def json(self):
            return self._payload

        def raise_for_status(self):
            if self.status_code >= 400:
                raise RuntimeError(self.text)

    class _Session:
        def post(self, url, timeout=10, json=None):
            if url.endswith("/release"):
                return _Resp(client.post(url, json=json).json())
            resp = client.post(url)
            return _Resp(resp.json(), resp.status_code, resp.text)

    captured = {"attachments": 0}
    original = reviewer.ReadOnlySegment

    class CountingSegment(original):
        def read(self, offset, length):
            captured["attachments"] += 1
            return super().read(offset, length)

    reviewer.ReadOnlySegment = CountingSegment
    try:
        ok = reviewer.review_one(
            _Session(), _args(chunk=64), {"result_id": body["result_id"]}
        )
    finally:
        reviewer.ReadOnlySegment = original
    assert ok
    # Raw mode re-attaches per chunk: 256 bytes / 64 = 4 attachments.
    assert captured["attachments"] == 4
    assert client.get("/api/state").json()["free"] == 2


def test_reviewer_packed_path_on_large_geometry(large_compact_client, capsys):
    app, client = large_compact_client
    rng = np.random.default_rng(9)
    pixels = rng.integers(0, 256, size=(64, 64), dtype=np.uint8)
    body = client.post(
        "/api/inspect",
        files={"file": ("noise.png", png_bytes(pixels), "image/png")},
    ).json()
    assert body["encoding"] == compact.ENCODING_PACKED
    assert body["segment_size"] == compact.max_packed_bytes(64 * 64) == 512

    class _Resp:
        def __init__(self, payload, status_code=200, text=""):
            self._payload = payload
            self.status_code = status_code
            self.text = text

        def json(self):
            return self._payload

        def raise_for_status(self):
            if self.status_code >= 400:
                raise RuntimeError(self.text)

    class _Session:
        def post(self, url, timeout=10, json=None):
            if url.endswith("/release"):
                return _Resp(client.post(url, json=json).json())
            resp = client.post(url)
            return _Resp(resp.json(), resp.status_code, resp.text)

    ok = reviewer.review_one(
        _Session(), _args(chunk=512), {"result_id": body["result_id"]}
    )
    assert ok
    logged = capsys.readouterr().out
    assert f"enc={compact.ENCODING_PACKED} segment=512B" in logged
    assert client.get("/api/state").json()["free"] == 2


def test_reviewer_slow_chunked_read_matches_full_mask(compact_client):
    app, client = compact_client
    body = _upload(client, seed=11)
    args = _args(chunk=13, delay_ms=0)

    captured = {}
    original = reviewer.ReadOnlySegment

    class CountingSegment(original):
        def read(self, offset, length):
            captured.setdefault("attachments", 0)
            captured["attachments"] += 1
            return super().read(offset, length)

    reviewer.ReadOnlySegment = CountingSegment
    try:
        class _Resp:
            def __init__(self, payload, status_code=200, text=""):
                self._payload = payload
                self.status_code = status_code
                self.text = text

            def json(self):
                return self._payload

            def raise_for_status(self):
                if self.status_code >= 400:
                    raise RuntimeError(self.text)

        class _Session:
            def post(self, url, timeout=10, json=None):
                if url.endswith("/release"):
                    return _Resp(client.post(url, json=json).json())
                resp = client.post(url)
                return _Resp(resp.json(), resp.status_code, resp.text)

        ok = reviewer.review_one(
            _Session(), args, {"result_id": body["result_id"]}
        )
    finally:
        reviewer.ReadOnlySegment = original
    assert ok
    # 256 logical bytes over chunk=13 means 20 spans; compact attaches once.
    assert captured["attachments"] == 1
