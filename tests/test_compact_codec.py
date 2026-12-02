"""Unit tests for the compact mask codec (:mod:`app.compact`)."""

import struct

import numpy as np
import pytest

from app import compact


def test_max_packed_bytes_is_ceil_pixels_over_eight():
    assert compact.max_packed_bytes(1) == 1
    assert compact.max_packed_bytes(8) == 1
    assert compact.max_packed_bytes(9) == 2
    assert compact.max_packed_bytes(4096) == 512
    with pytest.raises(ValueError):
        compact.max_packed_bytes(0)


def test_packed_uses_msb_first_and_zero_tail_padding():
    mask = np.array([[255, 0, 255, 0, 0, 0, 0, 0]], dtype=np.uint8)
    payload = compact.pack_mask(mask)
    assert payload == bytes((0b10100000,))
    mask9 = np.array([[255, 0, 255, 0, 0, 0, 0, 0, 255]], dtype=np.uint8)
    payload9 = compact.pack_mask(mask9)
    assert payload9 == bytes((0b10100000, 0b10000000))


def test_packed_round_trip_with_trailing_padding():
    mask = np.array([[255, 0, 0, 0, 0, 0, 0, 0, 0, 255]], dtype=np.uint8)
    payload = compact.pack_mask(mask)
    assert len(payload) == 2
    assert compact.decode_packed(payload, 10) == mask.tobytes()


def test_flat_masks_use_rle_and_fit_in_128_bytes():
    for fill in (0, 255):
        mask = np.full((64, 64), fill, dtype=np.uint8)
        encoding, payload = compact.encode_mask(mask)
        assert encoding == compact.ENCODING_RLE
        assert len(payload) <= compact.RLE_BYTES_LIMIT
        assert compact.decode(encoding, payload, mask.size) == mask.tobytes()


def test_rle_records_starting_colour():
    all_set = np.full((4, 4), 255, dtype=np.uint8)
    payload_set = compact.rle_encode(all_set)
    assert payload_set is not None and payload_set[0] == 1
    all_clear = np.zeros((4, 4), dtype=np.uint8)
    payload_clear = compact.rle_encode(all_clear)
    assert payload_clear is not None and payload_clear[0] == 0
    # Round trip through the full decoder as well.
    assert compact.decode(compact.ENCODING_RLE, payload_set, 16) == all_set.tobytes()
    assert compact.decode(compact.ENCODING_RLE, payload_clear, 16) == all_clear.tobytes()


def test_rle_eligible_at_16_runs_but_not_17():
    bands = [np.full(256, 255 if i % 2 else 0, dtype=np.uint8) for i in range(16)]
    mask16 = np.concatenate(bands).reshape(64, 64)
    encoding16, payload16 = compact.encode_mask(mask16)
    assert encoding16 == compact.ENCODING_RLE
    assert len(payload16) <= compact.RLE_BYTES_LIMIT
    assert compact.decode(encoding16, payload16, 4096) == mask16.tobytes()

    pieces = [
        np.full(4096 // 17, 255 if i % 2 else 0, dtype=np.uint8) for i in range(17)
    ]
    flat17 = np.concatenate(pieces)
    flat17 = np.concatenate([flat17, np.zeros(4096 - flat17.size, dtype=np.uint8)])
    mask17 = flat17.reshape(64, 64)
    encoding17, payload17 = compact.encode_mask(mask17)
    assert encoding17 == compact.ENCODING_PACKED
    assert compact.decode(encoding17, payload17, 4096) == mask17.tobytes()


def test_encoded_payload_never_exceeds_packed_cap():
    rng = np.random.default_rng(11)
    for trial in range(50):
        mask = (rng.random((64, 64)) > rng.random()).astype(np.uint8) * 255
        encoding, payload = compact.encode_mask(mask)
        assert len(payload) <= compact.max_packed_bytes(mask.size)
        assert compact.decode(encoding, payload, mask.size) == mask.tobytes()


def test_noisy_mask_prefers_packed_and_is_exact():
    rng = np.random.default_rng(3)
    mask = (rng.random((64, 64)) > 0.5).astype(np.uint8) * 255
    encoding, payload = compact.encode_mask(mask)
    assert encoding == compact.ENCODING_PACKED
    assert len(payload) == 512
    assert compact.decode(encoding, payload, 4096) == mask.tobytes()


def test_span_decode_matches_raw_mask_at_every_boundary():
    rng = np.random.default_rng(5)
    masks = [
        np.zeros((16, 16), dtype=np.uint8),
        np.full((16, 16), 255, dtype=np.uint8),
        (rng.random((16, 16)) > 0.5).astype(np.uint8) * 255,
    ]
    for mask in masks:
        encoding, payload = compact.encode_mask(mask)
        raw = mask.tobytes()
        for cut in range(mask.size + 1):
            assert compact.decode_span(encoding, payload, 0, cut, mask.size) == raw[:cut]
            assert compact.decode_span(encoding, payload, cut, mask.size, mask.size) == raw[cut:]
        for start in range(0, mask.size, 7):
            for length in (1, 3, 13, 64):
                end = min(start + length, mask.size)
                got = compact.decode_span(encoding, payload, start, end, mask.size)
                assert got == raw[start:end]


def test_truncated_rle_is_rejected():
    good = np.zeros((8, 8), dtype=np.uint8)
    _, payload = compact.encode_mask(good)
    with pytest.raises(ValueError):
        compact.decode_rle(payload[:-1], 64)
    with pytest.raises(ValueError):
        compact.decode_rle(b"\x00\x02", 64)


def test_rle_lengths_must_cover_the_whole_mask():
    # One run claimed, but its length does not cover the pixel count.
    bogus = bytes((0,)) + struct.pack("<H", 1) + struct.pack("<H", 10)
    with pytest.raises(ValueError):
        compact.decode_rle(bogus, 64)


def test_invalid_encoding_name_rejected():
    with pytest.raises(ValueError):
        compact.decode("nope", b"\x00", 8)
    with pytest.raises(ValueError):
        compact.decode_span("nope", b"\x00", 0, 1, 8)
