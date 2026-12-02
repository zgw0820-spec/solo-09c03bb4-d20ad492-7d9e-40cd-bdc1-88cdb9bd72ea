"""Compact shared-memory encoding for binary defect masks.

Two encodings, both laid out row-major over the flattened (H*W) mask:

* ``packed``: one bit per pixel, most-significant bit first inside each byte,
  bit 1 meaning a defective (non-zero) pixel.  The last byte is padded with
  zero bits, so the payload is exactly ``ceil(pixels / 8)`` bytes long.
* ``rle``: a leading byte carrying the first pixel's colour (0 or 1), a
  little-endian uint16 run count, then that many uint16 run lengths, counting
  same-colour runs of the flattened mask.  It is only eligible when the mask
  has at most :data:`RLE_RUN_LIMIT` runs; the body then stays within
  :data:`RLE_BYTES_LIMIT` bytes.

A compact segment therefore never exceeds ``ceil(pixels / 8)`` bytes, and an
RLE segment additionally stays within 128 bytes.  Decoding reproduces the
original 0/255 mask byte for byte.  Span decoding expands only a requested
byte window, which lets a slow reader decode just the current chunk instead of
the whole mask.
"""

from __future__ import annotations

import struct

import numpy as np

ENCODING_RAW = "raw"
ENCODING_PACKED = "packed"
ENCODING_RLE = "rle"

#: Eligibility cap for the run-length encoding.
RLE_RUN_LIMIT = 16
#: Hard size cap for an RLE segment (2-byte count + at most 16 uint16 runs).
RLE_BYTES_LIMIT = 128
#: Largest run length representable by a uint16.
_MAX_U16 = 0xFFFF


def max_packed_bytes(pixel_count: int) -> int:
    """Upper bound for any compact segment of this mask."""
    if pixel_count <= 0:
        raise ValueError("pixel_count must be positive")
    return (pixel_count + 7) // 8


def _flatten(mask: np.ndarray) -> np.ndarray:
    flat = np.ascontiguousarray(mask, dtype=np.uint8).reshape(-1)
    return flat


def pack_mask(mask: np.ndarray) -> bytes:
    """Bit-pack a mask: one bit per pixel, MSB first, zero tail padding."""
    flat = _flatten(mask)
    count = flat.size
    out = bytearray(max_packed_bytes(count))
    bits = flat != 0
    for index, is_set in enumerate(bits):
        if is_set:
            out[index >> 3] |= 0x80 >> (index & 7)
    return bytes(out)


def rle_encode(mask: np.ndarray) -> bytes | None:
    """Run-length encode a mask, or return ``None`` when not eligible.

    Eligibility requires at most :data:`RLE_RUN_LIMIT` same-colour runs and no
    run longer than 65535 pixels.  The returned body is a uint16 run count
    followed by uint16 run lengths, all little-endian.
    """
    flat = _flatten(mask)
    if flat.size == 0:
        return None
    # Boundaries where the colour changes, plus the implicit outer edges.
    change = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    boundaries = np.concatenate(([0], change, [flat.size]))
    runs = np.diff(boundaries)
    if runs.size > RLE_RUN_LIMIT or np.any(runs > _MAX_U16):
        return None
    # Record the first colour explicitly so an all-255 mask is unambiguous.
    first_colour = int(bool(flat[0]))
    body = bytes((first_colour,)) + struct.pack("<H", int(runs.size))
    body += runs.astype("<u2").tobytes()
    if len(body) > RLE_BYTES_LIMIT:  # defensive; mathematically unreachable
        return None
    return body


def encode_mask(mask: np.ndarray) -> tuple[str, bytes]:
    """Choose the smallest eligible compact encoding for ``mask``.

    Returns ``(encoding, payload)``.  The payload length never exceeds
    ``ceil(pixels / 8)``; an RLE payload additionally stays within 128 bytes.
    """
    flat = _flatten(mask)
    pixel_count = flat.size
    cap = max_packed_bytes(pixel_count)

    packed = pack_mask(flat)
    if len(packed) != cap:  # pragma: no cover - invariant of pack_mask
        raise RuntimeError("packed payload violates its own size bound")

    rle = rle_encode(flat)
    if rle is not None and len(rle) > RLE_BYTES_LIMIT:  # pragma: no cover
        rle = None
    if rle is not None and len(rle) <= len(packed):
        if len(rle) > cap:  # pragma: no cover - invariant of the limits
            raise RuntimeError("rle payload exceeds the compact size cap")
        return ENCODING_RLE, rle
    return ENCODING_PACKED, packed


# -- decoding ---------------------------------------------------------------
def _u8_from_bit(is_set: bool) -> int:
    return 255 if is_set else 0


def decode_packed(payload: bytes, pixel_count: int) -> bytes:
    """Decode a whole bit-packed payload back into 0/255 mask bytes."""
    return decode_packed_span(payload, 0, pixel_count, bit_offset=0)


def decode_packed_span(
    payload: bytes, start: int, end: int, bit_offset: int = 0
) -> bytes:
    """Decode only mask pixels ``[start, end)`` from a packed payload.

    ``bit_offset`` is the absolute pixel index of the first bit carried in
    ``payload[0]``; pass 0 when ``payload`` is the whole segment.
    """
    if start < 0 or end < start or bit_offset < 0:
        raise ValueError("invalid packed span")
    out = bytearray(end - start)
    for out_index, pixel_index in enumerate(range(start, end)):
        absolute = bit_offset + pixel_index
        byte = payload[absolute >> 3]
        is_set = bool(byte & (0x80 >> (absolute & 7)))
        out[out_index] = _u8_from_bit(is_set)
    return bytes(out)


def _iter_runs(payload: bytes):
    if len(payload) < 3:
        raise ValueError("truncated RLE payload")
    first_colour = payload[0]
    if first_colour not in (0, 1):
        raise ValueError("invalid RLE starting colour")
    (run_count,) = struct.unpack_from("<H", payload, 1)
    expected = 3 + 2 * run_count
    if expected > len(payload):
        raise ValueError("truncated RLE payload")
    lengths = struct.unpack_from(f"<{run_count}H", payload, 3)
    return first_colour, lengths


def decode_rle(payload: bytes, pixel_count: int) -> bytes:
    """Decode a whole RLE payload back into 0/255 mask bytes."""
    return decode_rle_span(payload, 0, pixel_count, pixel_count)


def decode_rle_span(
    payload: bytes, start: int, end: int, pixel_count: int
) -> bytes:
    """Decode only mask pixels ``[start, end)`` from an RLE payload.

    The leading byte says whether the first run is colour 0 (clean) or 1
    (defective); colours then alternate per run.
    """
    if start < 0 or end < start or end > pixel_count:
        raise ValueError("invalid RLE span")
    first_colour, lengths = _iter_runs(payload)
    if sum(lengths) != pixel_count:
        raise ValueError("RLE run lengths do not cover the mask")
    out = bytearray(end - start)
    pos = 0
    out_index = 0
    for run_index, run_length in enumerate(lengths):
        run_end = pos + run_length
        is_set = bool(first_colour ^ (run_index % 2))
        value = _u8_from_bit(is_set)
        overlap_start = max(pos, start)
        overlap_end = min(run_end, end)
        if overlap_end > overlap_start:
            out[out_index + (overlap_start - start): out_index + (overlap_end - start)] = (
                bytes((value,)) * (overlap_end - overlap_start)
            )
        pos = run_end
        if pos >= end:
            break
    return bytes(out)


def decode(encoding: str, payload: bytes, pixel_count: int) -> bytes:
    """Decode a whole compact payload back into the original mask bytes."""
    if encoding == ENCODING_PACKED:
        data = decode_packed(payload, pixel_count)
    elif encoding == ENCODING_RLE:
        data = decode_rle(payload, pixel_count)
    else:
        raise ValueError(f"unknown compact encoding {encoding!r}")
    if len(data) != pixel_count:  # pragma: no cover - invariant
        raise RuntimeError("decoded payload has the wrong length")
    return data


def decode_span(
    encoding: str,
    payload: bytes,
    start: int,
    end: int,
    pixel_count: int,
    bit_offset: int = 0,
) -> bytes:
    """Decode just the mask pixels ``[start, end)`` of a compact payload."""
    if encoding == ENCODING_PACKED:
        return decode_packed_span(payload, start, end, bit_offset=bit_offset)
    if encoding == ENCODING_RLE:
        return decode_rle_span(payload, start, end, pixel_count)
    raise ValueError(f"unknown compact encoding {encoding!r}")
