"""Two-slot shared-memory handoff between the API and local review processes.

State machine per slot::

    free --reserve--> reserved --commit--> published --claim--> held
      ^                   |                   |                    |
      |                 abort           expiry (unclaimed)      release
      +-------------------+-------------------+--------------------+
        (held slots are also reclaimed if their reader goes idle)

Two storage modes share the exact same state machine:

* **raw mode** (the original behaviour): ``capacity`` fixed-size named
  segments are created once at startup and every mask occupies one byte per
  pixel for the whole lifetime of the slot.
* **compact mode**: reserving a slot still happens before inference, but no
  shared segment exists while the slot is free.  Only after a mask is produced
  does ``commit`` encode it (see :mod:`app.compact`) and allocate a segment
  sized to the encoded length -- never more than ``ceil(pixels / 8)`` bytes,
  and at most 128 bytes for an RLE payload.  Releasing, reaping or aborting a
  compact slot unlinks its segment, so the segment is reclaimed together with
  the slot.  Every compact segment name carries the slot generation, so a late
  release from an old claim can never touch a new mask.

* ``published`` results may be claimed exactly once and only before their
  deadline.  A result that is never claimed before the deadline is reaped and
  its slot returns to the pool.
* ``held`` results never expire with the publish deadline: the holder may keep
  reading past it for as long as it wants.  Only an explicit release (or a
  dropped stream in the API layer) frees the slot.
* Each claim carries a random ``claim_token`` and each slot identifies its
  current result by id.  ``release`` only acts when *both* match the slot's
  current occupant, so a delayed release from an older claim can never free a
  result that has since taken over the slot.
* All transitions happen under one ``threading.Lock``; the API only enters it
  for short, non-blocking sections.
* Held claims do not expire with the publish deadline, but an *idle* claim is
  reaped after ``claim_idle_timeout`` seconds without a read.  That is the
  safety net for a reader that dies without releasing; it is refreshed on
  every read, so a slow-but-live reader is never evicted.
"""

from __future__ import annotations

import hashlib
import os
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from multiprocessing import shared_memory
from typing import Callable, Optional

import numpy as np

from . import compact

STATUS_FREE = "free"
STATUS_RESERVED = "reserved"
STATUS_PUBLISHED = "published"
STATUS_HELD = "held"


class SlotsExhausted(RuntimeError):
    """No slot can accept a new result right now."""


def _create_segment(name: str, size: int) -> shared_memory.SharedMemory:
    """Create a fresh segment, clearing a stale leftover from a crashed run.

    POSIX ``/dev/shm`` entries outlive a killed process; without this, a
    restart would fail with ``FileExistsError``.
    """
    try:
        return shared_memory.SharedMemory(name=name, create=True, size=size)
    except FileExistsError:
        stale = shared_memory.SharedMemory(name=name, create=False, size=size)
        try:
            stale.close()
            stale.unlink()
        finally:
            pass
        return shared_memory.SharedMemory(name=name, create=True, size=size)


class ClaimRejected(RuntimeError):
    """The result cannot be claimed (unknown, expired, or already claimed)."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass
class Slot:
    index: int
    shm: Optional[shared_memory.SharedMemory]
    size: int
    status: str = STATUS_FREE
    result_id: Optional[str] = None
    expires_at: float = 0.0  # monotonic publish deadline
    claim_token: Optional[str] = None
    reservation_id: Optional[str] = None
    claimed_at: float = 0.0
    last_read_at: float = 0.0
    owner: Optional[str] = None
    generation: int = 0
    stats: dict = field(default_factory=dict)
    digest: str = ""
    # Compact-mode bookkeeping (raw slots stay on compact.ENCODING_RAW).
    encoding: str = compact.ENCODING_RAW
    segment_size: int = 0


@dataclass(frozen=True)
class Reservation:
    slot_index: int
    reservation_id: str


@dataclass(frozen=True)
class Published:
    result_id: str
    slot_index: int
    ttl_seconds: float
    expires_at: float
    digest: str
    encoding: str = compact.ENCODING_RAW
    segment_size: int = 0


@dataclass(frozen=True)
class Claim:
    result_id: str
    claim_token: str
    shm_name: str
    size: int
    width: int
    height: int
    claimed_at: float
    publish_expires_at: float
    stats: dict
    digest: str
    encoding: str = compact.ENCODING_RAW
    segment_size: int = 0


class SlotManager:
    def __init__(
        self,
        width: int,
        height: int,
        capacity: int = 2,
        prefix: Optional[str] = None,
        clock: Callable[[], float] = time.monotonic,
        claim_idle_timeout: Optional[float] = 120.0,
        compact_mode: bool = False,
    ) -> None:
        if width <= 0 or height <= 0:
            raise ValueError("width and height must be positive")
        if capacity < 1:
            raise ValueError("capacity must be at least 1")

        self.width = width
        self.height = height
        self.byte_size = width * height
        self.capacity = capacity
        self.compact_mode = bool(compact_mode)
        self.compact_cap = compact.max_packed_bytes(self.byte_size)
        self.prefix = prefix or f"gsb-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        self._clock = clock
        self.claim_idle_timeout = claim_idle_timeout
        self._lock = threading.Lock()
        self._slots: list[Slot] = []
        self._by_result: dict[str, Slot] = {}
        self._closed = False
        self._generation = 0
        self._events: deque[dict] = deque(maxlen=200)

        created: list[Slot] = []
        try:
            for index in range(capacity):
                if self.compact_mode:
                    # No segment yet: compact slots only allocate once a mask
                    # has actually been produced.
                    slot = Slot(index=index, shm=None, size=self.byte_size)
                else:
                    name = f"{self.prefix}-{index}"
                    shm = _create_segment(name, self.byte_size)
                    slot = Slot(
                        index=index,
                        shm=shm,
                        size=self.byte_size,
                        segment_size=self.byte_size,
                    )
                created.append(slot)
                self._slots.append(slot)
        except Exception:
            for slot in created:
                self._close_slot_segment(slot)
            raise

    # -- helpers -------------------------------------------------------
    def _now(self) -> float:
        return self._clock()

    def _event(self, kind: str, **fields) -> None:
        self._events.append({"kind": kind, "at": round(self._now(), 6), **fields})

    def events(self) -> list[dict]:
        with self._lock:
            return list(self._events)

    def _find_free(self) -> Optional[Slot]:
        for slot in self._slots:
            if slot.status == STATUS_FREE:
                return slot
        return None

    def _close_slot_segment(self, slot: Slot) -> None:
        """Detach and (where possible) unlink a slot's current segment."""
        if slot.shm is None:
            return
        shm = slot.shm
        slot.shm = None
        try:
            shm.close()
        finally:
            try:
                shm.unlink()
            except FileNotFoundError:
                pass

    def _clear(self, slot: Slot) -> None:
        if self.compact_mode:
            # The per-occupant segment dies with the slot; the generation in
            # its name guarantees a fresh segment for the next occupant.
            self._close_slot_segment(slot)
        else:
            # Overwrite the payload so a freed slot never leaks the old mask.
            slot.shm.buf[: slot.size] = bytes(slot.size)
        slot.status = STATUS_FREE
        slot.result_id = None
        slot.expires_at = 0.0
        slot.claim_token = None
        slot.reservation_id = None
        slot.claimed_at = 0.0
        slot.last_read_at = 0.0
        slot.owner = None
        slot.stats = {}
        slot.digest = ""
        slot.encoding = compact.ENCODING_RAW
        slot.segment_size = 0

    def _expire_published_locked(self) -> list[dict]:
        now = self._now()
        expired: list[dict] = []
        for slot in self._slots:
            if slot.status == STATUS_PUBLISHED and slot.expires_at <= now:
                expired.append(
                    {
                        "slot": slot.index,
                        "result_id": slot.result_id,
                        "reason": "expired_unclaimed",
                    }
                )
                self._event(
                    "expired",
                    slot=slot.index,
                    result_id=slot.result_id,
                )
                self._by_result.pop(slot.result_id, None)
                self._clear(slot)
            elif (
                slot.status == STATUS_HELD
                and self.claim_idle_timeout is not None
                and now - max(slot.last_read_at, slot.claimed_at)
                > self.claim_idle_timeout
            ):
                expired.append(
                    {
                        "slot": slot.index,
                        "result_id": slot.result_id,
                        "reason": "idle_claim_reclaimed",
                    }
                )
                self._event(
                    "idle_claim_reclaimed",
                    slot=slot.index,
                    result_id=slot.result_id,
                )
                self._by_result.pop(slot.result_id, None)
                self._clear(slot)
        return expired

    # -- produce / publish --------------------------------------------
    def reserve(self) -> Reservation:
        """Book a free slot before inference starts."""
        with self._lock:
            self._expire_published_locked()
            slot = self._find_free()
            if slot is None:
                raise SlotsExhausted(
                    "shared-memory slots are full; retry later (model was not run)"
                )
            reservation_id = uuid.uuid4().hex
            slot.status = STATUS_RESERVED
            slot.reservation_id = reservation_id
            slot.result_id = None
            slot.expires_at = 0.0
            slot.claim_token = None
            slot.claimed_at = 0.0
            slot.last_read_at = 0.0
            slot.owner = None
            slot.stats = {}
            slot.digest = ""
            slot.encoding = compact.ENCODING_RAW
            slot.segment_size = 0
            return Reservation(slot_index=slot.index, reservation_id=reservation_id)

    def abort(self, reservation: Reservation) -> bool:
        """Return a reserved slot after a failure (no-op once committed)."""
        with self._lock:
            slot = self._slots[reservation.slot_index]
            if (
                slot.status == STATUS_RESERVED
                and slot.reservation_id == reservation.reservation_id
            ):
                self._clear(slot)
                self._event("aborted", slot=slot.index)
                return True
            return False

    def _commit_compact_locked(
        self, slot: Slot, payload: np.ndarray, raw: bytes
    ) -> tuple[str, bytes]:
        """Encode the mask and allocate a segment sized to the encoding."""
        encoding, encoded = compact.encode_mask(payload)
        if len(encoded) > self.compact_cap or len(encoded) <= 0:
            raise RuntimeError("compact encoding violates the segment size bound")
        if encoding == compact.ENCODING_RLE and len(encoded) > compact.RLE_BYTES_LIMIT:
            raise RuntimeError("RLE encoding violates its 128-byte bound")

        # The generation only advances once the segment actually exists, so a
        # failed allocation never burns a generation.
        generation = self._generation + 1
        name = f"{self.prefix}-{slot.index}-g{generation}"
        # Sized exactly to the encoded payload; allocation happens only now.
        shm = _create_segment(name, len(encoded))
        try:
            shm.buf[: len(encoded)] = encoded
        except Exception:
            shm.close()
            shm.unlink()
            raise
        self._generation = generation
        slot.shm = shm
        slot.encoding = encoding
        slot.segment_size = len(encoded)
        slot.generation = generation
        # The digest always describes the *original* raw mask bytes.
        slot.digest = hashlib.sha256(raw).hexdigest()
        return encoding, encoded

    def commit(
        self,
        reservation: Reservation,
        mask: np.ndarray,
        ttl_seconds: float,
        stats: dict,
    ) -> Published:
        """Copy the mask into the reserved slot and make it claimable."""
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")
        payload = np.ascontiguousarray(mask, dtype=np.uint8).reshape(-1)
        if payload.size != self.byte_size:
            raise ValueError(
                f"mask has {payload.size} bytes, slot expects {self.byte_size}"
            )
        raw = payload.tobytes()
        with self._lock:
            slot = self._slots[reservation.slot_index]
            if (
                slot.status != STATUS_RESERVED
                or slot.reservation_id != reservation.reservation_id
            ):
                raise RuntimeError("reservation is no longer valid")

            encoding = compact.ENCODING_RAW
            segment_size = self.byte_size
            try:
                if self.compact_mode:
                    encoding, _encoded = self._commit_compact_locked(slot, payload, raw)
                    segment_size = slot.segment_size
                else:
                    slot.shm.buf[: self.byte_size] = raw
                    slot.encoding = compact.ENCODING_RAW
                    slot.segment_size = self.byte_size
                    self._generation += 1
                    slot.generation = self._generation
                    slot.digest = hashlib.sha256(raw).hexdigest()
            except Exception:
                # Publishing failed: hand the slot back with no occupant.
                self._clear(slot)
                raise

            result_id = uuid.uuid4().hex
            slot.status = STATUS_PUBLISHED
            slot.result_id = result_id
            slot.reservation_id = None
            slot.expires_at = self._now() + float(ttl_seconds)
            slot.claim_token = None
            slot.claimed_at = 0.0
            slot.last_read_at = 0.0
            slot.stats = dict(stats or {})
            self._by_result[result_id] = slot
            self._event(
                "published",
                slot=slot.index,
                result_id=result_id,
                encoding=slot.encoding,
                segment_size=slot.segment_size,
            )
            return Published(
                result_id=result_id,
                slot_index=slot.index,
                ttl_seconds=float(ttl_seconds),
                expires_at=slot.expires_at,
                digest=slot.digest,
                encoding=slot.encoding,
                segment_size=segment_size,
            )

    def publish(self, mask: np.ndarray, ttl_seconds: float, stats: dict) -> Published:
        """Convenience wrapper: reserve + commit in one step."""
        reservation = self.reserve()
        try:
            return self.commit(reservation, mask, ttl_seconds, stats)
        except Exception:
            self.abort(reservation)
            raise

    # -- consume -------------------------------------------------------
    def claim(self, result_id: str, owner: Optional[str] = None) -> Claim:
        with self._lock:
            self._expire_published_locked()
            slot = self._by_result.get(result_id)
            if slot is None:
                raise ClaimRejected(
                    "not_claimable",
                    "result is unknown, expired before claim, or already claimed",
                )
            if slot.status != STATUS_PUBLISHED:
                raise ClaimRejected("already_claimed", "result has already been claimed")
            if slot.expires_at <= self._now():
                self._by_result.pop(result_id, None)
                self._clear(slot)
                raise ClaimRejected("expired", "result expired before claim")
            token = uuid.uuid4().hex
            slot.status = STATUS_HELD
            slot.claim_token = token
            slot.claimed_at = self._now()
            slot.last_read_at = slot.claimed_at
            slot.owner = owner
            self._event("claimed", slot=slot.index, result_id=result_id, owner=owner)
            return self._claim_view(slot, token)

    def validate_claim(self, result_id: str, claim_token: str) -> Claim:
        """Check an existing claim without consuming anything."""
        with self._lock:
            slot = self._by_result.get(result_id)
            if (
                slot is None
                or slot.status != STATUS_HELD
                or slot.claim_token != claim_token
            ):
                raise ClaimRejected(
                    "claim_not_held", "claim is no longer held (released or stale)"
                )
            return self._claim_view(slot, claim_token)

    def read_chunk(
        self, result_id: str, claim_token: str, offset: int, length: int
    ) -> bytes:
        """Copy a chunk of *original mask bytes* out of a held slot.

        Raw slots return the stored bytes directly; compact slots decode only
        the requested span, so a slow reader never expands the whole mask.
        Held claims survive the publish deadline.
        """
        with self._lock:
            slot = self._by_result.get(result_id)
            if (
                slot is None
                or slot.status != STATUS_HELD
                or slot.claim_token != claim_token
            ):
                raise ClaimRejected(
                    "claim_not_held", "claim is no longer held (released or stale)"
                )
            if offset < 0 or length <= 0 or offset >= slot.size:
                return b""
            slot.last_read_at = self._now()
            end = min(offset + length, slot.size)
            if not self.compact_mode:
                return bytes(slot.shm.buf[offset:end])

            # Compact: read the encoded segment and expand just this span.
            encoded = bytes(slot.shm.buf[: slot.segment_size])
            return compact.decode_span(
                slot.encoding,
                encoded,
                start=offset,
                end=end,
                pixel_count=self.byte_size,
            )

    def release(self, result_id: str, claim_token: str) -> dict:
        """Release a claim.  Stale/duplicate releases are harmless no-ops."""
        with self._lock:
            slot = self._by_result.get(result_id)
            if slot is None:
                self._event("release_ignored", result_id=result_id, reason="unknown")
                return {"released": False, "reason": "stale_or_unknown_result"}
            if slot.status != STATUS_HELD or slot.claim_token != claim_token:
                self._event("release_ignored", result_id=result_id, reason="stale")
                return {"released": False, "reason": "stale_claim_token"}
            self._by_result.pop(result_id, None)
            self._event(
                "released",
                slot=slot.index,
                result_id=result_id,
                encoding=slot.encoding,
            )
            self._clear(slot)
            return {"released": True, "slot": slot.index}

    def drain(
        self, result_id: str, claim_token: str, chunk_size: int = 4096
    ) -> bytes:
        """Copy the whole mask out of a held slot (review-process convenience)."""
        claim = self.validate_claim(result_id, claim_token)
        parts = []
        offset = 0
        while offset < claim.size:
            chunk = self.read_chunk(
                result_id, claim_token, offset, min(chunk_size, claim.size - offset)
            )
            if not chunk:
                break
            parts.append(chunk)
            offset += len(chunk)
        return b"".join(parts)

    def sweep(self) -> list[dict]:
        with self._lock:
            return self._expire_published_locked()

    # -- introspection -------------------------------------------------
    def lookup(self, result_id: str) -> Optional[dict]:
        with self._lock:
            self._expire_published_locked()
            slot = self._by_result.get(result_id)
            if slot is None:
                return None
            now = self._now()
            return {
                "result_id": result_id,
                "slot": slot.index,
                "state": slot.status,
                "width": self.width,
                "height": self.height,
                "size": slot.size,
                "encoding": slot.encoding,
                "segment_size": slot.segment_size,
                "stats": dict(slot.stats),
                "expires_in": round(max(0.0, slot.expires_at - now), 3)
                if slot.status == STATUS_PUBLISHED
                else None,
                "held_for": round(now - slot.claimed_at, 3)
                if slot.status == STATUS_HELD
                else None,
            }

    def list_published(self) -> list[dict]:
        with self._lock:
            self._expire_published_locked()
            now = self._now()
            items = []
            for slot in self._slots:
                if slot.status != STATUS_PUBLISHED:
                    continue
                items.append(
                    {
                        "result_id": slot.result_id,
                        "slot": slot.index,
                        "width": self.width,
                        "height": self.height,
                        "size": slot.size,
                        "encoding": slot.encoding,
                        "segment_size": slot.segment_size,
                        "expires_in": round(max(0.0, slot.expires_at - now), 3),
                        "stats": dict(slot.stats),
                    }
                )
            return items

    def snapshot(self) -> dict:
        with self._lock:
            self._expire_published_locked()
            now = self._now()
            slots = []
            for slot in self._slots:
                slots.append(
                    {
                        "slot": slot.index,
                        "status": slot.status,
                        "result_id": slot.result_id,
                        "encoding": slot.encoding,
                        "segment_size": slot.segment_size,
                        "logical_size": slot.size,
                        "expires_in": round(max(0.0, slot.expires_at - now), 3)
                        if slot.status == STATUS_PUBLISHED
                        else None,
                    }
                )
            return {
                "capacity": self.capacity,
                "free": sum(1 for s in self._slots if s.status == STATUS_FREE),
                "compact_mode": self.compact_mode,
                "compact_cap_bytes": self.compact_cap if self.compact_mode else None,
                "slots": slots,
            }

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            for slot in self._slots:
                self._close_slot_segment(slot)
            self._slots.clear()
            self._by_result.clear()

    def _claim_view(self, slot: Slot, token: str) -> Claim:
        return Claim(
            result_id=slot.result_id or "",
            claim_token=token,
            shm_name=slot.shm.name if slot.shm is not None else "",
            size=slot.size,
            width=self.width,
            height=self.height,
            claimed_at=slot.claimed_at,
            publish_expires_at=slot.expires_at,
            stats=dict(slot.stats),
            digest=slot.digest,
            encoding=slot.encoding,
            segment_size=slot.segment_size,
        )
