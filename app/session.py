"""Per-session streaming state and the chunk -> text algorithm.

Invariant that makes chunked decoding equal to one-shot decoding: every frame
is scored with exactly the same +-2 frame window, wherever a block boundary
falls.

A session therefore keeps a raw tail of at most ``RETAINED_FRAMES`` frames --
the (at most two) frames still waiting for their right neighbours plus up to
two already-scored frames that serve as left context.  That state is
constant-sized; nothing grows with the length of the recording.

The price of chunking is that the retained tail is re-extracted whenever the
next block arrives.  Each response reports ``frames_extracted`` (frames whose
features this request actually computed) and ``frames_reused`` (frames it
recomputed), so the duplicated work is visible.

All position bookkeeping uses absolute frame counters, so the retained window
is independent of the recording's length or the number of blocks.

Durability
----------
When a session is backed by a :class:`~app.store.SessionStore`, every
committed block writes the decoding progress *and* the receipt of that block
into one atomically replaced record.  Progress, accumulated text, counters,
CTC state (``last_label``), the retained tail, and the receipt therefore
become durable together or not at all.  A store failure raises
``CommitFailed`` and leaves the in-memory session exactly at the previous
commit, so a client can retry the same block.

The most recent committed block is identified by ``seq`` plus a SHA-256 of
its PCM and its ``final`` flag.  Re-sending it byte-for-byte returns the
original receipt without touching the model; changing either the audio or the
final flag is a ``CommitConflict``.
"""

from __future__ import annotations

import base64
import hashlib
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from .config import CONTEXT_FRAMES, FEATURE_DIM, FRAME_BYTES, RETAINED_FRAMES
from .decoder import score_features
from .features import extract_features, frame_count, pcm_to_frames
from .model import get_model
from .store import STATE_VERSION, SessionStore

_ZERO_CTX = np.zeros((CONTEXT_FRAMES, FEATURE_DIM), dtype=np.float64)


class SessionError(Exception):
    status_code = 400


class SessionNotFound(SessionError):
    status_code = 404


class SessionFinished(SessionError):
    status_code = 409


class SequenceMismatch(SessionError):
    status_code = 409

    def __init__(self, expected: int, received: int) -> None:
        super().__init__(
            f"chunk sequence mismatch: expected seq={expected}, "
            f"received seq={received}; chunk rejected, session still expects "
            f"seq={expected}"
        )
        self.expected = expected
        self.received = received


class CommitConflict(SessionError):
    """The last committed seq was replayed with different content/final flag."""

    status_code = 409

    def __init__(self, seq: int, final: bool, expected_final: bool) -> None:
        super().__init__(
            f"seq={seq} is already committed with different content: the PCM "
            f"payload and the final flag must match the original block "
            f"(original final={expected_final}, received final={final})"
        )
        self.seq = seq
        self.final = final
        self.expected_final = expected_final


class BadPayload(SessionError):
    status_code = 422


class CommitFailed(SessionError):
    """The state could not be made durable; nothing was committed."""

    status_code = 503


@dataclass
class ChunkResult:
    seq: int
    final: bool
    new_text: str
    text: str
    tail_text: str | None
    frames_in_block: int
    frames_extracted: int
    frames_reused: int
    frames_scored: int
    retained_frames_after: int
    next_seq: int
    done: bool
    replayed: bool = False

    def to_receipt(self) -> dict:
        """API-shaped receipt, stored verbatim for replay.

        ``replayed`` is transport metadata, not part of the receipt, so a
        replay returns byte-for-byte the same receipt as the original commit.
        """
        return {
            "seq": self.seq,
            "final": self.final,
            "next_seq": self.next_seq,
            "done": self.done,
            "new_text": self.new_text,
            "tail_text": self.tail_text,
            "text": self.text,
            "frames_in_block": self.frames_in_block,
            "frames_extracted": self.frames_extracted,
            "frames_reused": self.frames_reused,
            "frames_scored": self.frames_scored,
            "retained_frames": self.retained_frames_after,
        }

    @classmethod
    def from_receipt(cls, receipt: dict, session_id: str) -> "ChunkResult":
        try:
            return cls(
                seq=int(receipt["seq"]),
                final=bool(receipt["final"]),
                new_text=str(receipt["new_text"]),
                text=str(receipt["text"]),
                tail_text=receipt["tail_text"],
                frames_in_block=int(receipt["frames_in_block"]),
                frames_extracted=int(receipt["frames_extracted"]),
                frames_reused=int(receipt["frames_reused"]),
                frames_scored=int(receipt["frames_scored"]),
                retained_frames_after=int(receipt["retained_frames"]),
                next_seq=int(receipt["next_seq"]),
                done=bool(receipt["done"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"session {session_id} has a malformed receipt: {exc}"
            ) from exc


@dataclass
class StreamingSession:
    session_id: str
    next_seq: int = 0
    done: bool = False
    text: str = ""
    last_label: int | None = None
    kept_pcm: bytes = b""
    total_frames_received: int = 0
    total_frames_extracted: int = 0
    total_frames_scored: int = 0
    blocks: int = 0
    finished_at: float = 0.0
    # Wall-clock timestamp of the final commit, used for expiry across
    # restarts (``finished_at`` stays in the monotonic clock domain).
    finished_at_epoch: float = 0.0
    # Identity and receipt of the last committed block, for exact replay.
    last_pcm_sha256: str | None = None
    last_final: bool | None = None
    last_receipt: dict | None = None
    store: SessionStore | None = field(default=None, repr=False, compare=False)
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    # -- public API ------------------------------------------------------
    def append_chunk(self, seq: int, pcm: bytes, final: bool) -> ChunkResult:
        """Consume one chunk.

        On any error the session state is untouched.  On success the new
        state (progress + receipt) is durably stored before it becomes
        visible, unless the session has no store attached.
        """
        with self.lock:
            digest = hashlib.sha256(pcm).hexdigest()
            if seq == self.next_seq - 1:
                # Exact retransmission of the last committed block: answer
                # with the stored receipt, no inference, no new commit.
                return self._replay(seq, digest, final)
            if seq != self.next_seq:
                if self.done:
                    raise SessionFinished(
                        f"session {self.session_id} is already finished"
                    )
                raise SequenceMismatch(self.next_seq, seq)
            if self.done:
                raise SessionFinished(
                    f"session {self.session_id} is already finished"
                )

            if len(pcm) % FRAME_BYTES:
                raise BadPayload(
                    f"payload is {len(pcm)} bytes; expected a multiple of "
                    f"{FRAME_BYTES} bytes (int16 mono, "
                    f"{FRAME_BYTES // 2} samples per frame)"
                )
            n_new = frame_count(pcm)
            if n_new == 0 and not final:
                raise BadPayload("an empty chunk is only allowed with final=true")

            # Compute the whole next state in locals; nothing on ``self``
            # changes until the commit succeeds.
            kept = pcm_to_frames(self.kept_pcm)
            kept_count = kept.shape[0]
            fresh = pcm_to_frames(pcm)
            buffer_frames = (
                np.concatenate([kept, fresh], axis=0) if kept_count else fresh
            )
            buffer_len = buffer_frames.shape[0]

            # Absolute index of buffer_frames[0].
            buffer_start = self.total_frames_received - kept_count
            start = self.total_frames_scored - buffer_start

            # Every frame except the last two now has its full right context.
            ready_end = max(start, buffer_len - CONTEXT_FRAMES)

            features = extract_features(buffer_frames)
            new_text, scored, last_label = self._score(
                features, start, ready_end, zero=False, last_label=self.last_label
            )

            tail_text: str | None = None
            done = self.done
            if final:
                # Only the recording's true end is padded with zeros, exactly
                # as a whole-recording decode does.
                tail_text, tail_scored, last_label = self._score(
                    features,
                    ready_end,
                    buffer_len,
                    zero=True,
                    last_label=last_label,
                )
                scored += tail_scored
                new_text += tail_text
                done = True

            total_text = self.text + new_text
            total_received = self.total_frames_received + n_new
            total_extracted = self.total_frames_extracted + buffer_len
            total_scored = self.total_frames_scored + scored
            blocks = self.blocks + 1
            retained_pcm = self._retained_pcm(
                buffer_frames, buffer_start, total_scored
            )

            result = ChunkResult(
                seq=seq,
                final=final,
                new_text=new_text,
                text=total_text,
                tail_text=tail_text,
                frames_in_block=n_new,
                frames_extracted=buffer_len,
                frames_reused=kept_count,
                frames_scored=scored,
                retained_frames_after=len(retained_pcm) // FRAME_BYTES,
                next_seq=self.next_seq + 1,
                done=done,
            )

            finished_at = self.finished_at
            finished_at_epoch = self.finished_at_epoch
            if done and not self.done:
                finished_at = time.monotonic()
                finished_at_epoch = time.time()

            record = self._record(
                result=result,
                text=total_text,
                last_label=last_label,
                kept_pcm=retained_pcm,
                total_received=total_received,
                total_extracted=total_extracted,
                total_scored=total_scored,
                blocks=blocks,
                finished_at_epoch=finished_at_epoch,
                pcm_sha256=digest,
                final=final,
            )
            if self.store is not None:
                try:
                    self.store.write(record)
                except OSError as exc:
                    raise CommitFailed(
                        f"could not persist commit for session "
                        f"{self.session_id} at seq={seq}: {exc}; the block "
                        f"was not committed, retry it"
                    ) from exc

            # Commit point: only now does the new state become visible.
            self.next_seq += 1
            self.done = done
            self.text = total_text
            self.last_label = last_label
            self.kept_pcm = retained_pcm
            self.total_frames_received = total_received
            self.total_frames_extracted = total_extracted
            self.total_frames_scored = total_scored
            self.blocks = blocks
            self.finished_at = finished_at
            self.finished_at_epoch = finished_at_epoch
            self.last_pcm_sha256 = digest
            self.last_final = final
            self.last_receipt = result.to_receipt()
            return result

    def snapshot(self) -> dict:
        with self.lock:
            return {
                "session_id": self.session_id,
                "done": self.done,
                "next_seq": self.next_seq,
                "text": self.text,
                "blocks": self.blocks,
                "retained_frames": len(self.kept_pcm) // FRAME_BYTES,
                "total_frames_received": self.total_frames_received,
                "total_frames_extracted": self.total_frames_extracted,
                "total_frames_scored": self.total_frames_scored,
            }

    def persisted_record(self) -> dict:
        """Serialisable form of the current state (progress + last receipt).

        A freshly created session has no receipt yet; writing it keeps a
        session id valid even if the service restarts before the first block.
        """
        with self.lock:
            result = (
                ChunkResult.from_receipt(self.last_receipt, self.session_id)
                if self.last_receipt is not None
                else None
            )
            return self._record(
                result=result,
                text=self.text,
                last_label=self.last_label,
                kept_pcm=self.kept_pcm,
                total_received=self.total_frames_received,
                total_extracted=self.total_frames_extracted,
                total_scored=self.total_frames_scored,
                blocks=self.blocks,
                finished_at_epoch=self.finished_at_epoch,
                pcm_sha256=self.last_pcm_sha256,
                final=self.last_final,
            )

    def has_durable_state(self) -> bool:
        """True when at least one commit was published (loaded from disk)."""
        return self.last_receipt is not None

    # -- persistence -----------------------------------------------------
    def _record(
        self,
        result: ChunkResult | None,
        text: str,
        last_label: int | None,
        kept_pcm: bytes,
        total_received: int,
        total_extracted: int,
        total_scored: int,
        blocks: int,
        finished_at_epoch: float,
        pcm_sha256: str | None,
        final: bool | None,
    ) -> dict:
        return {
            "version": STATE_VERSION,
            "session_id": self.session_id,
            "next_seq": result.next_seq if result is not None else self.next_seq,
            "done": result.done if result is not None else self.done,
            "text": text,
            "last_label": last_label,
            "kept_pcm_b64": base64.b64encode(kept_pcm).decode("ascii"),
            "total_frames_received": total_received,
            "total_frames_extracted": total_extracted,
            "total_frames_scored": total_scored,
            "blocks": blocks,
            "finished_at_epoch": finished_at_epoch,
            "last_pcm_sha256": pcm_sha256,
            "last_final": final,
            "last_receipt": result.to_receipt() if result is not None else None,
        }

    @classmethod
    def from_record(
        cls, record: dict, store: SessionStore | None = None
    ) -> "StreamingSession":
        """Rebuild a session from a stored record.

        Raises ``ValueError`` for records that cannot be trusted; callers
        skip those rather than serving inconsistent progress.
        """
        session_id = record["session_id"]
        if record.get("version") != STATE_VERSION:
            raise ValueError(
                f"session {session_id} has unsupported state version "
                f"{record.get('version')!r}"
            )
        try:
            result = (
                ChunkResult.from_receipt(record["last_receipt"], session_id)
                if record.get("last_receipt") is not None
                else None
            )
            kept_pcm = base64.b64decode(record["kept_pcm_b64"], validate=True)
            next_seq = int(record["next_seq"])
            blocks = int(record["blocks"])
            done = bool(record["done"])
            text = str(record["text"])
            total_received = int(record["total_frames_received"])
            total_extracted = int(record["total_frames_extracted"])
            total_scored = int(record["total_frames_scored"])
            last_label = record.get("last_label")
            if last_label is not None:
                last_label = int(last_label)
            pcm_sha256 = record.get("last_pcm_sha256")
            last_final = record.get("last_final")
            if last_final is not None:
                last_final = bool(last_final)
            finished_at_epoch = float(record.get("finished_at_epoch") or 0.0)
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                f"session {session_id} has malformed state: {exc}"
            ) from exc

        if len(kept_pcm) > RETAINED_FRAMES * FRAME_BYTES:
            raise ValueError(f"session {session_id} retains too many frames")
        if len(kept_pcm) % FRAME_BYTES:
            raise ValueError(f"session {session_id} retains a partial frame")
        if next_seq != blocks:
            raise ValueError(
                f"session {session_id} has inconsistent progress "
                f"(next_seq={next_seq}, blocks={blocks})"
            )
        if result is None:
            # A session created but not yet used: nothing committed.
            if blocks != 0 or next_seq != 0 or done or text:
                raise ValueError(
                    f"session {session_id} has progress but no receipt"
                )
            if kept_pcm or total_received or total_scored:
                raise ValueError(
                    f"session {session_id} has audio but no receipt"
                )
        else:
            if result.seq != next_seq - 1:
                raise ValueError(
                    f"session {session_id} receipt does not match next_seq"
                )
            if done != result.done:
                raise ValueError(f"session {session_id} has inconsistent done flag")
            if text != result.text:
                raise ValueError(f"session {session_id} has inconsistent text")
        if total_received < 0 or total_extracted < 0 or total_scored < 0:
            raise ValueError(f"session {session_id} has inconsistent counters")

        session = cls(session_id=session_id, store=store)
        session.next_seq = next_seq
        session.done = done
        session.text = text
        session.last_label = last_label
        session.kept_pcm = kept_pcm
        session.total_frames_received = total_received
        session.total_frames_extracted = total_extracted
        session.total_frames_scored = total_scored
        session.blocks = blocks
        session.finished_at_epoch = finished_at_epoch
        if done and finished_at_epoch > 0.0:
            # The sweep compares against a monotonic clock; translate the
            # persisted wall-clock finish time into that domain.
            session.finished_at = time.monotonic() - max(
                0.0, time.time() - finished_at_epoch
            )
        session.last_pcm_sha256 = pcm_sha256
        session.last_final = last_final
        session.last_receipt = record["last_receipt"]
        return session

    # -- internals -------------------------------------------------------
    def _replay(self, seq: int, digest: str, final: bool) -> ChunkResult:
        if self.last_receipt is None or self.last_receipt.get("seq") != seq:
            # No receipt to replay: ordering error, not an invented result.
            raise SequenceMismatch(self.next_seq, seq)
        if digest != self.last_pcm_sha256 or final != self.last_final:
            raise CommitConflict(seq, final, bool(self.last_final))
        replayed = ChunkResult.from_receipt(self.last_receipt, self.session_id)
        replayed.replayed = True
        return replayed

    def _score(
        self,
        features: np.ndarray,
        start: int,
        end: int,
        zero: bool,
        last_label: int | None,
    ) -> tuple[str, int, int | None]:
        if end <= start:
            return "", 0, last_label
        left_ctx = features[max(0, start - CONTEXT_FRAMES) : start]
        right_ctx = _ZERO_CTX if zero else features[end : end + CONTEXT_FRAMES]
        text, last_label = score_features(
            features[start:end], left_ctx, right_ctx, last_label, get_model()
        )
        return text, end - start, last_label

    def _retained_pcm(
        self, buffer_frames: np.ndarray, buffer_start: int, total_scored: int
    ) -> bytes:
        """Keep [total_scored - 2, total_frames_received), at most 4 frames.

        The slice is taken by absolute index, so the retained window depends
        only on how far behind scoring is -- never on recording length.
        """
        keep_from = max(buffer_start, total_scored - CONTEXT_FRAMES)
        tail = buffer_frames[keep_from - buffer_start :]
        if tail.shape[0] > RETAINED_FRAMES:
            tail = tail[-RETAINED_FRAMES:]
        assert tail.shape[0] <= RETAINED_FRAMES
        return np.ascontiguousarray(tail, dtype="<i2").tobytes()
