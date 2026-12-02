"""Restart / resume semantics: durable commits, exact replay, conflicts.

These tests use their own ``SessionStore`` directories (``tmp_path``), plus a
few API-level tests that reload the real ``app.main.SESSIONS`` registry from
the configured test ``STATE_DIR`` -- which is exactly what the lifespan hook
does after a container restart.
"""

from __future__ import annotations

import json
import shutil
import time

import numpy as np
import pytest

from app import main as api
from app.config import FRAME_BYTES, RETAINED_FRAMES
from app.decoder import decode_whole
from app.session import (
    CommitConflict,
    CommitFailed,
    SessionFinished,
    StreamingSession,
)
from app.store import SessionStore

from .test_api import SyncClient, post_chunk
from .test_model import speech_like, tone


class FailingStore(SessionStore):
    """Store whose writes can be switched to fail, to simulate a full disk."""

    def __init__(self, root) -> None:
        super().__init__(root)
        self.fail = False

    def write(self, record: dict) -> None:
        if self.fail:
            raise OSError("No space left on device (simulated)")
        super().write(record)


def reload_registry() -> None:
    """What the API lifespan does on startup: rebuild sessions from disk."""
    api.SESSIONS.clear()
    api.SESSIONS.update(api._load_sessions(api.STORE))


def stream_all(session: StreamingSession, frames: np.ndarray, size: int) -> list:
    results = []
    seq = session.next_seq
    for i in range(0, len(frames), size):
        part = np.ascontiguousarray(frames[i : i + size], dtype="<i2")
        results.append(session.append_chunk(seq, part.tobytes(), False))
        seq += 1
    results.append(session.append_chunk(seq, b"", True))
    return results


def split(frames: np.ndarray, size: int) -> list[np.ndarray]:
    return [
        np.ascontiguousarray(frames[i : i + size], dtype="<i2")
        for i in range(0, len(frames), size)
    ]


# -- session-level ---------------------------------------------------------------
def test_resumed_session_reproduces_uninterrupted_subtitle(tmp_path):
    frames = speech_like(150, seed=7)
    reference = decode_whole(frames.tobytes())
    parts = split(frames, 13)

    uninterrupted = StreamingSession("ref")
    full = stream_all(uninterrupted, frames, 13)
    assert full[-1].text == reference

    # Stop halfway through, "restart" from the persisted record, continue.
    store = SessionStore(tmp_path / "state")
    session = StreamingSession("resume", store=store)
    seq = 0
    for part in parts[:5]:
        result = session.append_chunk(seq, part.tobytes(), False)
        assert result.text == full[seq].text
        seq += 1
    before = session.snapshot()

    record = json.loads(store.path_for("resume").read_text(encoding="utf-8"))
    restored = StreamingSession.from_record(record, store=store)
    assert restored.snapshot() == before
    assert restored.kept_pcm == session.kept_pcm
    assert restored.last_label == session.last_label
    assert restored.last_receipt == session.last_receipt

    for part in parts[5:]:
        result = restored.append_chunk(seq, part.tobytes(), False)
        assert result.text == full[seq].text
        seq += 1
    final = restored.append_chunk(seq, b"", True)
    assert final.text == reference
    assert final.to_receipt() == full[-1].to_receipt()


def test_restart_between_every_block_still_matches_whole_decode(tmp_path):
    frames = speech_like(80, seed=3)
    reference = decode_whole(frames.tobytes())
    parts = split(frames, 7)
    store = SessionStore(tmp_path / "state")
    session = StreamingSession("persist", store=store)
    seq = 0
    for part in parts:
        result = session.append_chunk(seq, part.tobytes(), False)
        seq += 1
        session = StreamingSession.from_record(
            json.loads(store.path_for("persist").read_text()), store=store
        )
        assert session.next_seq == seq
        assert session.text == result.text
    final = session.append_chunk(seq, b"", True)
    assert final.text == reference


def test_only_the_retained_tail_is_persisted(tmp_path):
    frames = speech_like(1000, seed=5)
    store = SessionStore(tmp_path / "state")
    session = StreamingSession("tail", store=store)
    for seq, part in enumerate(split(frames, 25)):
        result = session.append_chunk(seq, part.tobytes(), False)
    record = json.loads(store.path_for("tail").read_text())
    import base64

    tail = base64.b64decode(record["kept_pcm_b64"])
    assert len(tail) <= RETAINED_FRAMES * FRAME_BYTES
    assert result.retained_frames_after <= RETAINED_FRAMES
    # The file grows with text/counters, not with the 1000-frame recording.
    assert store.path_for("tail").stat().st_size < 8_000


def test_lost_receipt_retransmission_returns_original_without_inference(
    tmp_path, monkeypatch
):
    frames = speech_like(60, seed=2)
    parts = split(frames, 21)
    store = SessionStore(tmp_path / "state")
    session = StreamingSession("lost", store=store)
    original = session.append_chunk(0, parts[0].tobytes(), False)
    before = session.snapshot()

    calls = []
    from app import session as session_module

    def forbidden(*args, **kwargs):
        calls.append(1)
        raise AssertionError("replay must not run inference")

    monkeypatch.setattr(session_module, "extract_features", forbidden)
    monkeypatch.setattr(session_module, "score_features", forbidden)
    replay = session.append_chunk(0, parts[0].tobytes(), False)
    assert calls == []
    assert replay.replayed is True
    assert replay.to_receipt() == original.to_receipt()
    assert session.snapshot() == before
    monkeypatch.undo()

    # The replay is also the audit trail after a restart.
    session = StreamingSession.from_record(
        json.loads(store.path_for("lost").read_text()), store=store
    )
    replay = session.append_chunk(0, parts[0].tobytes(), False)
    assert replay.to_receipt() == original.to_receipt()

    # And the stream continues normally from seq=1.
    second = session.append_chunk(1, parts[1].tobytes(), False)
    assert second.next_seq == 2


def test_replaying_final_block_returns_receipt_and_stays_done(tmp_path):
    frames = speech_like(40, seed=4)
    store = SessionStore(tmp_path / "state")
    session = StreamingSession("final", store=store)
    first = session.append_chunk(0, frames[:20].tobytes(), False)
    final = session.append_chunk(1, frames[20:].tobytes(), True)
    replay = session.append_chunk(1, frames[20:].tobytes(), True)
    assert replay.replayed is True
    assert replay.done is True
    assert replay.to_receipt() == final.to_receipt()
    assert session.snapshot()["next_seq"] == 2
    assert replay.text == first.text + final.new_text
    with pytest.raises(SessionFinished):
        session.append_chunk(2, b"", True)


def test_same_seq_with_different_pcm_or_final_is_a_conflict(tmp_path):
    frames = speech_like(50, seed=6)
    store = SessionStore(tmp_path / "state")
    session = StreamingSession("conflict", store=store)
    session.append_chunk(0, frames[:10].tobytes(), False)
    snapshot = session.snapshot()
    text = session.text

    with pytest.raises(CommitConflict):
        session.append_chunk(0, frames[10:20].tobytes(), False)
    with pytest.raises(CommitConflict):
        session.append_chunk(0, frames[:10].tobytes(), True)
    assert session.snapshot() == snapshot
    assert session.text == text

    # The exact original is still replayable, and the next block accepted.
    session.append_chunk(0, frames[:10].tobytes(), False)
    session.append_chunk(1, frames[10:20].tobytes(), False)


def test_write_failure_commits_nothing_and_retry_succeeds(tmp_path):
    frames = speech_like(90, seed=8)
    reference = decode_whole(frames.tobytes())
    parts = split(frames, 15)
    store = FailingStore(tmp_path / "state")
    session = StreamingSession("diskfull", store=store)

    first = session.append_chunk(0, parts[0].tobytes(), False)
    before = session.snapshot()
    store.fail = True
    with pytest.raises(CommitFailed) as excinfo:
        session.append_chunk(1, parts[1].tobytes(), False)
    assert excinfo.value.status_code == 503
    # Nothing was committed: progress, text and counters are unchanged.
    assert session.snapshot() == before
    assert session.text == first.text
    # A late receipt for the previous block still replays from disk.
    session.append_chunk(0, parts[0].tobytes(), False)

    store.fail = False
    result = session.append_chunk(1, parts[1].tobytes(), False)
    assert result.next_seq == 2
    seq = 2
    for part in parts[2:]:
        session.append_chunk(seq, part.tobytes(), False)
        seq += 1
    final = session.append_chunk(seq, b"", True)
    assert final.text == reference

    # The persisted record is the latest successful commit, not the failure.
    record = json.loads(store.path_for("diskfull").read_text())
    assert record["next_seq"] == seq + 1


def test_corrupt_record_is_not_restored(tmp_path):
    store = SessionStore(tmp_path / "state")
    session = StreamingSession("good", store=store)
    session.append_chunk(0, tone(5).tobytes(), False)
    # Simulate a torn/foreign file in another session's directory.
    bad_dir = tmp_path / "state" / "bad"
    bad_dir.mkdir(exist_ok=True)
    (bad_dir / "session.json").write_text("{not json", encoding="utf-8")
    restored = [
        StreamingSession.from_record(record, store=store)
        for record in store.load_all()
    ]
    assert [s.session_id for s in restored] == ["good"]
    assert restored[0].snapshot() == session.snapshot()


def test_expired_finished_session_is_purged_after_restart(tmp_path, monkeypatch):
    store = SessionStore(tmp_path / "state")
    finished = StreamingSession("finished", store=store)
    finished.append_chunk(0, tone(5).tobytes(), True)
    record = json.loads(store.path_for("finished").read_text())
    record["finished_at_epoch"] = time.time() - 700
    store.write(record)

    live = StreamingSession("live", store=store)
    live.append_chunk(0, tone(5).tobytes(), False)

    api.SESSIONS.clear()
    api.SESSIONS.update(api._load_sessions(store))
    monkeypatch.setattr(api, "_last_sweep", 0.0)
    monkeypatch.setattr(api, "STORE", store)
    api.sweep_finished(time.monotonic())
    assert "finished" not in api.SESSIONS
    assert not store.path_for("finished").exists()
    assert "live" in api.SESSIONS
    api.SESSIONS.clear()


# -- HTTP-level ------------------------------------------------------------------
@pytest.fixture()
def client():
    api.SESSIONS.clear()
    shutil.rmtree(api.STORE.root, ignore_errors=True)
    c = SyncClient()
    try:
        yield c
    finally:
        c.close()
        api.SESSIONS.clear()
        shutil.rmtree(api.STORE.root, ignore_errors=True)


def test_api_survives_restart_mid_stream(client):
    frames = speech_like(130, seed=9)
    reference = decode_whole(frames.tobytes())
    session_id = client.post("/sessions").json()["session_id"]
    parts = split(frames, 17)

    receipts = []
    for seq, part in enumerate(parts[:4]):
        body = post_chunk(client, session_id, part, seq).json()
        receipts.append(body)
    before = client.get(f"/sessions/{session_id}").json()

    # Simulate the container restarting: registry rebuilt from the volume.
    reload_registry()

    after = client.get(f"/sessions/{session_id}").json()
    assert after == before
    assert after["next_seq"] == 4

    # The client lost the receipt of block 3 and re-sends it: hand it back.
    replay = post_chunk(client, session_id, parts[3], 3)
    assert replay.status_code == 200
    body = replay.json()
    assert body["replayed"] is True
    assert body["text"] == receipts[3]["text"]
    assert body["next_seq"] == 4
    assert client.get(f"/sessions/{session_id}").json() == before

    # Continue with new audio, finish, and compare with the one-shot decode.
    for seq, part in enumerate(parts[4:], start=4):
        response = post_chunk(client, session_id, part, seq)
        assert response.status_code == 200, response.text
    final = post_chunk(client, session_id, parts[0][:0], len(parts), final=True)
    assert final.json()["text"] == reference


def test_api_conflict_and_finished_after_restart(client):
    frames = speech_like(40, seed=10)
    session_id = client.post("/sessions").json()["session_id"]
    post_chunk(client, session_id, frames[:20], 0)
    reload_registry()

    conflict = post_chunk(client, session_id, frames[20:40], 0)
    assert conflict.status_code == 409
    assert conflict.json()["error"] == "CommitConflict"
    assert conflict.json()["expected_final"] is False
    assert client.get(f"/sessions/{session_id}").json()["next_seq"] == 1

    wrong_final = post_chunk(client, session_id, frames[:20], 0, final=True)
    assert wrong_final.status_code == 409
    assert wrong_final.json()["error"] == "CommitConflict"

    final = post_chunk(client, session_id, frames[20:40], 1, final=True)
    assert final.status_code == 200
    reload_registry()
    again = post_chunk(client, session_id, np.empty((0, 320)), 2, final=True)
    assert again.status_code == 409
    assert again.json()["error"] == "SessionFinished"


def test_api_write_failure_is_503_and_progress_is_unchanged(client, monkeypatch):
    frames = speech_like(60, seed=11)
    reference = decode_whole(frames.tobytes())
    session_id = client.post("/sessions").json()["session_id"]
    first = post_chunk(client, session_id, frames[:20], 0)
    assert first.status_code == 200
    before = client.get(f"/sessions/{session_id}").json()

    def boom(record):
        raise OSError("No space left on device (simulated)")

    monkeypatch.setattr(api.STORE, "write", boom)
    failed = post_chunk(client, session_id, frames[20:40], 1)
    assert failed.status_code == 503
    assert failed.json()["error"] == "CommitFailed"
    assert client.get(f"/sessions/{session_id}").json() == before
    # Re-sending block 0 still returns its stored receipt.
    assert post_chunk(client, session_id, frames[:20], 0).json()["replayed"] is True
    monkeypatch.undo()

    post_chunk(client, session_id, frames[20:40], 1)
    final = post_chunk(client, session_id, frames[40:], 2, final=True)
    assert final.json()["text"] == reference


def test_api_delete_removes_durable_state(client):
    session_id = client.post("/sessions").json()["session_id"]
    assert post_chunk(client, session_id, tone(5), 0).status_code == 200
    assert api.STORE.path_for(session_id).exists()
    assert client.delete(f"/sessions/{session_id}").status_code == 204
    assert not api.STORE.path_for(session_id).exists()
    reload_registry()
    assert session_id not in api.SESSIONS
    assert client.get(f"/sessions/{session_id}").status_code == 404
    assert client.delete(f"/sessions/{session_id}").status_code == 404


def test_unused_session_id_survives_restart(client):
    session_id = client.post("/sessions").json()["session_id"]
    assert api.STORE.path_for(session_id).exists()  # persisted at creation
    reload_registry()
    assert client.get(f"/sessions/{session_id}").json()["next_seq"] == 0
    body = post_chunk(client, session_id, tone(5), 0, final=True).json()
    assert body["done"] is True


def test_api_create_failure_returns_503(client, monkeypatch):
    def boom(record):
        raise OSError("No space left on device (simulated)")

    monkeypatch.setattr(api.STORE, "write", boom)
    created = client.post("/sessions")
    assert created.status_code == 503
    assert created.json()["error"] == "CommitFailed"
    monkeypatch.undo()
    assert api.SESSIONS == {}


def test_inconsistent_receipt_is_not_restored(tmp_path):
    store = SessionStore(tmp_path / "state")
    session = StreamingSession("tampered", store=store)
    session.append_chunk(0, tone(5).tobytes(), False)
    record = json.loads(store.path_for("tampered").read_text())
    record["last_receipt"]["text"] = "WRONG"
    store.write(record)
    loaded = store.load_all()
    with pytest.raises(ValueError, match="inconsistent text"):
        StreamingSession.from_record(loaded[0], store)
    assert api._load_sessions(store) == {}
