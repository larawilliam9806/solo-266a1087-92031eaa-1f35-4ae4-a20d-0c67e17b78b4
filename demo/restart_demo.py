#!/usr/bin/env python3
"""Demonstrate resumption across a service restart, with standard library only.

The script drives the real HTTP API.  It does not restart the container itself;
it prints the exact commands to run between the "before" and "after" phases,
then verifies the final result.  Typical use with docker compose:

    terminal 1:  docker compose up --build
    terminal 2:  python demo/restart_demo.py --phase before
                 <the script prints the restart command; run it>
                 python demo/restart_demo.py --phase after

Both phases keep their state in a small file (``--state-file``) so the session
id, the PCM split and the receipts survive between invocations, just as they
would survive a client restart.

Scenarios covered:

1. normal resumption  -- continue the same session id after `docker compose
   restart`; the final subtitle must equal the one-shot decode.
2. lost receipt       -- re-send the last committed block; the API returns the
   original receipt with ``replayed=true`` and runs no inference.
3. conflict           -- re-send the same seq with different PCM or final flag
   -> 409 CommitConflict.

    python demo/restart_demo.py --phase before   # blocks 0..4, then re-sends
    docker compose restart streaming-ctc
    python demo/restart_demo.py --phase after    # blocks 5..end + final
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import urllib.error
import urllib.request
from pathlib import Path

SAMPLE_RATE = 16_000
FRAME_SAMPLES = 320
FRAME_BYTES = FRAME_SAMPLES * 2
BLOCKS = 14


def synth_pcm(seconds: float = 6.0) -> bytes:
    rng = random.Random(20_261_202)
    total = int(seconds * SAMPLE_RATE)
    samples = [0.0] * total
    for start in range(0, total, FRAME_SAMPLES * 25):
        amp = rng.uniform(0.05, 0.45)
        freq = rng.uniform(120, 300)
        tremolo = rng.uniform(2, 6)
        length = min(FRAME_SAMPLES * 18, total - start)
        for i in range(length):
            t = i / SAMPLE_RATE
            env = 0.5 + 0.5 * math.sin(2 * math.pi * tremolo * t)
            taper = min(1.0, i / 800, (length - i) / 800)
            samples[start + i] = amp * taper * math.sin(2 * math.pi * freq * t) * env
    for i in range(total):
        samples[i] += rng.gauss(0.0, 0.01)

    frames = bytearray()
    for i in range(0, total, FRAME_SAMPLES):
        for value in samples[i : i + FRAME_SAMPLES]:
            v = max(-32768, min(32767, int(round(value * 32767))))
            frames += v.to_bytes(2, "little", signed=True)
    return bytes(frames)


def tone_frame(freq: float = 220.0, amp: float = 0.35) -> bytes:
    """One 320-sample frame of a steady tone, as raw int16 little-endian."""
    values = [
        max(-32768, min(32767, int(round(amp * math.sin(2 * math.pi * freq * i / SAMPLE_RATE) * 32767))))
        for i in range(FRAME_SAMPLES)
    ]
    return b"".join(v.to_bytes(2, "little", signed=True) for v in values)


def build_blocks(pcm: bytes) -> list[bytes]:
    """Split the recording unevenly into BLOCKS+1 pieces."""
    total_frames = len(pcm) // FRAME_BYTES
    rng = random.Random(1234)
    sizes = []
    remaining = total_frames
    while remaining > 10:
        size = rng.randint(3, 20)
        sizes.append(size)
        remaining -= size
    blocks, offset = [], 0
    for size in sizes:
        blocks.append(pcm[offset * FRAME_BYTES : (offset + size) * FRAME_BYTES])
        offset += size
    blocks.append(pcm[offset * FRAME_BYTES :])
    return blocks


def request(method: str, url: str, body: bytes | None = None) -> tuple[dict, int]:
    req = urllib.request.Request(url, data=body, method=method)
    if body is not None:
        req.add_header("Content-Type", "application/octet-stream")
    try:
        with urllib.request.urlopen(req, timeout=30) as response:
            raw = response.read()
            status = response.status
    except urllib.error.HTTPError as exc:
        raw = exc.read()
        return (json.loads(raw) if raw else {}), exc.code
    return (json.loads(raw) if raw else {}), status


def post_chunk(base: str, session_id: str, seq: int, pcm: bytes, final: bool):
    url = (
        f"{base}/sessions/{session_id}/chunks"
        f"?seq={seq}&final={'true' if final else 'false'}"
    )
    return request("POST", url, pcm)


def show(label: str, body: dict) -> None:
    print(
        f"  {label}: seq={body.get('seq')} next={body.get('next_seq')} "
        f"done={body.get('done')} replayed={body.get('replayed', False)} "
        f"new={body.get('new_text')!r} text={body.get('text')!r}"
        + (f" error={body.get('error')}" if "error" in body else "")
    )


def phase_before(base: str, state_file: Path, split: int) -> int:
    pcm = synth_pcm()
    blocks = build_blocks(pcm)
    session_id = request("POST", f"{base}/sessions")[0]["session_id"]
    print(f"recording: {len(pcm) // FRAME_BYTES} frames, "
          f"{len(blocks)} blocks sent, first {split} before the restart")
    print(f"  session {session_id}")

    commits = []
    for seq in range(split):
        body, status = post_chunk(base, session_id, seq, blocks[seq], False)
        if status != 200:
            print(f"  seq={seq} -> {status} {body}", file=sys.stderr)
            return 1
        commits.append(body)
        show(f"commit seq={seq}", body)

    last = commits[-1]
    snapshot = request("GET", f"{base}/sessions/{session_id}")[0]
    print(f"  before restart next_seq={snapshot['next_seq']} text={snapshot['text']!r}")

    # Scenario 2: the receipt of the last commit was lost by the client.
    replay, status = post_chunk(base, session_id, split - 1, blocks[split - 1], False)
    show("lost-receipt replay", replay)
    same = (
        status == 200
        and replay.get("replayed") is True
        and replay.get("text") == last.get("text")
        and replay.get("next_seq") == last.get("next_seq")
    )
    print(f"  replay returned the original receipt without inference: {same}")

    # Scenario 3: same seq, different PCM (and different final flag).
    changed = blocks[split - 1][:FRAME_BYTES] + bytes(
        max(0, len(blocks[split - 1]) - FRAME_BYTES)
    )
    # Ensure the replay is distinguishable: zero the first frame, and if that
    # frame was already silence (or there is only one frame), append one
    # frame of tone so the length/content differs.
    if changed == blocks[split - 1]:
        changed = blocks[split - 1] + tone_frame()
    conflict, status = post_chunk(base, session_id, split - 1, changed, False)
    show("same seq, different PCM", conflict)
    print(f"  status={status} error={conflict.get('error')}")
    wrong_final, status = post_chunk(base, session_id, split - 1, blocks[split - 1], True)
    print(f"  same seq, final flag changed -> {status} {wrong_final.get('error')}")

    state_file.write_text(
        json.dumps(
            {
                "session_id": session_id,
                "split": split,
                "n_blocks": len(blocks),
                "pcm_bytes": len(pcm),
            }
        ),
        encoding="utf-8",
    )

    print("\nNow restart the service, e.g.:")
    print("  docker compose restart streaming-ctc")
    print("then run:")
    print(f"  python demo/restart_demo.py --phase after --state-file {state_file}")
    return 0


def phase_after(base: str, state_file: Path) -> int:
    state = json.loads(state_file.read_text(encoding="utf-8"))
    session_id = state["session_id"]
    split = state["split"]

    pcm = synth_pcm()
    blocks = build_blocks(pcm)
    assert len(pcm) == state["pcm_bytes"] and len(blocks) == state["n_blocks"]

    snapshot = request("GET", f"{base}/sessions/{session_id}")[0]
    print(f"  after restart next_seq={snapshot.get('next_seq')} "
          f"text={snapshot.get('text')!r} blocks={snapshot.get('blocks')}")
    if snapshot.get("next_seq") != split:
        print("  ERROR: session was not restored with the expected progress",
              file=sys.stderr)
        return 1

    # The receipt of the last committed block is still available after a
    # restart too.
    replay, status = post_chunk(base, session_id, split - 1, blocks[split - 1], False)
    show("post-restart lost-receipt replay", replay)
    assert status == 200 and replay.get("replayed") is True

    for seq in range(split, len(blocks)):
        body, status = post_chunk(base, session_id, seq, blocks[seq], False)
        if status != 200:
            print(f"  seq={seq} -> {status} {body}", file=sys.stderr)
            return 1
        show(f"commit seq={seq}", body)
    last_seq = len(blocks)
    final_body, status = post_chunk(base, session_id, last_seq, b"", True)
    show(f"final seq={last_seq}", final_body)
    if status != 200:
        return 1

    # Reference: the whole recording through a fresh one-shot session.
    ref_session = request("POST", f"{base}/sessions")[0]["session_id"]
    reference, status = post_chunk(base, ref_session, 0, pcm, True)
    if status != 200:
        return 1
    same = final_body["text"] == reference["text"]
    print(f"\nresumed subtitle == uninterrupted one-shot decode: {same}")
    if not same:
        print(f"  resumed:    {final_body['text']!r}", file=sys.stderr)
        print(f"  reference:  {reference['text']!r}", file=sys.stderr)
        return 1

    # Re-sending the final block (also empty) returns its receipt, no inference.
    replay, status = post_chunk(base, session_id, last_seq, b"", True)
    show("final block replay", replay)
    ok = status == 200 and replay.get("replayed") is True
    print(f"final receipt replayed: {ok}")
    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--phase", choices=("before", "after"), required=True)
    parser.add_argument(
        "--state-file", default="/tmp/restart_demo_state.json"
    )
    parser.add_argument("--split", type=int, default=5,
                        help="blocks committed before the restart")
    args = parser.parse_args()
    base = args.base_url.rstrip("/")
    state_file = Path(args.state_file)
    if args.phase == "before":
        return phase_before(base, state_file, args.split)
    return phase_after(base, state_file)


if __name__ == "__main__":
    raise SystemExit(main())
