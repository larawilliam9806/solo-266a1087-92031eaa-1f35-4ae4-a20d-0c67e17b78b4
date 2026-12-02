# Streaming CTC subtitle service

Chunked audio in, confirmed subtitle text out. A FastAPI service accepts
numbered PCM blocks per session, decodes them with a tiny deterministic
CTC model, and returns the characters that became confirmable with each block.
The concatenation of all responses is **identical** to decoding the whole
recording in one pass.

## Contract

Audio format (no headers, no container): signed 16-bit little-endian mono PCM,
16 000 Hz, 320 samples (20 ms) per frame, so every request body is a multiple
of **640 bytes**. Frame features are extracted per frame; the scorer looks at
the current frame plus two frames on each side.

| Endpoint | Purpose |
| --- | --- |
| `POST /sessions` | Create a session. Reply contains `session_id`, `next_seq=0`, format constants and the vocabulary. |
| `POST /sessions/{id}/chunks?seq=N&final=false` | Send block `N` as the raw body. |
| `GET /sessions/{id}` | Snapshot: next expected seq, accumulated text, counters. |
| `DELETE /sessions/{id}` | Drop a session. |
| `GET /health`, `GET /` | Liveness and format metadata. |

Rules:

* Blocks must arrive exactly in order. A wrong `seq` returns **409** with
  `expected_seq` / `received_seq`; the block is not consumed and the session
  still waits for the same next block.
* A body that is not a whole number of 640-byte frames, or an empty body
  without `final=true`, returns **422** and is not consumed.
* `final=true` may be set on the last audio block, or sent as one extra empty
  block afterwards. That flushes the held tail and closes the session; later
  blocks return 409.
* Each reply contains `new_text` (confirmed by this block only), `text`
  (everything confirmed so far) and, on the final block, `tail_text`.
  `text` only ever grows -- earlier replies stay prefixes of later ones.
* Finished sessions are kept for 10 minutes so the final snapshot stays
  readable, then swept; `DELETE` removes one immediately.

### Restart resumption

Every commit is written to a persistent data volume (`STATE_DIR`,
`/data/sessions` in Docker) as **one** atomically replaced JSON record per
session (`<session_id>/session.json`). That record contains the decoding
progress *and* the receipt of the committed block -- `next_seq`, accumulated
`text`, counters, the CTC context (`last_label`), the retained PCM tail (at
most 4 frames), and the last receipt. They are published together (fsync +
rename) or not at all. Full audio is never stored.

* After a restart (including `docker compose down` / `up --build`) the service
  reloads every session. The client keeps the **same session id** and continues
  with `GET /sessions/{id}`'s `next_seq`; the concatenated subtitle is identical
  to an uninterrupted stream.
* The most recent committed block may be re-sent **byte-for-byte** (same PCM,
  same `final` flag). The API returns the original receipt verbatim with
  `"replayed": true` and does **not** run inference or append state. This also
  applies to a `final=true` block.
* Same `seq` but different PCM or a different `final` flag -> **409**
  `CommitConflict` (with `expected_final` / `received_final`); nothing changes.
  Other wrong `seq` values keep the old 409 `SequenceMismatch` behaviour.
* If the record cannot be written (full disk, permission error), the request
  returns **503** `CommitFailed`; progress, text and counters stay at the
  previous commit, `GET` shows the old `next_seq`, the last receipt still
  replays, and retrying the same block after the disk recovers succeeds.
* `DELETE` removes both the in-memory session and its record. The 10-minute
  sweep for finished sessions removes both as well (expiry survives restarts
  because the finish time is stored).

Bodies over 8 MiB (~4.3 min of audio) are rejected; split them into more blocks.

### Reported counters

`frames_in_block` is the audio in this request. `frames_extracted` is how many
frames this request actually ran feature extraction on, and `frames_reused` is
how many of those had already been extracted in an earlier block. A session
keeps at most **4 frames** of state (2 frames waiting for their right
neighbours + 2 frames of left context), so `retained_frames` never exceeds 4
and does not grow with the recording. `frames_reused` is the visible cost of
chunking: 4 extra frame extractions per block boundary here (for a
whole-recording decode it is 0).

## Model

`app/model.py` is a 2-hidden-layer MLP over an 8-dimensional hand-crafted frame
feature vector (RMS, mean-abs, peak, zero-crossing rate, half-frame energy
delta, difference RMS, DC mean, skew), applied to a 5-frame window
(`features[-2..+2]`). Weights come from a fixed seed; nothing is trained and
nothing is random at request time, so results are bit-reproducible on CPU.
An energy-dependent blank bias makes silence decode to CTC blank and speech
to letters. The vocabulary is `blank`, `a`–`z`, space.

## Why chunked == whole

Every frame is scored with the same 5-frame window no matter where a block
boundary falls. The session only pads with zeros where the recording genuinely
starts or ends. CTC greedy collapse carries the previous frame's arg-max across
blocks (`last_label`), so a label repeated across a boundary emits one
character, not two.

## Run

```bash
docker compose up --build        # service on http://localhost:8000, volume sessions-data
python demo/stream_demo.py       # streamed vs one-shot comparison
```

Or locally:

```bash
pip install -r requirements-dev.txt
STATE_DIR=/tmp/ctc-state uvicorn app.main:app --port 8000
python -m pytest
```

## Demo requests (curl)

```bash
# create a session
curl -s -X POST localhost:8000/sessions
# {"session_id":"...","next_seq":0,...}

# a 640-byte (one-frame) block, seq 0, not final
curl -s -X POST --data-binary @block0.pcm \
  'localhost:8000/sessions/<id>/chunks?seq=0&final=false'

# a wrong seq: rejected, session still expects the same next seq
curl -s -X POST --data-binary @block9.pcm \
  'localhost:8000/sessions/<id>/chunks?seq=9&final=false'
# {"error":"SequenceMismatch","detail":"...","expected_seq":1,"received_seq":9}

# the correct next block, then end of recording
curl -s -X POST --data-binary @block1.pcm \
  'localhost:8000/sessions/<id>/chunks?seq=1&final=false'
curl -s -X POST --data-binary '' \
  'localhost:8000/sessions/<id>/chunks?seq=2&final=true'
```

`blockN.pcm` is raw int16 PCM; generate one with
`python -c "..."` or slice a WAV with `ffmpeg -f s16le -ar 16000 -ac 1`.

### Restart / resume demo

Two runnable demos drive a real restart between phases:

```bash
# 1. create a session, commit blocks 0..2, replay the last block, try a conflict
WORK_DIR=/tmp/rd ./demo/restart_demo.sh before
# 2. recreate/restart the container; the volume keeps the state
docker compose down && docker compose up --build -d
# 3. same session id, continue; compared with a one-shot decode
WORK_DIR=/tmp/rd ./demo/restart_demo.sh after
```

`python demo/restart_demo.py --phase before|after` does the same with a Python
client and also exercises the lost-receipt replay and both conflict kinds.

Minimal curl version of the key step:

```bash
SID=$(curl -s -X POST localhost:8000/sessions | python3 -c \
  'import json,sys;print(json.load(sys.stdin)["session_id"])')
curl -s -X POST --data-binary @block0.pcm \
  "localhost:8000/sessions/$SID/chunks?seq=0&final=false"
# ---- recreate the container, keep the same $SID ----
curl -s localhost:8000/sessions/$SID          # next_seq is back at 1
curl -s -X POST --data-binary @block0.pcm \
  "localhost:8000/sessions/$SID/chunks?seq=0&final=false"
# {"...","replayed":true,...}  original receipt, no inference
```

## Tests

`python -m pytest` covers: chunked vs whole-recording equality over random and
fixed chunk sizes (including single-frame blocks), duplicate labels on a
steady tone across every boundary, final tail flush, constant session state
over long recordings, counter accounting, and the HTTP contract (wrong seq,
bad payload, chunks after final, prefix-monotonic text).

`tests/test_resume.py` adds restart/resumption coverage: a resumed session's
subtitle equals the uninterrupted one, a restart between every block, only the
retained tail is stored, lost-receipt replay without inference (including the
final block), PCM/final conflicts, a simulated write failure (503, unchanged
progress, successful retry), corrupt/tampered records not being restored,
expiry of finished sessions across a restart, and session deletion removing
disk state.
