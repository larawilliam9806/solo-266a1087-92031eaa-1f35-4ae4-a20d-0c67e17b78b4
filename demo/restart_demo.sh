#!/bin/sh
# Restart-resumption demo with plain curl, no Python client required.
#
#   ./demo/restart_demo.sh before    # create session, commit blocks 0..2, replay
#   docker compose restart streaming-ctc
#   ./demo/restart_demo.sh after     # GET must show next_seq=3, then continue
#
# Blocks are generated into $WORK/block*.pcm; the session id and the one-shot
# reference subtitle are kept in $WORK/state.  Requires python3 (to synthesise
# PCM) or a pre-existing $WORK/audio.pcm, plus curl.
set -eu

BASE="${BASE_URL:-http://localhost:8000}"
WORK="${WORK_DIR:-/tmp/restart_demo_curl}"
PHASE="${1:-}"
mkdir -p "$WORK"

if [ ! -f "$WORK/audio.pcm" ]; then
    python3 - "$WORK/audio.pcm" <<'PY'
import math, random, sys
SR, FS = 16_000, 320
rng = random.Random(20261202)
total = 6 * SR
samples = [0.0] * total
for start in range(0, total, FS * 25):
    amp, freq, trem = rng.uniform(0.05, 0.45), rng.uniform(120, 300), rng.uniform(2, 6)
    length = min(FS * 18, total - start)
    for i in range(length):
        t = i / SR
        env = 0.5 + 0.5 * math.sin(2 * math.pi * trem * t)
        taper = min(1.0, i / 800, (length - i) / 800)
        samples[start + i] = amp * taper * math.sin(2 * math.pi * freq * t) * env
for i in range(total):
    samples[i] += rng.gauss(0.0, 0.01)
frames = bytearray()
for value in samples:
    v = max(-32768, min(32767, int(round(value * 32767))))
    frames += v.to_bytes(2, "little", signed=True)
open(sys.argv[1], "wb").write(bytes(frames))
PY
fi

# Split into 16 frame-aligned blocks of ~equal size.
if [ ! -f "$WORK/block0.pcm" ]; then
    python3 - "$WORK/audio.pcm" "$WORK" <<'PY'
import math, os, sys
pcm, work = open(sys.argv[1], "rb").read(), sys.argv[2]
FRAME = 640
n = len(pcm) // FRAME
blocks = 16
sizes = [n // blocks + (1 if i < n % blocks else 0) for i in range(blocks)]
off = 0
for i, size in enumerate(sizes):
    open(os.path.join(work, f"block{i}.pcm"), "wb").write(pcm[off*FRAME:(off+size)*FRAME])
    off += size
open(os.path.join(work, "nblocks"), "w").write(str(blocks))
PY
fi

post() { # $1=session $2=seq $3=file $4=final
    curl -sS -X POST --data-binary "@$3" \
        "$BASE/sessions/$1/chunks?seq=$2&final=$4"
}
json_field() { python3 -c "import json,sys; print(json.load(sys.stdin)['$1'])"; }

NB="$(cat "$WORK/nblocks")"

case "$PHASE" in
before)
    SID="$(curl -sS -X POST "$BASE/sessions" | tee "$WORK/create.json" \
        | json_field session_id)"
    echo "$SID" > "$WORK/session_id"
    echo "session: $SID  (persisted under \$STATE_DIR)"
    SEQ=0
    while [ "$SEQ" -lt 3 ]; do
        body="$(post "$SID" "$SEQ" "$WORK/block$SEQ.pcm" false)"
        echo "commit seq=$SEQ -> $body"
        SEQ=$((SEQ + 1))
    done
    echo "state now:"
    curl -sS "$BASE/sessions/$SID"; echo

    echo "--- lost receipt: re-send block 2 (same bytes) ---"
    post "$SID" 2 "$WORK/block2.pcm" false | json_field replayed | \
        sed 's/^/replayed=/'
    echo "--- same seq, different audio -> conflict ---"
    printf '\0' >> "$WORK/block2.pcm.conflict" ; cat "$WORK/block2.pcm" >> "$WORK/block2.pcm.conflict"
    curl -sS -o /dev/null -w 'status=%{http_code}\n' -X POST \
        --data-binary "@$WORK/block2.pcm.conflict" \
        "$BASE/sessions/$SID/chunks?seq=2&final=false"
    echo
    echo "Now restart:  docker compose restart streaming-ctc"
    ;;
after)
    SID="$(cat "$WORK/session_id")"
    echo "GET after restart (same session id, no re-create):"
    curl -sS "$BASE/sessions/$SID"; echo
    NEXT="$(curl -sS "$BASE/sessions/$SID" | json_field next_seq)"
    if [ "$NEXT" != 3 ]; then
        echo "expected next_seq=3, got $NEXT" >&2
        exit 1
    fi
    # Replay the last committed block across the restart as well.
    post "$SID" 2 "$WORK/block2.pcm" false | json_field replayed | \
        sed 's/^/post-restart replay replayed=/'

    SEQ=$NEXT
    while [ "$SEQ" -lt "$NB" ]; do
        post "$SID" "$SEQ" "$WORK/block$SEQ.pcm" false > /dev/null
        SEQ=$((SEQ + 1))
    done
    FINAL="$(post "$SID" "$SEQ" "" true)"  # empty body, final=true
    echo "final: $FINAL"
    echo "$FINAL" | json_field text > "$WORK/resumed_text"

    # Reference: the same recording in one final chunk on a fresh session.
    REF_SID="$(curl -sS -X POST "$BASE/sessions" | json_field session_id)"
    REF="$(curl -sS -X POST --data-binary "@$WORK/audio.pcm" \
        "$BASE/sessions/$REF_SID/chunks?seq=0&final=true")"
    echo "$REF" | json_field text > "$WORK/reference_text"
    if cmp -s "$WORK/resumed_text" "$WORK/reference_text"; then
        echo "resumed subtitle == one-shot decode: OK"
        cat "$WORK/resumed_text"; echo
    else
        echo "MISMATCH" >&2
        diff "$WORK/resumed_text" "$WORK/reference_text" >&2
        exit 1
    fi
    ;;
*)
    echo "usage: $0 before|after" >&2
    exit 2
    ;;
esac
