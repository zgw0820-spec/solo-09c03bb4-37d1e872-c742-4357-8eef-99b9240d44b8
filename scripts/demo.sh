#!/usr/bin/env bash
# End-to-end API demo against a running service (default http://127.0.0.1:8000).
#
#   docker compose up -d --build
#   ./scripts/demo.sh
#
# Scenario S: empty-round finalize is rejected (409) -- the session stays open
#             for late batches, or can be aborted; no new round may start.
# Scenario A: calibrate with batches whose total activation far exceeds the
#             in-memory row cap (spill to temp files + chunked passes).
# Scenario B: inject a fault after layer-1 statistics; inference keeps
#             serving the old version and the next round can start.
# Scenario C: duplicate finalize / abort / new round while a finalize is
#             running all return 409; the in-flight finalize still commits
#             exactly once and frees the slot only after cleanup.
set -euo pipefail

BASE="${BASE:-http://127.0.0.1:8000}"
HERE="$(cd "$(dirname "$0")" && pwd)"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

req() { # req METHOD PATH [BODY_FILE]
  local method="$1" path="$2" body="${3:-}"
  if [[ -n "$body" ]]; then
    curl -sS -w '\nHTTP %{http_code}\n' -X "$method" "$BASE$path" \
      -H 'Content-Type: application/json' --data @"$body"
  else
    curl -sS -w '\nHTTP %{http_code}\n' -X "$method" "$BASE$path"
  fi
}

# req_json: like req, body on stdout for piping; HTTP status on stderr.
req_json() { # req_json METHOD PATH [BODY_FILE]
  local method="$1" path="$2" body="${3:-}"
  if [[ -n "$body" ]]; then
    curl -sS -w '\n%{http_code}' -X "$method" "$BASE$path" \
      -H 'Content-Type: application/json' --data @"$body"
  else
    curl -sS -w '\n%{http_code}' -X "$method" "$BASE$path"
  fi
}

start_round() { # start_round -> prints session id, or fails on non-201
  local body status
  body="$(req_json POST /calibration/start)"
  status="${body##*$'\n'}"
  body="${body%$'\n'*}"
  if [[ "$status" != "201" ]]; then
    echo "start failed (HTTP $status): $body" >&2
    return 1
  fi
  echo "start -> HTTP $status" >&2
  python3 -c 'import json,sys; print(json.load(sys.stdin)["session_id"])' <<<"$body"
}

echo '=== 0. current model (old camera statistics) ==='
req GET /model

echo
echo '=== S. empty-round settlement: 409, then late batch or abort ==='
echo '{"fail_after_layer1": false}' > "$WORK/fin_ok.json"
echo '{}' > "$WORK/fin_empty.json"

echo '--- S.1 start, then finalize with no batches -> rejected ---'
SID="$(start_round)"
echo "session: $SID"
req POST "/calibration/$SID/finalize" "$WORK/fin_empty.json" || true

echo '--- S.2 the slot is still held: a new round cannot start -> 409 ---'
req POST /calibration/start || true

echo '--- S.3 upload into the SAME session and finalize -> 200 ---'
python3 "$HERE/gen_batch.py" 40 2.5 11 > "$WORK/late.json"
req POST "/calibration/$SID/batches" "$WORK/late.json"
req POST "/calibration/$SID/finalize" "$WORK/fin_ok.json"

echo
echo '--- S.4 empty round, then abort in the same session -> 200 ---'
SID="$(start_round)"
echo "session: $SID"
req POST "/calibration/$SID/finalize" "$WORK/fin_empty.json" || true
req POST "/calibration/$SID/abort"

echo
echo '=== A. calibration with activations that do not fit in memory ==='
echo '--- A.1 start a calibration round (note chunk_rows vs. batch sizes) ---'
SID="$(start_round)"
echo "session: $SID"

echo
echo '--- A.2 upload three batches of 150 rows each (cap is 64 rows) ---'
for i in 1 2 3; do
  python3 "$HERE/gen_batch.py" 150 2.5 "$i" > "$WORK/b$i.json"
  req POST "/calibration/$SID/batches" "$WORK/b$i.json"
  echo
  echo '--- inference during calibration still serves the old version ---'
  python3 "$HERE/gen_batch.py" 2 2.5 99 > "$WORK/probe.json"
  req POST /infer "$WORK/probe.json" | python3 -c \
    "import json,sys; lines=sys.stdin.read().rsplit('\n',2); d=json.loads(lines[0]); print('version:', d['version'], '| predictions:', d['predictions'], '|', lines[1].strip())"
done

echo
echo '--- A.3 finalize: both layers commit together, version bumps ---'
req POST "/calibration/$SID/finalize" "$WORK/fin_ok.json"

echo
echo '--- A.4 inference now serves the new version ---'
req POST /infer "$WORK/probe.json"

echo
echo '=== B. failure after layer-1 statistics: old version keeps serving ==='
echo '--- B.1 start a second round and upload one batch ---'
SID2="$(start_round)"
echo "session: $SID2"
python3 "$HERE/gen_batch.py" 120 3.0 7 > "$WORK/bb.json"
req POST "/calibration/$SID2/batches" "$WORK/bb.json"

echo
echo '--- B.2 finalize with injected fault after layer-1 statistics ---'
echo '{"fail_after_layer1": true}' > "$WORK/finfail.json"
req POST "/calibration/$SID2/finalize" "$WORK/finfail.json" || true

echo
echo '--- B.3 model and inference are unchanged (previous version) ---'
req GET /model
req POST /infer "$WORK/probe.json"

echo
echo '--- B.4 failed session status (temp files already cleaned up) ---'
req GET "/calibration/$SID2"

echo
echo '--- B.5 slot was freed only after cleanup: a new round starts -> 201 ---'
SID3="$(start_round)"

echo
echo '=== C. concurrent settlement on the new round ==='
echo '--- C.1 first finalize holds the round in "finalizing" (demo_hold_ms) ---'
python3 "$HERE/gen_batch.py" 40 3.0 21 > "$WORK/cb.json"
req POST "/calibration/$SID3/batches" "$WORK/cb.json"
echo '{"demo_hold_ms": 1500}' > "$WORK/cslow.json"
( req POST "/calibration/$SID3/finalize" "$WORK/cslow.json" > "$WORK/c1.out" 2>&1 ) &
FIN_PID=$!

# Give the in-flight finalize a moment to enter the "finalizing" state.
sleep 0.5

echo '--- C.2 duplicate finalize / abort / start while it runs -> all 409 ---'
req POST "/calibration/$SID3/finalize" "$WORK/fin_empty.json" || true
req POST "/calibration/$SID3/abort" || true
req POST /calibration/start || true

echo '--- C.3 wait for the in-flight finalize: still 200, commits once ---'
wait "$FIN_PID"
cat "$WORK/c1.out"

echo '--- C.4 a new round may now start -> 201 ---'
SID4="$(start_round)"
echo "session: $SID4"
req POST "/calibration/$SID4/abort"

echo
echo '=== done ==='
