#!/usr/bin/env python3
"""Regression tests for calibration-session occupancy (single active slot).

Bug: the manager freed the active slot in a ``finally`` even when finalize
or abort was *rejected*, so:
  * an empty-round finalize (409) silently dropped the round -- no way to
    upload into the same session and retry;
  * duplicate finalize / abort returned 409 yet still released the slot,
    letting a second round start while the first was still finalizing and
    then overwrite the new statistics;
  * abort after an empty finalize reported "no active session".

These tests drive the real ASGI app in-process (TestClient) and use threads
for the concurrency cases. Every test leaves its round terminal.

Run from the repo root:  python3 tests/session_lifecycle_test.py
"""

import os
import sys
import tempfile
import threading
import time

os.environ.setdefault("MAX_ACTIVATION_ROWS", "50")
_TMP = tempfile.mkdtemp(prefix="bn_lifecycle_")
os.environ["TEMP_DIR"] = _TMP

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

import app.main as main  # noqa: E402
from app.calibration import CalibrationSession  # noqa: E402

app = main.app
client = TestClient(app)
checks = 0


def check(name, cond):
    global checks
    checks += 1
    assert cond, f"FAILED: {name}"
    print(f"ok {checks:02d} - {name}")


def batch(rows, shift=2.0, seed=1):
    r = np.random.default_rng(seed)
    return r.normal(shift, 1.0, size=(rows, 8)).tolist()


def leftover_dirs():
    return [d for d in os.listdir(_TMP) if os.path.isdir(os.path.join(_TMP, d))]


def new_round(rows=20, seed=1):
    r = client.post("/calibration/start")
    assert r.status_code == 201, r.text
    sid = r.json()["session_id"]
    if rows:
        rr = client.post(
            f"/calibration/{sid}/batches", json={"features": batch(rows, seed=seed)}
        )
        assert rr.status_code == 200, rr.text
    return sid


# ---------------------------------------------------------------------------
# 0. While a round is *aborting*, concurrent requests are rejected and the
#    slot stays held until the cleanup is done.
# ---------------------------------------------------------------------------
sid = new_round(rows=10, seed=9)
entered = threading.Event()
release = threading.Event()
real_begin_abort = CalibrationSession._begin_abort


def slow_begin_abort(self):
    real_begin_abort(self)
    if self.id == sid:
        entered.set()
        release.wait(5.0)


CalibrationSession._begin_abort = slow_begin_abort
try:
    box = {}

    def do_abort():
        box["r"] = client.post(f"/calibration/{sid}/abort")

    th = threading.Thread(target=do_abort)
    th.start()
    assert entered.wait(5.0), "abort did not reach in-progress state"
    check("session is aborting while abort runs",
          client.get(f"/calibration/{sid}").json()["state"] == "aborting")
    check("duplicate abort during abort -> 409",
          client.post(f"/calibration/{sid}/abort").status_code == 409)
    check("finalize during abort -> 409",
          client.post(f"/calibration/{sid}/finalize", json={}).status_code == 409)
    check("start during abort -> 409",
          client.post("/calibration/start").status_code == 409)
    check("temp files still present while abort in progress", leftover_dirs() != [])
    release.set()
    th.join(10.0)
    check("first abort -> 200", box["r"].status_code == 200)
finally:
    CalibrationSession._begin_abort = real_begin_abort
check("temp files gone once abort returned", leftover_dirs() == [])
r = client.post("/calibration/start")
check("start allowed after abort finished", r.status_code == 201)
client.post(f"/calibration/{r.json()['session_id']}/abort")

# ---------------------------------------------------------------------------
# 1. Empty-round finalize is rejected but the session stays usable.
# ---------------------------------------------------------------------------
sid = new_round(rows=0)
r = client.post(f"/calibration/{sid}/finalize", json={})
check("empty finalize -> 409", r.status_code == 409)
check("empty finalize keeps session open",
      client.get(f"/calibration/{sid}").json()["state"] == "open")

r = client.post("/calibration/start")
check("start while empty round open -> 409", r.status_code == 409)

r = client.post(f"/calibration/{sid}/batches", json={"features": batch(25, seed=2)})
check("late batch into rejected session -> 200", r.status_code == 200)
v_before = client.get("/model").json()["version"]
r = client.post(f"/calibration/{sid}/finalize", json={})
check("finalize after late batch -> 200", r.status_code == 200)
check("late-batch finalize bumped version by exactly 1",
      r.json()["version"] == v_before + 1)
check("no temp files left after late-batch success", leftover_dirs() == [])

# ---------------------------------------------------------------------------
# 2. Empty-round finalize followed by abort in the same session.
# ---------------------------------------------------------------------------
sid = new_round(rows=0)
check("empty finalize #2 -> 409",
      client.post(f"/calibration/{sid}/finalize", json={}).status_code == 409)
r = client.post(f"/calibration/{sid}/abort")
check("abort after rejected finalize -> 200", r.status_code == 200)
check("abort state is aborted", r.json()["state"] == "aborted")
check("aborted empty round cleaned up", leftover_dirs() == [])
check("finalize on aborted session -> 409",
      client.post(f"/calibration/{sid}/finalize", json={}).status_code == 409)
check("batch on aborted session -> 409",
      client.post(f"/calibration/{sid}/batches",
                  json={"features": batch(5)}).status_code == 409)
r = client.post("/calibration/start")
check("new round startable after abort", r.status_code == 201)
client.post(f"/calibration/{r.json()['session_id']}/abort")

# ---------------------------------------------------------------------------
# 3. Duplicate finalize while a finalize is in progress -> 409, and no new
#    round can start until the first one finishes.
# ---------------------------------------------------------------------------
sid = new_round(rows=40, seed=3)
entered = threading.Event()
release = threading.Event()
real_begin_finalize = CalibrationSession._begin_finalize


def slow_begin_finalize(self):
    real_begin_finalize(self)
    if self.id == sid:
        entered.set()
        release.wait(5.0)


CalibrationSession._begin_finalize = slow_begin_finalize
try:
    box = {}

    def do_finalize():
        box["r"] = client.post(f"/calibration/{sid}/finalize", json={})

    th = threading.Thread(target=do_finalize)
    th.start()
    assert entered.wait(5.0), "finalize did not reach in-progress state"
    check("session is finalizing while finalize runs",
          client.get(f"/calibration/{sid}").json()["state"] == "finalizing")
    check("duplicate finalize during finalize -> 409",
          client.post(f"/calibration/{sid}/finalize", json={}).status_code == 409)
    check("abort during finalize -> 409",
          client.post(f"/calibration/{sid}/abort").status_code == 409)
    check("start during finalize -> 409",
          client.post("/calibration/start").status_code == 409)

    release.set()
    th.join(10.0)
    res = box["r"]
    check("first finalize still commits -> 200", res.status_code == 200)
    check("version bumped exactly once (no override by an early round)",
          res.json()["version"] == client.get("/model").json()["version"])
finally:
    CalibrationSession._begin_finalize = real_begin_finalize

check("temp files gone after concurrent-finalize round", leftover_dirs() == [])
r = client.post("/calibration/start")
check("start allowed after in-progress round finished", r.status_code == 201)
client.post(f"/calibration/{r.json()['session_id']}/abort")

# ---------------------------------------------------------------------------
# 4. Concurrent finalize + abort from fresh threads: exactly one wins, the
#    other gets 409, and the slot frees only after cleanup.
# ---------------------------------------------------------------------------
sid = new_round(rows=30, seed=4)
barrier = threading.Barrier(2)
results = {}


def race(name, fn):
    barrier.wait()
    results[name] = fn()


threads = [
    threading.Thread(target=race, args=(name, fn))
    for name, fn in (
        ("finalize", lambda: client.post(f"/calibration/{sid}/finalize", json={})),
        ("abort", lambda: client.post(f"/calibration/{sid}/abort")),
    )
]
for th in threads:
    th.start()
for th in threads:
    th.join(10.0)
while len(results) < 2:
    time.sleep(0.05)
f_code = results["finalize"].status_code
a_code = results["abort"].status_code
check("finalize/abort race: one 200 and one 409",
      sorted([f_code, a_code]) == [200, 409])
check("race round left no temp files", leftover_dirs() == [])
model_version = client.get("/model").json()["version"]
if f_code == 200:
    check("committed round set model version to its reported version",
          results["finalize"].json()["version"] == model_version)

# ---------------------------------------------------------------------------
# 5. Success bumps version once; failure/abort keep the old one and clean up.
# ---------------------------------------------------------------------------
v0 = client.get("/model").json()["version"]
sid = new_round(rows=15, seed=5)
r = client.post(f"/calibration/{sid}/finalize", json={"fail_after_layer1": True})
check("failed round -> 500", r.status_code == 500)
check("failure leaves version unchanged", client.get("/model").json()["version"] == v0)
check("failure cleaned temp files", leftover_dirs() == [])
r = client.post("/calibration/start")
check("new round after failed finalize -> 201", r.status_code == 201)
sid = r.json()["session_id"]
client.post(f"/calibration/{sid}/batches", json={"features": batch(15, seed=6)})
r = client.post(f"/calibration/{sid}/abort")
check("abort existing open round -> 200", r.status_code == 200)
check("abort leaves version unchanged", client.get("/model").json()["version"] == v0)
check("abort cleaned temp files", leftover_dirs() == [])

# ---------------------------------------------------------------------------
# 6. Inference keeps serving the old version while a round is in progress.
# ---------------------------------------------------------------------------
v0 = client.get("/model").json()["version"]
sid = new_round(rows=20, seed=7)
r = client.post("/infer", json={"features": batch(3, seed=8)})
check("infer during open round -> old version", r.json()["version"] == v0)
client.post(f"/calibration/{sid}/abort")

print(f"\nAll {checks} lifecycle checks passed.")
