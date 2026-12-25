"""The launcher's limits work and never remove another pair's lock (temporary lock folder, no GPU)."""
import os, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
P = """
import sys, time, os; sys.path.insert(0, %r); import numpy as np, mlx.core as mx; mx.set_default_device(mx.cpu); import engine, run_capped as r; engine.LOCK = %r
r.guard(time.time() + %s, cap=%s, floor=%s, every=.2, grace=%s)
with r.tracked(engine.gpu)():
    %s
"""
def go(lock, secs=99, cap=32, floor=0, grace=60, body="time.sleep(30)"): return subprocess.run([sys.executable, "-c", P % (os.path.dirname(os.path.abspath(__file__)), lock, secs, cap, floor, grace, body)], capture_output=True, text=True, timeout=50)
with tempfile.TemporaryDirectory() as d:
    L = d + "/lock"
    r = go(L, secs=2); assert r.returncode and "stop time" in r.stdout and not os.path.exists(L), r
    r = go(L, cap=1.5, body="x = np.ones(3 * 2**27); time.sleep(30)"); assert "over the" in r.stdout and not os.path.exists(L), r
    r = go(L, cap=1.5, body="x = mx.ones((3 * 2**28,)); mx.eval(x); time.sleep(30)"); assert "over the" in r.stdout and not os.path.exists(L), r
    r = go(L, floor=10**6); assert "free on the Mac" in r.stdout and not os.path.exists(L), r
    r = go(L, secs=2, grace=2, body="import signal; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(30)"); assert r.returncode == 75 and not os.path.exists(L), r
    r = go(L, body="r.free = None; time.sleep(30)"); assert "cannot read memory use" in r.stdout and not os.path.exists(L), r
    with ThreadPoolExecutor(6) as ex:          # stops landing at every moment around taking the lock
        def one(k): q = f"{d}/k{k}"; r = go(q, secs=.0005 * k, floor=0); return r.returncode != 0 and not os.path.exists(q)
        assert all(ex.map(one, range(48))), "a badly timed stop left a lock behind"
    os.mkdir(L); r = go(L, secs=2); assert r.returncode and os.path.exists(L), "removed someone else's lock"
print("launcher tests pass")
