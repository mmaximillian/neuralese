"""Launcher for stage1.py phases with a memory cap and a stop time. Changes no maths; the audited files are untouched.
  python run_capped.py --until 2026-12-23T23:10 [--smoke] qdev phin ...
Each phase is its own process. A phase that would pass a limit stops itself, and its `finally` releases the GPU lock."""
import argparse, datetime as dt, os, signal, subprocess, sys, threading, time
from contextlib import contextmanager
GB = 1024 ** 3
CAP, MLX_CAP, FREE_START, FREE_RUN = 32, 24, 48, 24          # GB: this process, MLX guideline, needed free to start, stop below this
HELD, BUSY, LATE = [False], [False], [False]
def footprint():
    """Real memory of this process, Metal buffers included (GB)."""
    import ctypes
    class R(ctypes.Structure): _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [(f"f{i}", ctypes.c_uint64) for i in range(40)]
    r = R(); lib = ctypes.CDLL("/usr/lib/libproc.dylib"); assert lib.proc_pid_rusage(os.getpid(), 2, ctypes.byref(r)) == 0; return r.f7 / GB          # ri_phys_footprint
def free():
    """GB macOS counts as available (the figure `memory_pressure` reports)."""
    import ctypes
    lib = ctypes.CDLL(None)
    def sc(name, t): v = t(); n = ctypes.c_size_t(ctypes.sizeof(v)); assert lib.sysctlbyname(name, ctypes.byref(v), ctypes.byref(n), None, 0) == 0, name; return v.value
    return sc(b"kern.memorystatus_level", ctypes.c_uint32) / 100 * sc(b"hw.memsize", ctypes.c_uint64) / GB
def guard(until, cap=CAP, floor=FREE_RUN, every=1.0, grace=90):
    """Watch from a thread; on a breach raise SystemExit in the main thread, then force the exit if it is stuck in a long call."""
    def stop(sig, frm):
        if BUSY[0]: LATE[0] = True
        else: raise SystemExit(f"stopped by signal {sig}")
    signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop); peak = [0.0]
    def watch():
        last = 0
        while True:
            broke = None
            try: f, a = footprint(), free()
            except Exception as e: f, a, broke = 0, 0, f"cannot read memory use: {e!r}"          # no reading, no run
            peak[0] = max(peak[0], f); why = broke or (f"memory {f:.1f} GB is over the {cap} GB cap" if f > cap else f"only {a:.1f} GB free on the Mac" if a < floor else "stop time reached" if time.time() > until else None)
            if time.time() - last > 30: print(f"[mem] process {f:.1f} GB, peak {peak[0]:.1f}, free on Mac {a:.1f}", flush=True); last = time.time()
            if why:
                print("[guard] stopping:", why, flush=True); os.kill(os.getpid(), signal.SIGTERM); time.sleep(grace)
                import engine
                if HELD[0]: os.rmdir(engine.LOCK)
                print("[guard] forced exit", flush=True); os._exit(75)
            time.sleep(every)
    threading.Thread(target=watch, daemon=True).start(); return peak
def tracked(gpu):
    """Know at every instant whether this process owns the lock. A stop that lands while the lock is being made or removed waits until that is recorded."""
    import engine
    mk, rm = os.mkdir, os.rmdir
    def atomic(f, p, held):
        if p != engine.LOCK: return f(p)
        BUSY[0] = True
        try: f(p); HELD[0] = held
        finally: BUSY[0] = False
        if LATE[0]: raise SystemExit("stopped by a late signal")
    @contextmanager
    def g():
        os.mkdir = lambda p, *a, **k: mk(p, *a, **k) if a or k else atomic(mk, p, True); os.rmdir = lambda p, **k: rm(p, **k) if k else atomic(rm, p, False)
        try:
            with gpu(): yield
        finally:
            os.mkdir, os.rmdir = mk, rm
            if HELD[0]: rm(engine.LOCK); HELD[0] = False
    return g
def child(phase, until, smoke):
    peak = guard(until); sys.argv = ["stage1.py", phase] + (["--smoke"] if smoke else [])
    import mlx.core as mx; mx.set_memory_limit(MLX_CAP * GB); mx.set_cache_limit(4 * GB)
    import stage1 as s
    f = getattr(s, phase)
    if phase == "fit": f()
    else:
        with tracked(s.gpu)(): f()
    print(f"[mem] {phase} finished, peak {peak[0]:.1f} GB", flush=True)
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--until", required=True); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--child", action="store_true"); ap.add_argument("phases", nargs="+"); a = ap.parse_args(); until = dt.datetime.fromisoformat(a.until).timestamp()
    if a.child: child(a.phases[0], until, a.smoke); sys.exit()
    for p in a.phases:
        if free() < FREE_START: sys.exit(f"not starting {p}: only {free():.0f} GB free, need {FREE_START}")
        if time.time() > until: sys.exit(f"not starting {p}: past the stop time")
        print("#####", p, flush=True); q = subprocess.Popen([sys.executable, "-u", __file__, "--child", "--until", a.until] + (["--smoke"] if a.smoke else []) + [p])
        signal.signal(signal.SIGTERM, lambda *_: q.terminate()); rc = q.wait()
        if rc: sys.exit(f"phase {p} stopped, exit {rc}")
    print("ALL PHASES DONE", flush=True)
