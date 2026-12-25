"""pred-opus recheck of N1-N3. CPU device only."""
import sys, re, hashlib, shutil, subprocess, tempfile
from pathlib import Path
import mlx.core as mx, numpy as np
mx.set_default_device(mx.cpu)
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H))
import common as C
T = Path(tempfile.mkdtemp()); F = ("common.py", "stage0_phi.py", "stage1_qwen_states.py", "stage2_phi_eval.py", "analyse.py")
for f in F + ("test_mem_r5.py",): shutil.copy(H/f, T)
r = subprocess.run(["patch", "-R", "-f", "-s", "-p2", "-d", str(T), "-i", str(H/"n_patch.diff")], capture_output=True, text=True)
prev = dict(zip(F, ("807a642b7aa5", "83c58b54adb3", "cb93218c2da9", "b6912036a1f3", "07cd9f2f5b35")))
print("reverse patch rc", r.returncode, r.stdout[-200:], "| equals the files I reviewed:", all(hashlib.sha256((T/f).read_bytes()).hexdigest().startswith(h) for f, h in prev.items()))
C.verify_lock(); print("LOCK matches")
for f in F[1:4]:
    L = (H/f).read_text().split("\n"); ck = [i for i, l in enumerate(L) if "check_mem(" in l]; cl = [i for i, l in enumerate(L) if "mx.clear_cache()" in l]
    print(f, "clear_cache calls not preceded by check_mem within 12 lines:", [c+1 for c in cl if not any(0 < c-k <= 12 for k in ck)], "| checks", len(ck), "clears", len(cl))
C.MLX_HARD_MEM_LIMIT_BYTES = 10**9
for n in range(6): x = mx.zeros((250+n, 1024, 1024)); mx.eval(x); del x
try: C.check_mem(mx, "real mlx cache"); print("guard SILENT")
except MemoryError as e: print("guard fires on real MLX cache:", str(e)[:150])
print([n for n in dir(C) if "out_dir" in n])
import types
for a in ("out", "out_smoke_r5", "out_smoke/../out", "/tmp/x"):
    for s in (True, False):
        try: print(a, "smoke" if s else "real", "->", [str(p).split("pred_residual/")[-1] for p in C.resolve_out_dirs(s, a)])
        except TypeError as e: print("signature", e)
        except Exception as e: print(a, "smoke" if s else "real", "-> refused", type(e).__name__)
