"""pred-opus round-5 checks. CPU device, tiny random weights, train passages only."""
import sys, json, importlib.util
from pathlib import Path
import numpy as np, mlx.core as mx
mx.set_default_device(mx.cpu)
H = Path(__file__).resolve().parent; sys.path.insert(0, str(H))
import common as C, stage0_phi as N0, stage1_qwen_states as N1
from transformers import AutoTokenizer
from mlx_lm.models import phi3
import subprocess, tempfile, shutil, hashlib
OLD = Path(tempfile.mkdtemp())
for f in ("common.py", "stage0_phi.py", "stage1_qwen_states.py", "stage2_phi_eval.py", "analyse.py"): shutil.copy(H/f, OLD)
subprocess.run(["patch", "-R", "-f", "-s", "-p2", "-d", str(OLD), "-i", str(H/"mem_patch.diff")], check=True)
for f, h in (("stage0_phi.py", "626c5152bf4b"), ("stage1_qwen_states.py", "db1224e88919")): assert hashlib.sha256((OLD/f).read_bytes()).hexdigest().startswith(h), "old file is not the signed one"
def old(n):
    s = importlib.util.spec_from_file_location("old_"+n, OLD/f"{n}.py"); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
O0, O1 = old("stage0_phi"), old("stage1_qwen_states")
tr = C.verify_and_load_data(True)["train"][:60]
a = phi3.ModelArgs(model_type="phi3", hidden_size=32, num_hidden_layers=9, intermediate_size=64, num_attention_heads=4, num_key_value_heads=2, rms_norm_eps=1e-5, vocab_size=200064, tie_word_embeddings=True)
mx.random.seed(0); M = phi3.Model(a); mx.eval(M.parameters())
for name, o, n, mid, L in (("stage0", O0.compute_surprisals_and_layer, N0.compute_surprisals_and_layer, C.PHI_MODEL, 6), ("stage1", O1.qwen_surprisal_and_l7, N1.qwen_surprisal_and_l7, C.QWEN_MODEL, 7)):
    t = AutoTokenizer.from_pretrained(mid, local_files_only=True)
    _, s1, h1 = o(M, t, tr, layer=L, batch_size=8, label="old"); _, s2, h2 = n(M, t, tr, layer=L, batch_size=8, label="new")
    print(name, "max surprisal difference", max(abs(x-y) for p, q in zip(s1, s2) for x, y in zip(p, q)), "| lengths equal", all(len(p) == len(q) for p, q in zip(s1, s2)), "| states identical", all(np.array_equal(p, q) for p, q in zip(h1, h2)))
del M; mx.clear_cache()
# would the guard have seen the incident? fill the cache, then follow the patch's order (clear, then check)
C.MLX_HARD_MEM_LIMIT_BYTES = 10**9
def fill():
    for i in range(6): x = mx.zeros((250+i, 1024, 1024)); mx.eval(x); del x
fill(); print("cache filled to GB", round(mx.get_cache_memory()/1e9, 2), "(limit for this demo 1 GB)")
mx.clear_cache()
try: C.check_mem(mx, "patch order"); print("patch order (clear, then check): guard SILENT")
except MemoryError: print("patch order: guard fires")
fill()
try: C.check_mem(mx, "check first"); print("check first: guard SILENT")
except MemoryError: print("check first, then clear: guard fires")
