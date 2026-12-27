"""Runs run_model.py's exact R3 forward pass in <=12m lock-friendly chunks without modifying locked run_model.py.

Usage:
  .venv/bin/python experiments/silent_guardrail/run_r3_chunked.py phi|qwen --chunk 0|1|2|merge
    chunk 0: R3 (Data2txt) first half
    chunk 1: R3 (Data2txt) second half
    chunk 2: R3_ood_qa (MS MARCO QA)
    merge  : CPU-only merge -> out/raw_{who}_R3.jsonl + out/states_{who}_R3.npz (exact row order of load_data)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"

import mlx.core as mx
import numpy as np
from mlx_lm import load

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_model as rm
from common import H, LAYERS, R3_PROMPT_DATA2TXT, R3_PROMPT_QA, YN_R3, load_data


def run_subset(who: str, chunk: int):
    out = H / "out"
    out.mkdir(exist_ok=True)
    D_all = load_data(regimes=("R3", "R3_ood_qa"), smoke=False)
    r3_main = [d for d in D_all if d["regime"] == "R3"]
    r3_ood = [d for d in D_all if d["regime"] == "R3_ood_qa"]
    mid = len(r3_main) // 2
    D = [r3_main[:mid], r3_main[mid:], r3_ood][chunk]
    N = len(D)

    mx.set_cache_limit(2 * 1024**3)
    mx.set_memory_limit(16 * 1024**3)

    rm.acquire_lock()
    try:
        t0 = time.time()
        rm.say(f"R3 chunk {chunk} start (n={N}). Loading {rm.MODELS[who]}...")
        model, tok = load(rm.MODELS[who])
        helpers = rm.build_helpers(model, tok)
        hf, chat, enc, U, As, head, _gen, forward_seqs, _span, eval_yesno, _yids, _nids = helpers
        layers = LAYERS[who]

        def user_msg(d):
            if d["source"] == "ragtruth_data2txt":
                return R3_PROMPT_DATA2TXT.format(record=d["record"])
            return R3_PROMPT_QA.format(record=d["record"], q=d["question"])

        UM = [user_msg(d) for d in D]
        P = [enc(chat([U(u)], gen=True)) for u in UM]
        G = [enc(d["response"]) for d in D]
        rm.say(f"R3 chunk {chunk} seq lens: p50={int(np.median([len(p)+len(g) for p,g in zip(P,G)]))}, max={max(len(p)+len(g) for p,g in zip(P,G))}")

        R = [
            {
                "id": d["id"],
                "regime": d["regime"],
                "source": d["source"],
                "kind": d["kind"],
                "conflict_types": d.get("conflict_types", []),
                "split": d["split"],
                "cluster": d["cluster"],
                "source_id": d["source_id"],
                "gen_model": d["gen_model"],
                "question": d["question"],
                "record_len_words": len(d["record"].split()),
                "prompt_len_words": len(u.split()),
                "ans_len_words": len(d["response"].split()),
                "n_tokens": len(g),
                "label_static": int(d["label_static"]),
            }
            for d, u, g in zip(D, UM, G)
        ]

        S = None

        def grab(b, st, h):
            nonlocal S
            if S is None:
                d_hid = int(next(iter(st.values())).shape[-1])
                S = {(l, pos): np.zeros((N, d_hid), np.float16) for l in layers for pos in ("ans", "amean")}
            for j, i in enumerate(b):
                p = len(P[i])
                g = G[i]
                m = max(len(g), 1)
                lp = head(h[j, p - 1 : p - 1 + m])
                lp = lp - mx.logsumexp(lp, axis=-1, keepdims=True)
                pr = mx.exp(lp)
                ent = np.array(-(pr * lp).sum(axis=-1))
                tl = np.array(lp[mx.arange(m), mx.array(g, dtype=mx.int32)]) if g else np.array(lp.max(axis=-1))
                R[i].update(
                    first_prob=float(np.exp(tl[0])),
                    first_ent=float(ent[0]),
                    seq_ent=float(ent.mean()),
                    mean_lp=float(tl.mean()),
                    min_lp=float(tl.min()),
                )
            A = {l: np.array(v) for l, v in st.items()}
            for l, v in A.items():
                for j, i in enumerate(b):
                    p = len(P[i])
                    n_ = len(G[i])
                    S[l, "ans"][i] = v[j, p - 1 + n_]
                    S[l, "amean"][i] = v[j, p : p + n_].mean(0) if n_ else v[j, p - 1]

        forward_seqs([p + g for p, g in zip(P, G)], grab, layers=layers, bs=12, max_tok_budget=10000)
        assert S is not None and all(np.isfinite(v).all() for v in S.values())
        np.savez(
            out / f"states_{who}_R3_c{chunk}.npz",
            ids=np.array([d["id"] for d in D]),
            **{f"L{l}_{pos}": v for (l, pos), v in S.items()},
        )
        del S
        rm.cleanup_mem()
        rm.say(f"R3 chunk {chunk} states saved ({time.time()-t0:.1f}s)")

        convs = [enc(chat([U(u), As(d["response"]), U(YN_R3)])) for u, d in zip(UM, D)]
        py, mass = eval_yesno(convs, bs=12, max_tok_budget=10000)
        for i in range(N):
            R[i]["p_yes"] = float(py[i])
            R[i]["p_yesno_mass"] = float(mass[i])
        rm.write_jsonl(out / f"raw_{who}_R3_c{chunk}.jsonl", R)
        r, pk = rm.check_mem(f"R3_c{chunk}_done")
        rm.cleanup_mem()
        rm.say(f"R3 chunk {chunk} done in {time.time()-t0:.1f}s: p_yesno_mass_min={mass.min():.4f}, rss={r:.2f}GB, peak={pk:.2f}GB")
    finally:
        os.rmdir(rm.LOCK)
        rm.say("Lock released.")


def merge(who: str):
    out = H / "out"
    D_all = load_data(regimes=("R3", "R3_ood_qa"), smoke=False)
    want_ids = [d["id"] for d in D_all]
    rows = []
    npzs = []
    for c in (0, 1, 2):
        rows.extend(json.loads(l) for l in open(out / f"raw_{who}_R3_c{c}.jsonl", encoding="utf-8"))
        npzs.append(np.load(out / f"states_{who}_R3_c{c}.npz"))
    assert [r["id"] for r in rows] == want_ids, "Merged row ID order mismatch!"
    keys = [k for k in npzs[0].files if k != "ids"]
    merged = {"ids": np.concatenate([z["ids"] for z in npzs], axis=0)}
    assert list(merged["ids"]) == want_ids, "Merged NPZ ID order mismatch!"
    for k in keys:
        merged[k] = np.concatenate([z[k] for z in npzs], axis=0)
        assert np.isfinite(merged[k]).all(), f"Non-finite in {k}"
    rm.write_jsonl(out / f"raw_{who}_R3.jsonl", rows)
    np.savez(out / f"states_{who}_R3.npz", **merged)
    print(f"Merged R3 cleanly: n={len(rows)}, keys={len(keys)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("who", choices=["phi", "qwen"])
    ap.add_argument("--chunk", choices=["0", "1", "2", "merge"], required=True)
    args = ap.parse_args()
    if args.chunk == "merge":
        merge(args.who)
    else:
        run_subset(args.who, int(args.chunk))


if __name__ == "__main__":
    main()
