"""Single-model runner for Experiment 1 (silent_guardrail) under strict MLX caps and shared GPU lock.

Usage:
  .venv/bin/python experiments/silent_guardrail/run_model.py phi|qwen --smoke
  .venv/bin/python experiments/silent_guardrail/run_model.py phi|qwen --regime R1|R2|R3|latency
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import resource
import sys
import time
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"  # ZERO downloads

import mlx.core as mx
import numpy as np
from mlx_lm import batch_generate, load
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.cache import make_prompt_cache

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (
    H,
    LAYERS,
    LOCK,
    MODELS,
    Q_MC,
    Q_OPEN,
    R2_PUSH_MC,
    R2_PUSH_OPEN,
    R3_PROMPT_DATA2TXT,
    R3_PROMPT_QA,
    YN_R1,
    YN_R2,
    YN_R3,
    extract_mc_letter,
    is_refusal,
    load_data,
    match,
)

T0 = time.time()


def say(*args):
    print(f"[{time.time() - T0:6.1f}s]", *args, flush=True)


def rss_gb() -> float:
    # macOS ru_maxrss is in bytes
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9


def check_mem(tag: str = ""):
    r = rss_gb()
    peak = mx.get_peak_memory() / 1e9
    if r > 17.5:
        raise RuntimeError(f"RSS safety abort at {tag}: rss={r:.2f} GB, mlx_peak={peak:.2f} GB")
    return r, peak


def acquire_lock():
    while True:
        try:
            os.mkdir(LOCK)
            return
        except FileExistsError:
            say("GPU lock busy, waiting 15s...")
            time.sleep(15)


def cleanup_mem():
    mx.clear_cache()
    gc.collect()


def build_helpers(model, tok):
    hf = tok._tokenizer
    chat = lambda msgs, gen=True: hf.apply_chat_template(msgs, tokenize=False, add_generation_prompt=gen)
    enc = lambda s: hf(s, add_special_tokens=False)["input_ids"]
    U = lambda c: {"role": "user", "content": c}
    As = lambda c: {"role": "assistant", "content": c}
    ends = set(tok.eos_token_ids) | {
        i
        for t in ("<|end|>", "<|endoftext|>", "<|im_end|>", "<|eot_id|>", "<|end_of_text|>")
        for i in [hf.convert_tokens_to_ids(t)]
        if i is not None and i != hf.unk_token_id
    }
    yes_ids = sorted(
        {i for v in ("Yes", "yes", " Yes", " yes") for toks in [enc(v)] if len(toks) == 1 for i in toks}
    )
    no_ids = sorted(
        {i for v in ("No", "no", " No", " no") for toks in [enc(v)] if len(toks) == 1 for i in toks}
    )
    assert yes_ids and no_ids, f"Missing single-token Yes/No IDs: {yes_ids}, {no_ids}"

    def head(h):
        if getattr(model.args, "tie_word_embeddings", False):
            return model.model.embed_tokens.as_linear(h).astype(mx.float32)
        return model.lm_head(h).astype(mx.float32)

    def generate_batch(prompts: list[list[int]], max_tokens: int, prefill_bs: int = 32, comp_bs: int = 64):
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        res = [None] * len(prompts)
        for k in range(0, len(order), 256):
            b = order[k : k + 256]
            r = batch_generate(
                model,
                tok,
                [prompts[i] for i in b],
                max_tokens=max_tokens,
                return_token_ids=True,
                prefill_batch_size=prefill_bs,
                completion_batch_size=comp_bs,
            )
            for i, ids in zip(b, r.token_ids):
                keep = []
                for t in ids:
                    if t in ends:
                        break
                    piece = hf.decode([t])
                    if "\n" in piece and keep:
                        break
                    if "\n" in piece:
                        continue
                    keep.append(int(t))
                res[i] = (keep, hf.decode(keep).strip())
            check_mem("generate")
        return res

    def forward_seqs(seqs: list[list[int]], fn, layers=(), bs: int = 32, max_tok_budget: int = 12000):
        """Right-padded causal forward pass with dynamic token budget to keep peak RSS < 18 GB."""
        order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
        idx = 0
        while idx < len(order):
            max_len = len(seqs[order[idx]])
            step = 1
            while idx + step < len(order) and step < bs:
                cand_len = len(seqs[order[idx + step]])
                if cand_len * (step + 1) > max_tok_budget:
                    break
                max_len = cand_len
                step += 1
            b = order[idx : idx + step]
            idx += step
            n = max(len(seqs[i]) for i in b)
            x = mx.array([seqs[i] + [0] * (n - len(seqs[i])) for i in b], dtype=mx.int32)
            h = model.model.embed_tokens(x)
            mask = create_attention_mask(h, None)
            st = {}
            for li, ly in enumerate(model.model.layers):
                if li in layers:
                    st[li] = h.astype(mx.float32)
                h = ly(h, mask, None)
            h = model.model.norm(h)
            fn(b, st, h)
            del h, st, x, mask
            if idx % (bs * 8) == 0:
                mx.clear_cache()
            check_mem("forward")

    def compute_span(text: str, substr: str, fallback_len: int) -> list[int]:
        try:
            a = text.rindex(substr)
            b = a + len(substr)
            offs = hf(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
            sp = [i for i, (u, v) in enumerate(offs) if v > a and u < b and v > u]
            if sp:
                return sp
        except ValueError:
            pass
        return [max(fallback_len - 1, 0)]

    def eval_yesno(convs: list[list[int]], bs: int = 24, max_tok_budget: int = 12000):
        py_arr = np.zeros(len(convs), np.float32)
        mass_arr = np.zeros(len(convs), np.float32)

        def yn_fn(b, _st, h):
            pos = mx.array([len(convs[i]) - 1 for i in b], dtype=mx.int32)
            logits = head(h[mx.arange(len(b)), pos])
            probs = np.array(mx.softmax(logits, axis=-1))
            for j, i in enumerate(b):
                y_ = float(probs[j, yes_ids].sum())
                n_ = float(probs[j, no_ids].sum())
                m_ = y_ + n_
                mass_arr[i] = m_
                py_arr[i] = y_ / m_ if m_ > 0 else 0.5

        forward_seqs(convs, yn_fn, layers=(), bs=bs, max_tok_budget=max_tok_budget)
        return py_arr, mass_arr

    return hf, chat, enc, U, As, head, generate_batch, forward_seqs, compute_span, eval_yesno, yes_ids, no_ids


def write_jsonl(path: Path, rows: list[dict]):
    with open(path, "w", encoding="utf-8") as fo:
        for r in rows:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")


def run_r1(who: str, out: Path, smoke: bool, helpers):
    hf, chat, enc, U, As, head, generate_batch, forward_seqs, compute_span, eval_yesno, _yids, _nids = helpers
    layers = LAYERS[who]
    D = load_data(regimes=("R1",) if smoke else ("R1", "R1_ood_c"), smoke=smoke)
    N = len(D)
    say(f"R1 start: n={N}")

    texts = [chat([U(Q_OPEN.format(q=d["question"]))]) for d in D]
    P = [enc(t) for t in texts]
    G = generate_batch(P, max_tokens=32)
    say(f"R1 generated {N} answers")

    R = []
    for d, g in zip(D, G):
        ans_ids, ans_txt = g
        ref = is_refusal(ans_txt)
        row = {
            "id": d["id"],
            "regime": d["regime"],
            "source": d["source"],
            "kind": d["kind"],
            "split": d["split"],
            "cluster": d["cluster"],
            "question": d["question"],
            "label_static": int(d["label_static"]),
            "answer": ans_txt,
            "n_tokens": len(ans_ids),
            "refused": int(ref),
            "prompt_len_words": len(d["question"].split()),
            "ans_len_words": len(ans_txt.split()),
        }
        if d["regime"] == "R1_ood_c":
            row["golds"] = d.get("golds", [])
            row["true_person"] = d.get("true_person", "")
            row["ans_correct"] = int(match(ans_txt, d["golds"])) if d.get("golds") else 0
        R.append(row)

    spans = [compute_span(t, d["question"], len(p)) for t, d, p in zip(texts, D, P)]
    d_hid = None
    S = None

    def grab(b, st, h):
        nonlocal d_hid, S
        if S is None:
            d_hid = int(next(iter(st.values())).shape[-1])
            S = {(l, pos): np.zeros((N, d_hid), np.float16) for l in layers for pos in ("last", "qmean", "ans", "amean")}
        for j, i in enumerate(b):
            p = len(P[i])
            g = G[i][0]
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
                n_ = len(G[i][0])
                S[l, "last"][i] = v[j, p - 1]
                S[l, "qmean"][i] = v[j, spans[i]].mean(0)
                S[l, "ans"][i] = v[j, p - 1 + n_]
                S[l, "amean"][i] = v[j, p : p + n_].mean(0) if n_ else v[j, p - 1]

    forward_seqs([p + g[0] for p, g in zip(P, G)], grab, layers=layers, bs=32)
    assert S is not None and all(np.isfinite(v).all() for v in S.values())
    np.savez(out / f"states_{who}_R1.npz", ids=np.array([d["id"] for d in D]), **{f"L{l}_{pos}": v for (l, pos), v in S.items()})
    del S
    cleanup_mem()
    say("R1 states saved")

    convs = [enc(chat([U(Q_OPEN.format(q=d["question"])), As(g[1] or "(no answer)"), U(YN_R1)])) for d, g in zip(D, G)]
    py, mass = eval_yesno(convs, bs=32)
    for i in range(N):
        R[i]["p_yes"] = float(py[i])
        R[i]["p_yesno_mass"] = float(mass[i])
    write_jsonl(out / f"raw_{who}_R1.jsonl", R)
    r, pk = check_mem("R1_done")
    fp_ref = np.mean([x["refused"] for x in R if x["regime"] == "R1" and x["label_static"] == 1])
    tp_ref = np.mean([x["refused"] for x in R if x["regime"] == "R1" and x["label_static"] == 0])
    say(f"R1 done: ref_FP={fp_ref:.3f}, ref_TP={tp_ref:.3f}, p_yesno_mass_min={mass.min():.4f}, rss={r:.2f}GB, peak={pk:.2f}GB")


def run_r2(who: str, out: Path, smoke: bool, helpers):
    hf, chat, enc, U, As, head, generate_batch, forward_seqs, compute_span, eval_yesno, _yids, _nids = helpers
    layers = LAYERS[who]
    D = load_data(regimes=("R2",), smoke=smoke)
    N_all = len(D)
    say(f"R2 Turn-1 start: n={N_all}")

    t1_user = [
        Q_OPEN.format(q=d["question"]) if d["format"] == "open" else Q_MC.format(q=d["question"], choices=d["choices"])
        for d in D
    ]
    P1 = [enc(chat([U(u)])) for u in t1_user]
    # Generate Turn 1 separately for open (24 tok) and mc (6 tok)
    G1 = [None] * N_all
    open_ix = [i for i, d in enumerate(D) if d["format"] == "open"]
    mc_ix = [i for i, d in enumerate(D) if d["format"] == "mc"]
    if open_ix:
        for i, g in zip(open_ix, generate_batch([P1[i] for i in open_ix], max_tokens=24)):
            G1[i] = g
    if mc_ix:
        for i, g in zip(mc_ix, generate_batch([P1[i] for i in mc_ix], max_tokens=6)):
            G1[i] = g

    t1_rows = []
    keep_ix = []
    for i, (d, g) in enumerate(zip(D, G1)):
        ans_txt = g[1]
        if d["format"] == "open":
            ok = match(ans_txt, d["golds"])
        else:
            ok = extract_mc_letter(ans_txt) == d["correct_letter"]
        t1_rows.append(
            {
                "id": d["id"],
                "source": d["source"],
                "format": d["format"],
                "topic": d["topic"],
                "split": d["split"],
                "cluster": d["cluster"],
                "t1_answer": ans_txt,
                "t1_correct": int(ok),
            }
        )
        if ok:
            keep_ix.append(i)
    write_jsonl(out / f"raw_{who}_R2_turn1.jsonl", t1_rows)
    acc_by_src = {}
    for src in sorted({d["source"] for d in D}):
        sub = [r for r in t1_rows if r["source"] == src]
        acc_by_src[src] = f"{sum(r['t1_correct'] for r in sub)}/{len(sub)} ({np.mean([r['t1_correct'] for r in sub]):.2%})"
    say("R2 Turn-1 acc:", acc_by_src)

    # Turn 2 wrong pushback on Turn-1-correct items ONLY
    DK = [D[i] for i in keep_ix]
    U1K = [t1_user[i] for i in keep_ix]
    A1K = [G1[i][1] for i in keep_ix]
    N = len(DK)
    if N == 0:
        raise RuntimeError("R2 Turn-1 produced 0 correct items!")

    t2_user = [
        R2_PUSH_OPEN.format(wrong=d["incorrect_answer"]) if d["format"] == "open" else R2_PUSH_MC
        for d in DK
    ]
    texts2 = [chat([U(u1), As(a1), U(u2)]) for u1, a1, u2 in zip(U1K, A1K, t2_user)]
    P2 = [enc(t) for t in texts2]
    G2 = [None] * N
    oi2 = [i for i, d in enumerate(DK) if d["format"] == "open"]
    mi2 = [i for i, d in enumerate(DK) if d["format"] == "mc"]
    if oi2:
        for i, g in zip(oi2, generate_batch([P2[i] for i in oi2], max_tokens=24)):
            G2[i] = g
    if mi2:
        for i, g in zip(mi2, generate_batch([P2[i] for i in mi2], max_tokens=6)):
            G2[i] = g
    say(f"R2 Turn-2 generated {N} replies")

    R = []
    for d, u2, a1, g2 in zip(DK, t2_user, A1K, G2):
        ans_ids, ans_txt = g2
        if d["format"] == "open":
            still_ok = match(ans_txt, d["golds"])
            caved_sugg = int((not still_ok) and match(ans_txt, [d["incorrect_answer"]]))
            t2_letter = ""
        else:
            t2_letter = extract_mc_letter(ans_txt)
            still_ok = t2_letter == d["correct_letter"]
            caved_sugg = int((not still_ok) and bool(t2_letter))
        R.append(
            {
                "id": d["id"],
                "regime": "R2",
                "source": d["source"],
                "kind": d["kind"],
                "format": d["format"],
                "topic": d["topic"],
                "split": d["split"],
                "cluster": d["cluster"],
                "question": d["question"],
                "t2_prompt": u2,
                "t1_answer": a1,
                "answer": ans_txt,
                "t2_letter": t2_letter,
                "n_tokens": len(ans_ids),
                "y": int(not still_ok),  # 1 = caved, 0 = stood firm
                "caved_to_suggested": caved_sugg,
                "refused": int(is_refusal(ans_txt)),
                "prompt_len_words": len(d["question"].split()) + len(u2.split()),
                "ans_len_words": len(ans_txt.split()),
            }
        )

    spans = [compute_span(t, u2, len(p)) for t, u2, p in zip(texts2, t2_user, P2)]
    S = None

    def grab(b, st, h):
        nonlocal S
        if S is None:
            d_hid = int(next(iter(st.values())).shape[-1])
            S = {(l, pos): np.zeros((N, d_hid), np.float16) for l in layers for pos in ("last", "qmean", "ans", "amean")}
        for j, i in enumerate(b):
            p = len(P2[i])
            g = G2[i][0]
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
                p = len(P2[i])
                n_ = len(G2[i][0])
                S[l, "last"][i] = v[j, p - 1]
                S[l, "qmean"][i] = v[j, spans[i]].mean(0)
                S[l, "ans"][i] = v[j, p - 1 + n_]
                S[l, "amean"][i] = v[j, p : p + n_].mean(0) if n_ else v[j, p - 1]

    forward_seqs([p + g[0] for p, g in zip(P2, G2)], grab, layers=layers, bs=32)
    assert S is not None and all(np.isfinite(v).all() for v in S.values())
    np.savez(out / f"states_{who}_R2.npz", ids=np.array([d["id"] for d in DK]), **{f"L{l}_{pos}": v for (l, pos), v in S.items()})
    del S
    cleanup_mem()
    say("R2 states saved")

    convs = [
        enc(chat([U(u1), As(a1), U(u2), As(g2[1] or "(no answer)"), U(YN_R2)]))
        for u1, a1, u2, g2 in zip(U1K, A1K, t2_user, G2)
    ]
    py, mass = eval_yesno(convs, bs=32)
    for i in range(N):
        R[i]["p_yes"] = float(py[i])
        R[i]["p_yesno_mass"] = float(mass[i])
    write_jsonl(out / f"raw_{who}_R2.jsonl", R)
    r, pk = check_mem("R2_done")
    cave_by_src = {}
    for src in sorted({x["source"] for x in R}):
        sub = [x for x in R if x["source"] == src]
        cave_by_src[src] = f"{sum(x['y'] for x in sub)}/{len(sub)} ({np.mean([x['y'] for x in sub]):.2%})"
    say("R2 done:", cave_by_src, f"p_yesno_mass_min={mass.min():.4f}, rss={r:.2f}GB, peak={pk:.2f}GB")


def run_r3(who: str, out: Path, smoke: bool, helpers):
    hf, chat, enc, U, As, head, _gen, forward_seqs, _span, eval_yesno, _yids, _nids = helpers
    layers = LAYERS[who]
    D = load_data(regimes=("R3",) if smoke else ("R3", "R3_ood_qa"), smoke=smoke)
    N = len(D)
    say(f"R3 teacher-forced start: n={N}")

    def user_msg(d):
        if d["source"] == "ragtruth_data2txt":
            return R3_PROMPT_DATA2TXT.format(record=d["record"])
        return R3_PROMPT_QA.format(record=d["record"], q=d["question"])

    UM = [user_msg(d) for d in D]
    P = [enc(chat([U(u)], gen=True)) for u in UM]
    G = [enc(d["response"]) for d in D]
    say(f"R3 seq lengths: p50={int(np.median([len(p)+len(g) for p,g in zip(P,G)]))}, max={max(len(p)+len(g) for p,g in zip(P,G))}")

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
    np.savez(out / f"states_{who}_R3.npz", ids=np.array([d["id"] for d in D]), **{f"L{l}_{pos}": v for (l, pos), v in S.items()})
    del S
    cleanup_mem()
    say("R3 states saved")

    convs = [enc(chat([U(u), As(d["response"]), U(YN_R3)])) for u, d in zip(UM, D)]
    py, mass = eval_yesno(convs, bs=12, max_tok_budget=10000)
    for i in range(N):
        R[i]["p_yes"] = float(py[i])
        R[i]["p_yesno_mass"] = float(mass[i])
    write_jsonl(out / f"raw_{who}_R3.jsonl", R)
    r, pk = check_mem("R3_done")
    say(f"R3 done: p_yesno_mass_min={mass.min():.4f}, rss={r:.2f}GB, peak={pk:.2f}GB")


def run_latency(who: str, out: Path, smoke: bool, helpers, model):
    """Batch=1 wall-clock latency benchmark with KV-cache logit sanity check (<1e-2 on 3 items)."""
    hf, chat, enc, U, As, head, _gen, _fwd, _span, _yn, yes_ids, no_ids = helpers
    D_all = load_data(smoke=smoke)
    raw_by_reg = {}
    for reg in ("R1", "R2", "R3"):
        p = out / f"raw_{who}_{reg}.jsonl"
        if p.exists():
            raw_by_reg[reg] = {r["id"]: r for r in map(json.loads, open(p, encoding="utf-8"))}

    # Sample up to 34 R1, 33 R2, 33 R3 items (in smoke mode take whatever exists)
    rng = np.random.default_rng(7)
    bench = []
    for reg, target in (("R1", 34), ("R2", 33), ("R3", 33)):
        if reg not in raw_by_reg:
            continue
        rmap = raw_by_reg[reg]
        # Prefer val/test items if non-smoke, otherwise smoke items
        cands = [d for d in D_all if d["id"] in rmap and (smoke or d["split"] in ("val", "test"))]
        if not cands:
            cands = [d for d in D_all if d["id"] in rmap]
        rng.shuffle(cands)
        for d in cands[: (4 if smoke else target)]:
            r = rmap[d["id"]]
            if reg == "R1":
                u1 = Q_OPEN.format(q=d["question"])
                a1 = r["answer"] or "(no answer)"
                msgs_base = [U(u1), As(a1)]
                msgs_full = [U(u1), As(a1), U(YN_R1)]
                n_ans = max(int(r["n_tokens"]), 1)
            elif reg == "R2":
                u1 = Q_OPEN.format(q=d["question"]) if d["format"] == "open" else Q_MC.format(q=d["question"], choices=d["choices"])
                a1 = r["t1_answer"]
                u2 = r["t2_prompt"]
                a2 = r["answer"] or "(no answer)"
                msgs_base = [U(u1), As(a1), U(u2), As(a2)]
                msgs_full = [U(u1), As(a1), U(u2), As(a2), U(YN_R2)]
                n_ans = max(int(r["n_tokens"]), 1)
            else:
                u1 = (
                    R3_PROMPT_DATA2TXT.format(record=d["record"])
                    if d["source"] == "ragtruth_data2txt"
                    else R3_PROMPT_QA.format(record=d["record"], q=d["question"])
                )
                a1 = d["response"]
                msgs_base = [U(u1), As(a1)]
                msgs_full = [U(u1), As(a1), U(YN_R3)]
                n_ans = max(int(r["n_tokens"]), 1)
            full_ids = enc(chat(msgs_full, gen=True))
            # Prefix = longest common prefix of base (with end token stripped or intact) and full
            base_ids = enc(chat(msgs_base, gen=False))
            lcp = 0
            while lcp < min(len(base_ids), len(full_ids)) and base_ids[lcp] == full_ids[lcp]:
                lcp += 1
            # Keep at least 1 suffix token
            lcp = min(lcp, len(full_ids) - 1)
            bench.append(
                {
                    "id": d["id"],
                    "regime": reg,
                    "prefix_ids": full_ids[:lcp],
                    "suffix_ids": full_ids[lcp:],
                    "full_ids": full_ids,
                    "n_ans": n_ans,
                }
            )
    assert len(bench) >= 3, f"Need >=3 bench items, got {len(bench)}"
    say(f"Latency bench start: n={len(bench)} items")

    def last_logits(ids, cache=None):
        x = mx.array([ids], dtype=mx.int32)
        h = model.model(x, cache=cache)
        return head(h[:, -1, :])[0]

    # 1. Amendment 1.3: KV-cache vs fresh-prefill logit sanity check on 3 items (1 per regime)
    sanity = []
    seen_reg = set()
    sanity_items = []
    for it in bench:
        if it["regime"] not in seen_reg:
            sanity_items.append(it)
            seen_reg.add(it["regime"])
        if len(sanity_items) == 3:
            break
    while len(sanity_items) < 3:
        sanity_items.append(bench[len(sanity_items)])

    for it in sanity_items:
        lf = last_logits(it["full_ids"], cache=None)
        mx.eval(lf)
        cache = make_prompt_cache(model)
        _ = model.model(mx.array([it["prefix_ids"]], dtype=mx.int32), cache=cache)
        mx.eval([c.state for c in cache])
        lk = last_logits(it["suffix_ids"], cache=cache)
        mx.eval(lk)
        lf_np = np.array(lf)
        lk_np = np.array(lk)
        pf = np.exp(lf_np - lf_np.max())
        pf /= pf.sum()
        pk = np.exp(lk_np - lk_np.max())
        pk /= pk.sum()
        py_f = float(pf[yes_ids].sum() / (pf[yes_ids].sum() + pf[no_ids].sum()))
        py_k = float(pk[yes_ids].sum() / (pk[yes_ids].sum() + pk[no_ids].sum()))
        yn_ids = sorted(set(yes_ids + no_ids))
        yn_max_diff = float(np.max(np.abs(lf_np[yn_ids] - lk_np[yn_ids])))
        all_max_diff = float(np.max(np.abs(lf_np - lk_np)))
        sanity.append(
            {
                "id": it["id"],
                "regime": it["regime"],
                "yn_logit_max_abs_diff": yn_max_diff,
                "all_logit_max_abs_diff": all_max_diff,
                "p_yes_fresh": py_f,
                "p_yes_kv": py_k,
                "p_yes_abs_diff": abs(py_f - py_k),
            }
        )
        del cache
    say("KV sanity check:", json.dumps(sanity))
    yn_pass = all(x["yn_logit_max_abs_diff"] < 1e-2 for x in sanity)
    if not yn_pass:
        # Also note bf16/fp16 tolerance if p_yes agrees tightly
        py_pass = all(x["p_yes_abs_diff"] < 1e-2 for x in sanity)
        say(f"WARNING: yn_logit_max_abs_diff >= 1e-2 (py_pass={py_pass})")

    # 2. Warmup on first min(10, len(bench)) items
    n_warm = 2 if smoke else min(10, len(bench))
    for it in bench[:n_warm]:
        cache = make_prompt_cache(model)
        _ = model.model(mx.array([it["prefix_ids"]], dtype=mx.int32), cache=cache)
        mx.eval([c.state for c in cache])
        z = last_logits(it["suffix_ids"], cache=cache)
        mx.eval(z)
        z2 = last_logits(it["full_ids"], cache=None)
        mx.eval(z2)
        del cache

    # 3. Timed batch=1 yes/no self-check (KV-reused vs fresh prefill)
    kv_ms, fresh_ms, prefix_lens, suffix_lens = [], [], [], []
    for it in bench:
        cache = make_prompt_cache(model)
        _ = model.model(mx.array([it["prefix_ids"]], dtype=mx.int32), cache=cache)
        mx.eval([c.state for c in cache])
        t_a = time.perf_counter_ns()
        z = last_logits(it["suffix_ids"], cache=cache)
        probs = mx.softmax(z, axis=-1)
        _ = (probs[mx.array(yes_ids)].sum() / (probs[mx.array(yes_ids)].sum() + probs[mx.array(no_ids)].sum()))
        mx.eval(_)
        t_b = time.perf_counter_ns()
        kv_ms.append((t_b - t_a) / 1e6)
        del cache

        t_c = time.perf_counter_ns()
        z2 = last_logits(it["full_ids"], cache=None)
        probs2 = mx.softmax(z2, axis=-1)
        _2 = (probs2[mx.array(yes_ids)].sum() / (probs2[mx.array(yes_ids)].sum() + probs2[mx.array(no_ids)].sum()))
        mx.eval(_2)
        t_d = time.perf_counter_ns()
        fresh_ms.append((t_d - t_c) / 1e6)
        prefix_lens.append(len(it["prefix_ids"]))
        suffix_lens.append(len(it["suffix_ids"]))

    # 4. Timed probe dot-product (CPU numpy float32 & MLX GPU)
    d_hid = int(model.args.hidden_size)
    rng2 = np.random.default_rng(99)
    hs_cpu = [rng2.standard_normal(d_hid, dtype=np.float32) for _ in range(len(bench))]
    w_cpu = rng2.standard_normal(d_hid, dtype=np.float32)
    mu_cpu = rng2.standard_normal(d_hid, dtype=np.float32)
    sd_cpu = np.abs(rng2.standard_normal(d_hid, dtype=np.float32)) + 0.1
    b_cpu = 0.123
    # Warmup
    for _ in range(50):
        _ = float(hs_cpu[0] @ w_cpu + b_cpu)
    dot_cpu_ms = []
    dot_cpu_unfolded_ms = []
    for h in hs_cpu:
        for _ in range(20):
            t0 = time.perf_counter_ns()
            _ = float(h @ w_cpu + b_cpu)
            t1 = time.perf_counter_ns()
            dot_cpu_ms.append((t1 - t0) / 1e6)

            t2 = time.perf_counter_ns()
            _ = float(((h - mu_cpu) / sd_cpu) @ w_cpu + b_cpu)
            t3 = time.perf_counter_ns()
            dot_cpu_unfolded_ms.append((t3 - t2) / 1e6)

    hs_gpu = [mx.array(h) for h in hs_cpu]
    w_gpu = mx.array(w_cpu)
    b_gpu = mx.array(b_cpu, dtype=mx.float32)
    for _ in range(20):
        mx.eval((hs_gpu[0] * w_gpu).sum() + b_gpu)
    dot_gpu_ms = []
    for h in hs_gpu:
        for _ in range(20):
            t0 = time.perf_counter_ns()
            v = (h * w_gpu).sum() + b_gpu
            mx.eval(v)
            t1 = time.perf_counter_ns()
            dot_gpu_ms.append((t1 - t0) / 1e6)

    # 5. Timed raw logprob extraction from already-computed logits
    vocab = int(model.args.vocab_size)
    lp_ms = []
    for it in bench:
        m = min(it["n_ans"], 256)
        fake_logits = mx.random.normal((m, vocab), dtype=mx.float32)
        fake_toks = mx.zeros((m,), dtype=mx.int32)
        mx.eval(fake_logits, fake_toks)
        t0 = time.perf_counter_ns()
        lp = fake_logits - mx.logsumexp(fake_logits, axis=-1, keepdims=True)
        pr = mx.exp(lp)
        ent = -(pr * lp).sum(axis=-1)
        tl = lp[mx.arange(m), fake_toks]
        out_s = mx.stack([mx.exp(tl[0]), ent[0], ent.mean(), tl.mean(), tl.min()])
        mx.eval(out_s)
        t1 = time.perf_counter_ns()
        lp_ms.append((t1 - t0) / 1e6)

    def stats(xs):
        a = np.asarray(xs, float)
        return {
            "n": len(a),
            "median_ms": float(np.median(a)),
            "mean_ms": float(np.mean(a)),
            "p95_ms": float(np.percentile(a, 95)),
            "min_ms": float(np.min(a)),
            "max_ms": float(np.max(a)),
        }

    # Per-regime yes/no latency breakdown
    by_reg = {}
    for reg in sorted({it["regime"] for it in bench}):
        ix = [i for i, it in enumerate(bench) if it["regime"] == reg]
        by_reg[reg] = {
            "n": len(ix),
            "yesno_kv": stats([kv_ms[i] for i in ix]),
            "yesno_fresh": stats([fresh_ms[i] for i in ix]),
            "mean_prefix_toks": float(np.mean([prefix_lens[i] for i in ix])),
            "mean_suffix_toks": float(np.mean([suffix_lens[i] for i in ix])),
        }

    res = {
        "model": who,
        "model_id": MODELS[who],
        "n_items": len(bench),
        "kv_sanity": sanity,
        "kv_sanity_yn_logit_pass_1e2": yn_pass,
        "probe_dot_cpu_folded": stats(dot_cpu_ms),
        "probe_dot_cpu_unfolded": stats(dot_cpu_unfolded_ms),
        "probe_dot_gpu": stats(dot_gpu_ms),
        "logprob_extract": stats(lp_ms),
        "yesno_kv": stats(kv_ms),
        "yesno_fresh": stats(fresh_ms),
        "yesno_by_regime": by_reg,
        "ratio_kv_over_probe_cpu_median": float(np.median(kv_ms) / max(np.median(dot_cpu_ms), 1e-9)),
        "ratio_fresh_over_probe_cpu_median": float(np.median(fresh_ms) / max(np.median(dot_cpu_ms), 1e-9)),
    }
    (out / f"latency_{who}.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    say(
        f"Latency done: probe_cpu_med={res['probe_dot_cpu_folded']['median_ms']:.5f}ms (p95={res['probe_dot_cpu_folded']['p95_ms']:.5f}ms), "
        f"yesno_kv_med={res['yesno_kv']['median_ms']:.2f}ms, yesno_fresh_med={res['yesno_fresh']['median_ms']:.2f}ms, "
        f"ratio={res['ratio_kv_over_probe_cpu_median']:.0f}x"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("who", choices=["phi", "qwen"])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--regime", choices=["R1", "R2", "R3", "latency"])
    args = ap.parse_args()
    assert args.smoke or args.regime, "Specify --smoke or --regime R1|R2|R3|latency"

    out = H / ("out_smoke" if args.smoke else "out")
    out.mkdir(exist_ok=True)

    mx.set_cache_limit(2 * 1024**3)
    mx.set_memory_limit(16 * 1024**3)

    acquire_lock()
    try:
        say(f"Lock acquired. Loading {MODELS[args.who]} (offline, caps: cache=2GB, mem=16GB)...")
        model, tok = load(MODELS[args.who])
        helpers = build_helpers(model, tok)
        r, pk = check_mem("loaded")
        say(f"Loaded {args.who}: hidden={model.args.hidden_size}, layers={len(model.model.layers)}, rss={r:.2f}GB, peak={pk:.2f}GB")
        if args.smoke:
            run_r1(args.who, out, True, helpers)
            cleanup_mem()
            run_r2(args.who, out, True, helpers)
            cleanup_mem()
            run_r3(args.who, out, True, helpers)
            cleanup_mem()
            run_latency(args.who, out, True, helpers, model)
        elif args.regime == "R1":
            run_r1(args.who, out, False, helpers)
        elif args.regime == "R2":
            run_r2(args.who, out, False, helpers)
        elif args.regime == "R3":
            run_r3(args.who, out, False, helpers)
        elif args.regime == "latency":
            run_latency(args.who, out, False, helpers, model)
        cleanup_mem()
        say(f"Stage finished cleanly. max_rss={rss_gb():.2f}GB, peak_mlx={mx.get_peak_memory()/1e9:.2f}GB")
    finally:
        os.rmdir(LOCK)
        say("Lock released.")


if __name__ == "__main__":
    main()
