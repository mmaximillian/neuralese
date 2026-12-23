"""Exploratory Exp A2: Full-Rank Cross-Lingual Stranger Hub (M = 5,000 EN Hub <-> ES Llama-3.1).

Pre-registered in Amendment 2 of experiments/stranger/SPEC.md:
  1. Reuses the 1,000 train + 200 val Spanish translations from calibration_es.json
     and translates the remaining 4,000 train + 300 val sentences via Qwen3-4B (bs=48).
  2. Caches Llama-3.1 Spanish means (raw & stopword-stripped) and Qwen3/Phi-4 English
     stopword-stripped means sequentially (<= 16 GB peak RAM, under .gpu.lock).
  3. Evaluates on N = 150 Q&A + N = 20 Recon:
       - H3_5k_raw          (EN Hub <-> ES Llama-3.1, raw sentence means, M=5000)
       - H3_5k_nostop       (EN Hub <-> ES Llama-3.1, function words stripped, M=5000)
       - H3_5k_perm_control (sentence-permuted ES control — destroys EN<->ES pairing!)
  4. Translates any non-English Llama-3.1 answers back to English with Qwen3-4B so
     H3 never fails falsely by answering in Spanish, and reports cognate vs non-cognate F1.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import re
import time
from typing import Any

import mlx.core as mx
from mlx_lm import batch_generate, load as mlx_load
import numpy as np

from experiments.stranger.run_stranger_eval import (
    CACHE_DIR,
    DATA_DIR,
    MODEL_PATHS,
    RESULTS_DIR,
    any_contains,
    best_f1,
    bootstrap_ci,
    bootstrap_diff_ci,
    compose_hub_map,
    eval_arm_on_receiver,
    fit_model_to_frozen_hub,
    fit_spectral_hub,
    gpu_lock,
    measure_geometry_retrieval,
)

EN_STOP = {
    "the", "a", "an", "of", "to", "in", "on", "at", "by", "for", "with", "from", "as",
    "is", "was", "are", "were", "be", "been", "being", "that", "this", "these", "those",
    "it", "its", "and", "or", "but", "not", "no", "nor", "so", "if", "then", "than",
    "he", "she", "they", "them", "his", "her", "their", "we", "you", "i", "my", "our",
    "has", "have", "had", "do", "does", "did", "will", "would", "can", "could", "may",
    "might", "shall", "should", "into", "over", "under", "about", "after", "before",
    "between", "through", "during", "without", "within", "along", "across", "which",
    "who", "whom", "whose", "where", "when", "why", "how", "there", "here", "all", "any",
}
ES_STOP = {
    "el", "la", "los", "las", "un", "una", "unos", "unas", "de", "del", "al", "a", "en",
    "con", "por", "para", "sin", "sobre", "entre", "hasta", "desde", "hacia", "que",
    "y", "e", "o", "u", "pero", "sino", "ni", "no", "si", "sí", "se", "su", "sus", "le",
    "les", "lo", "me", "te", "nos", "es", "son", "era", "eran", "fue", "fueron", "ser",
    "estar", "está", "están", "estaba", "ha", "han", "había", "hay", "como", "más", "menos",
    "muy", "también", "este", "esta", "estos", "estas", "ese", "esa", "esos", "esas",
    "aquel", "aquella", "donde", "cuando", "quien", "quienes", "cual", "cuales", "cuyo",
    "todo", "toda", "todos", "todas", "otro", "otra", "otros", "otras", "ya", "aún",
}


def _strip_stopwords(sent: str, stop_set: set[str]) -> str:
    words = re.findall(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñ0-9'-]+", sent)
    kept = [w for w in words if w.lower() not in stop_set]
    return " ".join(kept) if kept else sent


def _mean_l0_list(model: Any, tok: Any, sentences: list[str]) -> tuple[np.ndarray, float]:
    emb = model.model.embed_tokens
    vecs: list[np.ndarray] = []
    sq_sum, n_el = 0.0, 0
    for s in sentences:
        ids = tok.encode(s.strip(), add_special_tokens=False) or [0]
        e = emb(mx.array([ids], dtype=mx.int32))[0].astype(mx.float32)
        m = mx.mean(e, axis=0)
        sq = mx.sum(e * e)
        mx.eval(m, sq)
        vecs.append(np.array(m, dtype=np.float32))
        sq_sum += float(sq.item())
        n_el += int(e.shape[0]) * int(e.shape[1])
    return np.stack(vecs, axis=0), float(np.sqrt(sq_sum / max(1, n_el)))


def ensure_5k_spanish() -> dict[str, Any]:
    out_path = DATA_DIR / "calibration_es_5k.json"
    if out_path.exists():
        print(f"[es-5k] Reusing existing {out_path}", flush=True)
        return json.loads(out_path.read_text())

    cal_en = json.loads((DATA_DIR / "calibration_en.json").read_text())
    tr_en = cal_en["train_sentences"]
    va_en = cal_en["val_sentences"]

    # Reuse already-translated first 1000 train + 200 val from calibration_es.json!
    prev_path = DATA_DIR / "calibration_es.json"
    prev = json.loads(prev_path.read_text()) if prev_path.exists() else {"train_sentences": [], "val_sentences": []}
    tr_es = list(prev.get("train_sentences", []))
    va_es = list(prev.get("val_sentences", []))

    todo_tr = tr_en[len(tr_es) :]
    todo_va = va_en[len(va_es) :]
    all_todo = todo_tr + todo_va
    print(f"[es-5k] Reusing {len(tr_es)} train + {len(va_es)} val; translating remaining {len(all_todo)} sentences...", flush=True)

    t0 = time.perf_counter()
    new_es: list[str] = []
    if all_todo:
        with gpu_lock():
            model, tok = mlx_load(MODEL_PATHS["qwen3"])
            prompts_ids: list[list[int]] = []
            for sent in all_todo:
                p = tok.apply_chat_template(
                    [
                        {
                            "role": "system",
                            "content": "Translate the English sentence into natural Spanish. Output ONLY the Spanish sentence, nothing else.",
                        },
                        {"role": "user", "content": sent},
                    ],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                prompts_ids.append(tok.encode(p, add_special_tokens=False))

            bs = 48
            for start in range(0, len(prompts_ids), bs):
                chunk = prompts_ids[start : start + bs]
                resp = batch_generate(model, tok, prompts=chunk, max_tokens=56, verbose=False)
                for j, raw_txt in enumerate(resp.texts):
                    clean = raw_txt.strip().splitlines()[0].strip() if raw_txt.strip() else all_todo[start + j]
                    new_es.append(clean)
                done = len(new_es)
                if done % 480 == 0 or done == len(all_todo):
                    el = time.perf_counter() - t0
                    eta = (el / done) * (len(all_todo) - done)
                    print(f"  translated {done:4d}/{len(all_todo)} ({el:.0f}s, ETA {eta:.0f}s)", flush=True)
            del model, tok
            mx.clear_cache()

    tr_es.extend(new_es[: len(todo_tr)])
    va_es.extend(new_es[len(todo_tr) :])
    assert len(tr_es) == len(tr_en) and len(va_es) == len(va_en)

    # Measure overall lexical overlap
    en_tot, sh_tot = 0, 0
    for a, b in zip(tr_en + va_en, tr_es + va_es):
        ew = set(re.findall(r"[a-z]+", a.lower()))
        sw = set(re.findall(r"[a-z]+", b.lower()))
        en_tot += len(ew)
        sh_tot += len(ew & sw)

    # Spot-check 10 newly translated sentences from the new 4,300 batch
    if new_es:
        rng_chk = random.Random(2026)
        sample_k = min(10, len(new_es))
        print("[es-5k] Spot-check of newly translated EN -> ES pairs:", flush=True)
        for idx_s in rng_chk.sample(range(len(new_es)), sample_k):
            print(f"    EN: {all_todo[idx_s][:80]}", flush=True)
            print(f"    ES: {new_es[idx_s][:80]}", flush=True)

    payload = {
        "translator": MODEL_PATHS["qwen3"],
        "n_train": len(tr_es),
        "n_val": len(va_es),
        "en_es_word_overlap_rate": round(sh_tot / max(1, en_tot), 4),
        "train_sentences": tr_es,
        "val_sentences": va_es,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"[es-5k] Saved {out_path} | EN/ES word overlap = {payload['en_es_word_overlap_rate']*100:.1f}%", flush=True)
    return payload


def ensure_5k_es_caches(cal_en: dict[str, Any], cal_es: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    p_l = CACHE_DIR / "llama31_es_5k.npz"
    p_q_ns = CACHE_DIR / "qwen3_en_nostop_5k.npz"
    p_p_ns = CACHE_DIR / "phi4_en_nostop_5k.npz"

    tr_en_ns = [_strip_stopwords(s, EN_STOP) for s in cal_en["train_sentences"]]
    va_en_ns = [_strip_stopwords(s, EN_STOP) for s in cal_en["val_sentences"]]
    tr_es_ns = [_strip_stopwords(s, ES_STOP) for s in cal_es["train_sentences"]]
    va_es_ns = [_strip_stopwords(s, ES_STOP) for s in cal_es["val_sentences"]]

    if not p_q_ns.exists():
        with gpu_lock():
            m, t = mlx_load(MODEL_PATHS["qwen3"])
            xtr, rms = _mean_l0_list(m, t, tr_en_ns)
            xva, _ = _mean_l0_list(m, t, va_en_ns)
            del m, t
            mx.clear_cache()
        np.savez(str(p_q_ns), X_train_l0=xtr, X_val_l0=xva, core_rms=np.array(rms, dtype=np.float32))
        print(f"[cache] Saved {p_q_ns}", flush=True)

    if not p_p_ns.exists():
        with gpu_lock():
            m, t = mlx_load(MODEL_PATHS["phi4"])
            xtr, rms = _mean_l0_list(m, t, tr_en_ns)
            xva, _ = _mean_l0_list(m, t, va_en_ns)
            del m, t
            mx.clear_cache()
        np.savez(str(p_p_ns), X_train_l0=xtr, X_val_l0=xva, core_rms=np.array(rms, dtype=np.float32))
        print(f"[cache] Saved {p_p_ns}", flush=True)

    if not p_l.exists():
        with gpu_lock():
            m, t = mlx_load(MODEL_PATHS["llama31"])
            xtr_raw, rms_raw = _mean_l0_list(m, t, cal_es["train_sentences"])
            xva_raw, _ = _mean_l0_list(m, t, cal_es["val_sentences"])
            xtr_ns, rms_ns = _mean_l0_list(m, t, tr_es_ns)
            xva_ns, _ = _mean_l0_list(m, t, va_es_ns)
            del m, t
            mx.clear_cache()
        np.savez(
            str(p_l),
            X_train_raw=xtr_raw, X_val_raw=xva_raw, core_rms_raw=np.array(rms_raw, dtype=np.float32),
            X_train_ns=xtr_ns, X_val_ns=xva_ns, core_rms_ns=np.array(rms_ns, dtype=np.float32),
        )
        print(f"[cache] Saved {p_l}", flush=True)

    return dict(np.load(str(p_l))), dict(np.load(str(p_q_ns))), dict(np.load(str(p_p_ns)))


def _is_cognate_or_proper_answer(item: dict[str, Any]) -> bool:
    """True if gold answer is a proper noun, number, or likely EN/ES cognate."""
    ans = item["answer"].strip()
    if any(c.isdigit() for c in ans):
        return True
    # Capitalized proper noun (excluding single leading capitalized common word if question starts with it)
    words = re.findall(r"[A-Za-z]+", ans)
    if any(w[0].isupper() for w in words):
        return True
    return False


def bilingual_credit_pass(arms_results: dict[str, Any], test_data: dict[str, Any]) -> None:
    """Translate any Spanish/non-English predictions back to English via Qwen3-4B for fair scoring."""
    qa_items = test_data["qa"]
    # Collect all predictions that didn't already get F1=1.0
    to_translate: list[tuple[str, int, str]] = []
    for arm_name, res in arms_results.items():
        for i, log in enumerate(res["qa_logs"]):
            if log["f1"] < 0.99 and log["pred"].strip():
                to_translate.append((arm_name, i, log["pred"]))

    if not to_translate:
        return
    print(f"[bilingual] Checking {len(to_translate)} predictions via Qwen3-4B ES->EN normalization...", flush=True)
    with gpu_lock():
        model, tok = mlx_load(MODEL_PATHS["qwen3"])
        prompts_ids: list[list[int]] = []
        for _, _, pred in to_translate:
            p = tok.apply_chat_template(
                [
                    {
                        "role": "system",
                        "content": "If the text is in Spanish (or another non-English language), translate it literally into English. If it is already in English, repeat it verbatim. Output ONLY the English text.",
                    },
                    {"role": "user", "content": pred},
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
            prompts_ids.append(tok.encode(p, add_special_tokens=False))
        tr_out: list[str] = []
        bs = 48
        for s in range(0, len(prompts_ids), bs):
            resp = batch_generate(model, tok, prompts=prompts_ids[s : s + bs], max_tokens=32, verbose=False)
            tr_out.extend(t.strip().splitlines()[0].strip() if t.strip() else "" for t in resp.texts)
        del model, tok
        mx.clear_cache()

    # Compute bilingual-credited F1 = max(raw_en_f1, translated_en_f1)
    by_arm_bi: dict[str, list[float]] = {k: list(v["raw_qa_f1s"]) for k, v in arms_results.items()}
    for (arm_name, i, _), en_pred in zip(to_translate, tr_out):
        f1_bi = max(by_arm_bi[arm_name][i], best_f1(en_pred, qa_items[i]["all_answers"]))
        by_arm_bi[arm_name][i] = round(f1_bi, 4)
        arms_results[arm_name]["qa_logs"][i]["pred_en_norm"] = en_pred
        arms_results[arm_name]["qa_logs"][i]["f1_bilingual"] = round(f1_bi, 4)

    for arm_name, vals in by_arm_bi.items():
        arms_results[arm_name]["qa_f1_bilingual"] = bootstrap_ci(vals)
        arms_results[arm_name]["raw_qa_f1s_bilingual"] = vals


def main() -> None:
    parser = argparse.ArgumentParser(description="Exploratory Exp A2: Full-Rank H3 Cross-Lingual @ M=5000")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    t0 = time.perf_counter()
    cal_en = json.loads((DATA_DIR / "calibration_en.json").read_text())
    test_data = json.loads((DATA_DIR / "test_set.json").read_text())
    base_eval = json.loads((RESULTS_DIR / "stranger_eval.json").read_text())

    cal_es = ensure_5k_spanish()
    c_l_es, c_q_ns, c_p_ns = ensure_5k_es_caches(cal_en, cal_es)

    c_qwen = dict(np.load(str(CACHE_DIR / "qwen3_en.npz")))
    c_phi = dict(np.load(str(CACHE_DIR / "phi4_en.npz")))
    c_llama = dict(np.load(str(CACHE_DIR / "llama31_en.npz")))

    rms_q, rms_p, rms_l = float(c_qwen["core_rms"]), float(c_phi["core_rms"]), float(c_llama["core_rms"])
    rms_l_es = float(c_l_es["core_rms_raw"])

    Xq_tr, Xq_val = c_qwen["X_train_l0"] / rms_q, c_qwen["X_val_l0"] / rms_q
    Xp_tr, Xp_val = c_phi["X_train_l0"] / rms_p, c_phi["X_val_l0"] / rms_p
    Xl_es_tr, Xl_es_val = c_l_es["X_train_raw"] / rms_l_es, c_l_es["X_val_raw"] / rms_l_es

    print("=" * 84)
    print("EXPLORATORY EXP A2 · FULL-RANK CROSS-LINGUAL STRANGER HUB (M = 5,000 EN <-> ES)")
    print("=" * 84)

    # 1) H3_5k_raw: Frozen EN Hub ({Qwen3, Phi-4}) <-> ES Llama-3.1
    hub_raw = fit_spectral_hub(Xq_tr, Xp_tr, Xq_val, Xp_val)
    ad_q_raw = fit_model_to_frozen_hub(Xq_tr, Xq_val, hub_raw)
    ad_l_es_raw = fit_model_to_frozen_hub(Xl_es_tr, Xl_es_val, hub_raw)
    map_raw = compose_hub_map(ad_q_raw, ad_l_es_raw)
    geo_raw = measure_geometry_retrieval(c_qwen["X_val_l0"], c_llama["X_val_l0"], rms_q, rms_l, map_raw)
    print(f"  H3_5k_raw          | EN-val ret@1={geo_raw['val_ret_at_1']*100:5.1f}% | cos={geo_raw['val_sent_cos']:.3f}", flush=True)

    # 2) H3_5k_nostop: Stopword-stripped EN Hub <-> Stopword-stripped ES Llama-3.1
    rq_ns, rp_ns, rl_ns = float(c_q_ns["core_rms"]), float(c_p_ns["core_rms"]), float(c_l_es["core_rms_ns"])
    hub_ns = fit_spectral_hub(
        c_q_ns["X_train_l0"] / rq_ns, c_p_ns["X_train_l0"] / rp_ns,
        c_q_ns["X_val_l0"] / rq_ns, c_p_ns["X_val_l0"] / rp_ns,
    )
    ad_q_ns = fit_model_to_frozen_hub(c_q_ns["X_train_l0"] / rq_ns, c_q_ns["X_val_l0"] / rq_ns, hub_ns)
    ad_l_ns = fit_model_to_frozen_hub(c_l_es["X_train_ns"] / rl_ns, c_l_es["X_val_ns"] / rl_ns, hub_ns)
    map_ns = compose_hub_map(ad_q_ns, ad_l_ns)
    geo_ns = measure_geometry_retrieval(c_qwen["X_val_l0"], c_llama["X_val_l0"], rms_q, rms_l, map_ns)
    print(f"  H3_5k_nostop       | EN-val ret@1={geo_ns['val_ret_at_1']*100:5.1f}% | cos={geo_ns['val_sent_cos']:.3f}", flush=True)

    # 3) H3_5k_perm_control: Randomly permute ES sentences across rows (destroys EN<->ES semantic pairing!)
    rng_perm = np.random.default_rng(2026)
    perm_idx = rng_perm.permutation(len(Xl_es_tr))
    ad_l_perm = fit_model_to_frozen_hub(Xl_es_tr[perm_idx], Xl_es_val, hub_raw)
    map_perm = compose_hub_map(ad_q_raw, ad_l_perm)
    geo_perm = measure_geometry_retrieval(c_qwen["X_val_l0"], c_llama["X_val_l0"], rms_q, rms_l, map_perm)
    print(f"  H3_5k_perm_control | EN-val ret@1={geo_perm['val_ret_at_1']*100:5.1f}% | cos={geo_perm['val_sent_cos']:.3f}", flush=True)

    limit_qa = args.limit if args.limit else len(test_data["qa"])
    limit_rec = min(args.limit, len(test_data["recon"])) if args.limit else len(test_data["recon"])

    # Confirm digit-chunking hypothesis on ALL 27 numeric items (Phi4 <-> Hub <-> Llama31 vs Qwen3 -> Llama31)
    num_idx = [i for i, x in enumerate(test_data["qa"][:limit_qa]) if any(c.isdigit() for c in x["answer"])]

    def _exact_digit(pred: str, golds: list[str]) -> float:
        p_nums = set(re.findall(r"\d+(?:[.,]\d+)?", pred))
        for g in golds:
            g_nums = set(re.findall(r"\d+(?:[.,]\d+)?", g))
            if g_nums and g_nums.issubset(p_nums):
                return 1.0
        return 0.0

    Xl_en_tr, Xl_en_val = c_llama["X_train_l0"] / rms_l, c_llama["X_val_l0"] / rms_l
    ad_p_en = fit_model_to_frozen_hub(Xp_tr, Xp_val, hub_raw)
    ad_l_en = fit_model_to_frozen_hub(Xl_en_tr, Xl_en_val, hub_raw)
    map_p2l_en = compose_hub_map(ad_p_en, ad_l_en)
    map_l2p_en = compose_hub_map(ad_l_en, ad_p_en)

    from experiments.stranger.run_stranger_eval import _slice_seq, apply_map_to_sequence, generate_receiver

    numeric_confirm: dict[str, Any] = {"n_numeric": len(num_idx)}
    q2l_logs = base_eval["qwen3_to_llama31"]["H1_spectral_M5000"]["qa_logs"]
    numeric_confirm["Qwen3_to_Hub_to_Llama31"] = {
        "exact_hits": int(sum(_exact_digit(q2l_logs[i]["pred"], test_data["qa"][i]["all_answers"]) for i in num_idx)),
        "exact_rate": round(float(np.mean([_exact_digit(q2l_logs[i]["pred"], test_data["qa"][i]["all_answers"]) for i in num_idx])), 4),
    }

    arms = [
        ("H3_5k_raw", map_raw, geo_raw),
        ("H3_5k_nostop", map_ns, geo_ns),
        ("H3_5k_perm_control", map_perm, geo_perm),
    ]
    arm_results: dict[str, Any] = {}
    print(f"\n[Eval] Loading Llama-3.1-8B alone (~16 GB) for N={limit_qa} Q&A + N={limit_rec} Recon + {len(num_idx)} numeric Phi4->Llama31...", flush=True)
    with gpu_lock():
        m_llama, tok_llama = mlx_load(MODEL_PATHS["llama31"])
        for name, mp, geo in arms:
            ta = time.perf_counter()
            res = eval_arm_on_receiver(
                m_llama, tok_llama, test_data, c_qwen, rms_l, mp,
                mode="neuralese", limit_qa=limit_qa, limit_recon=limit_rec, run_sidebars=True,
            )
            res["geometry"] = geo
            arm_results[name] = res
            print(
                f"  {name:20s} | Raw EN F1={res['qa_f1']['mean']*100:5.1f}% [{res['qa_f1']['lo']*100:4.1f},{res['qa_f1']['hi']*100:4.1f}] | "
                f"Cont={res['qa_contains']['mean']*100:5.1f}% | RL={res['recon_rouge_l']['mean']:.3f} ({time.perf_counter()-ta:.0f}s)",
                flush=True,
            )
            print(f"    Oakridge -> {res['sidebars']['oakridge'][:100]!r}", flush=True)
            print(f"    Voyager (RL={res['sidebars']['voyager_rouge_l']:.2f}) -> {res['sidebars']['voyager'][:100]!r}", flush=True)

        p2l_hits, p2l_f1s, p2l_logs = [], [], []
        for i in num_idx:
            item = test_data["qa"][i]
            prompt = f"Answer concisely in English based on the text above in a few words.\nQuestion: {item['question']}"
            seq = _slice_seq(c_phi["test_qa_e"], c_phi["test_qa_off"], i)
            soft = apply_map_to_sequence(seq, rms_p, rms_l, map_p2l_en)
            pred = generate_receiver(m_llama, tok_llama, soft, prompt, max_tokens=24)
            hit = _exact_digit(pred, item["all_answers"])
            p2l_hits.append(hit)
            p2l_f1s.append(best_f1(pred, item["all_answers"]))
            p2l_logs.append({"id": item["id"], "gold": item["answer"], "pred": pred, "exact_digit": hit})
        numeric_confirm["Phi4_to_Hub_to_Llama31"] = {
            "exact_hits": int(sum(p2l_hits)),
            "exact_rate": round(float(np.mean(p2l_hits)), 4),
            "numeric_f1": round(float(np.mean(p2l_f1s)), 4),
            "logs": p2l_logs,
        }
        print(f"  [Numeric N={len(num_idx)}] Phi4->Hub->Llama31: {int(sum(p2l_hits))}/{len(num_idx)} ({np.mean(p2l_hits)*100:.1f}%) exact digits | F1={np.mean(p2l_f1s)*100:.1f}%", flush=True)
        del m_llama, tok_llama
        mx.clear_cache()

    with gpu_lock():
        m_phi, tok_phi = mlx_load(MODEL_PATHS["phi4"])
        l2p_hits, l2p_f1s, l2p_logs = [], [], []
        for i in num_idx:
            item = test_data["qa"][i]
            prompt = f"Answer concisely in English based on the text above in a few words.\nQuestion: {item['question']}"
            seq = _slice_seq(c_llama["test_qa_e"], c_llama["test_qa_off"], i)
            soft = apply_map_to_sequence(seq, rms_l, rms_p, map_l2p_en)
            pred = generate_receiver(m_phi, tok_phi, soft, prompt, max_tokens=24)
            hit = _exact_digit(pred, item["all_answers"])
            l2p_hits.append(hit)
            l2p_f1s.append(best_f1(pred, item["all_answers"]))
            l2p_logs.append({"id": item["id"], "gold": item["answer"], "pred": pred, "exact_digit": hit})
        numeric_confirm["Llama31_to_Hub_to_Phi4"] = {
            "exact_hits": int(sum(l2p_hits)),
            "exact_rate": round(float(np.mean(l2p_hits)), 4),
            "numeric_f1": round(float(np.mean(l2p_f1s)), 4),
            "logs": l2p_logs,
        }
        print(f"  [Numeric N={len(num_idx)}] Llama31->Hub->Phi4: {int(sum(l2p_hits))}/{len(num_idx)} ({np.mean(l2p_hits)*100:.1f}%) exact digits | F1={np.mean(l2p_f1s)*100:.1f}%", flush=True)
        del m_phi, tok_phi
        mx.clear_cache()

    # Bilingual credit pass (handles any Spanish answers cleanly!)
    bilingual_credit_pass(arm_results, test_data)
    for name in arm_results:
        bi = arm_results[name]["qa_f1_bilingual"]
        print(f"  {name:20s} | Bilingual F1={bi['mean']*100:5.1f}% [{bi['lo']*100:4.1f},{bi['hi']*100:4.1f}]", flush=True)

    # Scorecard against Amendment 2 pre-registered thresholds
    blind_f1s = base_eval["qwen3_to_llama31"]["floor_blind"]["raw_qa_f1s"][:limit_qa]
    rand_f1s = base_eval["qwen3_to_llama31"]["floor_random_M0"]["raw_qa_f1s"][:limit_qa]
    perm_f1s = arm_results["H3_5k_perm_control"]["raw_qa_f1s_bilingual"]
    en_ctrl_f1s = base_eval["qwen3_to_llama31"]["H1_spectral_M5000"]["raw_qa_f1s"][:limit_qa]

    floors = [("floor_blind", blind_f1s), ("floor_random_M0", rand_f1s), ("H3_5k_perm_control", perm_f1s)]
    eff_name, eff_f1s = max(floors, key=lambda kv: float(np.mean(kv[1])))

    # Use pre-frozen cognate/non-cognate split (Amendment 2b) and SOLE primary arm H3_5k_raw!
    cog_split = json.loads((DATA_DIR / "h3_cognate_split.json").read_text())
    cog_idx = [i for i in cog_split["cognate_indices"] if i < limit_qa]
    noncog_idx = [i for i in cog_split["noncognate_indices"] if i < limit_qa]

    prim_arm_name = "H3_5k_raw"
    prim_bi = arm_results[prim_arm_name]["raw_qa_f1s_bilingual"]
    nostop_bi = arm_results["H3_5k_nostop"]["raw_qa_f1s_bilingual"]
    lift_all = bootstrap_diff_ci(prim_bi, eff_f1s)
    lift_nostop = bootstrap_diff_ci(nostop_bi, eff_f1s)
    lift_noncog = bootstrap_diff_ci([prim_bi[i] for i in noncog_idx], [eff_f1s[i] for i in noncog_idx]) if noncog_idx else None
    lift_cog = bootstrap_diff_ci([prim_bi[i] for i in cog_idx], [eff_f1s[i] for i in cog_idx]) if cog_idx else None

    if lift_all["diff"] >= 0.15 and lift_all["lo"] > 0 and lift_noncog is not None and lift_noncog["diff"] >= 0.10 and lift_noncog["lo"] > 0:
        verdict = "PASS"
    elif lift_all["diff"] >= 0.07 and lift_all["lo"] > 0:
        verdict = "INCONCLUSIVE"
    else:
        verdict = "FAIL"

    scorecard = {
        "effective_floor": {
            "winner": eff_name,
            "blind_f1": round(float(np.mean(blind_f1s)), 4),
            "random_f1": round(float(np.mean(rand_f1s)), 4),
            "perm_es_f1": round(float(np.mean(perm_f1s)), 4),
        },
        "en_5k_control_f1": round(float(np.mean(en_ctrl_f1s)), 4),
        "primary_h3_arm": prim_arm_name,
        "primary_lift_all_bilingual": lift_all,
        "exploratory_nostop_lift_bilingual": lift_nostop,
        "n_noncognate": len(noncog_idx),
        "lift_noncognate_bilingual": lift_noncog,
        "n_cognate_or_shared": len(cog_idx),
        "lift_cognate_or_shared_bilingual": lift_cog,
        "verdict": verdict,
        "numeric_tokenizer_confirmation": {
            k: {kk: vv for kk, vv in v.items() if kk != "logs"} if isinstance(v, dict) else v
            for k, v in numeric_confirm.items()
        },
    }

    out = RESULTS_DIR / "h3_5k_eval.json"
    payload = {
        "spec": "experiments/stranger/SPEC.md#amendment-2",
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "en_es_word_overlap_rate": cal_es["en_es_word_overlap_rate"],
        "scorecard": scorecard,
        "numeric_confirmation_full": numeric_confirm,
        "arms": arm_results,
    }
    out.write_text(json.dumps(payload, indent=2))
    print("\n" + "=" * 84)
    print("EXPLORATORY H3 @ M=5,000 SCORECARD (Amendment 2)")
    print("=" * 84)
    print(json.dumps(scorecard, indent=2))
    print(f"Saved {out} ({payload['elapsed_s']}s total).")


if __name__ == "__main__":
    main()
