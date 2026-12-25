"""Part 2B Stage 0: Same-model Phi-4 -> Phi-4 continuous uncertainty side-channel gate.

Strict rules enforced:
  - Runs Phi-4-mini-instruct ONLY (HF_HUB_OFFLINE=1, shared atomic GPU lock).
  - Smoke mode (--smoke) loads ONLY `train` items (asserts zero val/test item IDs).
  - Every text format AND every soft vector is built strictly from Phi-4's OWN softmax p_A after reading E_1 (B7).
  - Exact <=k token count asserted in prompt context for every item (B2).
  - Temperature T_arm fitted on val ONLY per arm (B4).
  - Primary metric: KL(p_joint || softmax(log_q_B / T_arm)) (lower is better), 97.5% CI (2 tests: k=1, k=4).
  - Headroom rule (B6): on val, full_text_probs must beat best <=k text on KL_temp AND oracle_e1_e2 must beat t1_top1 by >= 15 pts acc; else UNINFORMATIVE.
  - Controls (B5, B9): no_msg, zero_vec, mean_vec (train), wrong_item_vec, random_vec, top1_matched_diff_dist, argmax_mean_vec (train).
  - Raw JSONL saves every (item_id, arm) with full 8 raw log-probs, cluster_id, donor_id.
"""
import argparse
import collections
import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.cache import make_prompt_cache

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common as cm
from build_data import format_text_codes

LAYERS_SWEEP = [0, 6, 10, 16, 22, 26]
K1_TEXT_ARMS = ["t1_top1", "t1_top2_pair"]
K4_TEXT_ARMS = [
    "t4_top4_ranked",
    "t4_full_rank",
    "t4_packed_8",
    "t4_packed_8_rel",
    "t4_pair_8dig",
    "t4_packed_12",
    "t4_top2_pct",
    "t4_top2_pct_nospace",
    "t4_top2_tier",
]
LETTERS = cm.LETTERS

# Exact matched format-description strings (same length class across arms, B7, C6)
FMT_DESC = {
    "no_msg": "Partner message: none provided.\n",
    "t1_top1": "Format: top-1 most likely cause letter.\n",
    "t1_top2_pair": "Format: top-2 most likely cause letters in order.\n",
    "t4_top4_ranked": "Format: top-4 most likely cause letters in order.\n",
    "t4_full_rank": "Format: causes ranked from most to least likely.\n",
    "t4_packed_8": "Format: 8 digits (0-9) for A..H probabilities.\n",
    "t4_packed_8_rel": "Format: 8 digits (0-9, top=9) for A..H ratios.\n",
    "t4_pair_8dig": "Format: top-2 pair plus 8 digits (0-9) for A..H.\n",
    "t4_packed_12": "Format: top-4 as (index 0=A..7=H, 2-digit pct).\n",
    "t4_top2_pct": "Format: top-2 causes with 2-digit percentages.\n",
    "t4_top2_pct_nospace": "Format: top-2 causes + 2-digit pct (e.g. B32D21).\n",
    "t4_top2_tier": "Format: top-2 causes with high/med/low tier.\n",
    "full_text_probs": "Format: probability for each cause A through H.\n",
    "oracle_e1_e2": "Format: partner's full evidence score table A..H.\n",
    "continuous": "Format: partner's continuous uncertainty vector(s).\n",
}


def fmt_scores(ll):
    return ", ".join(f"{LETTERS[i]}:{ll[i]:+.1f}" for i in range(8))


def prompt_agent_a(it):
    return (
        "Bayesian fault diagnosis over causes A, B, C, D, E, F, G, H (uniform prior).\n"
        "Likelihood is proportional to exp(0.8 * score).\n"
        f"Evidence 1 scores: {fmt_scores(it['ll_a'])}\n"
        "Most likely cause letter:"
    )


def prompt_agent_b_text(it, arm, msg):
    base = (
        "Bayesian fault diagnosis over causes A, B, C, D, E, F, G, H (uniform prior).\n"
        "Combine Evidence 2 with Partner message. Likelihood proportional to exp(0.8 * score).\n"
        f"Evidence 2 scores: {fmt_scores(it['ll_b'])}\n"
    )
    if arm == "no_msg":
        return base + FMT_DESC["no_msg"] + "Most likely cause letter:"
    if arm == "oracle_e1_e2":
        return base + FMT_DESC[arm] + f"Partner message:\n{fmt_scores(it['ll_a'])}\nMost likely cause letter:"
    return base + FMT_DESC[arm] + f"Partner message:\n{msg}\nMost likely cause letter:"


def prompt_agent_b_cont(tk, it, k):
    """Exact prefix + k placeholder slots + suffix so spliced tokens sit right after 'Partner message:\\n'."""
    pre_txt = (
        "Bayesian fault diagnosis over causes A, B, C, D, E, F, G, H (uniform prior).\n"
        "Combine Evidence 2 with Partner message. Likelihood proportional to exp(0.8 * score).\n"
        f"Evidence 2 scores: {fmt_scores(it['ll_b'])}\n"
        + FMT_DESC["continuous"]
        + "Partner message:\n"
    )
    post_txt = "\nMost likely cause letter:"
    enc = lambda s: tk._tokenizer(s, add_special_tokens=False)["input_ids"]
    ph = enc(" Entity")
    assert len(ph) == 1
    pre_ids = enc(pre_txt)
    post_ids = enc(post_txt)
    ids = pre_ids + ph * k + post_ids
    start_pos = len(pre_ids)
    return ids, start_pos


def extract_a(model, tk, items, layers, batch=32):
    """Extract Agent A's raw 8 logits over ' A'..' H' AND hidden states at last 4 prompt tokens for each layer."""
    opt_ids = [tk._tokenizer(" " + c, add_special_tokens=False)["input_ids"] for c in LETTERS]
    assert all(len(x) == 1 for x in opt_ids)
    opt_ids = mx.array([x[0] for x in opt_ids])

    texts = [prompt_agent_a(it) for it in items]
    enc = [tk._tokenizer(t, add_special_tokens=False)["input_ids"] for t in texts]
    by_len = collections.defaultdict(list)
    for i, e in enumerate(enc):
        by_len[len(e)].append(i)

    logits_8 = np.zeros((len(items), 8), dtype=np.float32)
    h_last4 = {l: np.zeros((len(items), 4, model.args.hidden_size), dtype=np.float32) for l in layers}
    m = model.model
    max_l = max(layers)
    for ix in by_len.values():
        for k in range(0, len(ix), batch):
            b = ix[k : k + batch]
            h = m.embed_tokens(mx.array([enc[i] for i in b]))
            mask = create_attention_mask(h, None)
            keep = {}
            for li, ly in enumerate(m.layers):
                if li in layers:
                    keep[li] = h[:, -4:].astype(mx.float32)
                h = ly(h, mask, None)
            z = m.norm(h[:, -1:])
            z = (m.embed_tokens.as_linear(z) if model.args.tie_word_embeddings else model.lm_head(z))[:, 0]
            l8 = z[:, opt_ids].astype(mx.float32)
            mx.eval(l8, list(keep.values()))
            logits_8[b] = np.array(l8)
            for l in layers:
                h_last4[l][b] = np.array(keep[l])
    return logits_8, h_last4


def eval_b_text(model, tk, prompts, batch=32):
    opt_ids = mx.array([tk._tokenizer(" " + c, add_special_tokens=False)["input_ids"][0] for c in LETTERS])
    enc = [tk._tokenizer(p, add_special_tokens=False)["input_ids"] for p in prompts]
    by_len = collections.defaultdict(list)
    for i, e in enumerate(enc):
        by_len[len(e)].append(i)
    logits_8 = np.zeros((len(prompts), 8), dtype=np.float32)
    m = model.model
    for ix in by_len.values():
        for k in range(0, len(ix), batch):
            b = ix[k : k + batch]
            h = m.embed_tokens(mx.array([enc[i] for i in b]))
            mask = create_attention_mask(h, None)
            for ly in m.layers:
                h = ly(h, mask, None)
            z = m.norm(h[:, -1:])
            z = (m.embed_tokens.as_linear(z) if model.args.tie_word_embeddings else model.lm_head(z))[:, 0]
            l8 = z[:, opt_ids].astype(mx.float32)
            mx.eval(l8)
            logits_8[b] = np.array(l8)
    return logits_8


def eval_b_splice(model, tk, ids_list, start_pos_list, vecs, layer, batch=32):
    """Splice vecs[i] of shape (k, d) into layer `layer` starting at start_pos_list[i]."""
    opt_ids = mx.array([tk._tokenizer(" " + c, add_special_tokens=False)["input_ids"][0] for c in LETTERS])
    by_key = collections.defaultdict(list)
    for i, (ids, sp) in enumerate(zip(ids_list, start_pos_list)):
        by_key[(len(ids), sp, vecs[i].shape[0])].append(i)
    logits_8 = np.zeros((len(ids_list), 8), dtype=np.float32)
    m = model.model
    for (L, sp, k_len), ix in by_key.items():
        for j in range(0, len(ix), batch):
            b = ix[j : j + batch]
            h = m.embed_tokens(mx.array([ids_list[i] for i in b]))
            mask = create_attention_mask(h, None)
            for li, ly in enumerate(m.layers):
                if li == layer:
                    h[:, sp : sp + k_len] = mx.array(np.stack([vecs[i] for i in b])).astype(h.dtype)
                h = ly(h, mask, None)
            z = m.norm(h[:, -1:])
            z = (m.embed_tokens.as_linear(z) if model.args.tie_word_embeddings else model.lm_head(z))[:, 0]
            l8 = z[:, opt_ids].astype(mx.float32)
            mx.eval(l8)
            logits_8[b] = np.array(l8)
    return logits_8


def make_soft_embed_k1(p_a, emb_8, mean_norm):
    v = (p_a[:, None] * emb_8).sum(axis=0)
    nrm = float(np.linalg.norm(v))
    if nrm > 1e-12:
        v = v * (mean_norm / nrm)
    return v[None, :].astype(np.float32)


def make_soft_embed_k4(p_a, emb_8):
    """Exact fixed definition: top-4 option embeddings scaled by p_j / p_1 (so top-1 has exact unit scale)."""
    order = np.argsort(-p_a, kind="stable")[:4]
    p1 = max(float(p_a[order[0]]), 1e-12)
    out = np.zeros((4, emb_8.shape[1]), dtype=np.float32)
    for j, idx in enumerate(order):
        out[j] = (float(p_a[idx]) / p1) * emb_8[idx]
    return out


def build_donors(target_items, target_pa, train_items, train_pa, seed=0):
    """Build deterministic donor indices into train_items for wrong_item and top1_matched_diff_dist (B5)."""
    rng = np.random.default_rng(seed)
    tr_top1 = np.argmax(train_pa, axis=1)
    by_top1 = {h: np.where(tr_top1 == h)[0] for h in range(8)}
    wrong_idx = []
    matched_idx = []
    for i, pa in enumerate(target_pa):
        wrong_idx.append(int(rng.integers(0, len(train_items))))
        h1 = int(np.argmax(pa))
        cands = by_top1[h1]
        if len(cands) == 0:
            matched_idx.append(int(rng.integers(0, len(train_items))))
        else:
            dists = np.sum(np.abs(train_pa[cands] - pa[None, :]), axis=1)
            matched_idx.append(int(cands[int(np.argmax(dists))]))
    return wrong_idx, matched_idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    t0 = time.time()

    data = json.load(open(HERE / "items_2b.json"))
    if args.smoke:
        # STRICT SMOKE GUARD: load ONLY `train`! Never touch `val` or `test`!
        tr_all = data["train"]
        train_items = tr_all[:40]
        val_items = tr_all[40:64]
        test_items = tr_all[64:88]
        assert all(it["split"] == "train" for it in train_items + val_items + test_items)
        out_dir = HERE / "results_2b_stage0_smoke"
    else:
        train_items = data["train"]
        val_items = data["val"]
        test_items = data["test"]
        out_dir = HERE / "results_2b_stage0"
    out_dir.mkdir(exist_ok=True)
    raw_path = out_dir / "raw.jsonl"
    raw_fh = open(raw_path, "w", buffering=1)  # C2: stream rows immediately to disk!

    def log_rows(items, arm, config, k_budget, layer, logits, donors=None, msgs=None, mtoks=None):
        assert np.isfinite(logits).all(), f"Non-finite logits in arm {arm}"  # D2
        probs = cm.softmax_np(logits, axis=-1)
        for i, it in enumerate(items):
            row = dict(
                item_id=it["item_id"],
                cluster_id=it["cluster_id"],
                split=it["split"] if not args.smoke else ("smoke_" + ("tr" if items is train_items else ("va" if items is val_items else "te"))),
                arm=arm,
                config=config,
                k_budget=k_budget,
                layer=layer,
                h_star=it["h_star"],
                p_joint_8=[round(x, 6) for x in it["p_joint"]],
                runner_up_decisive=it["runner_up_decisive"],
                log_probs_8=[round(float(x), 6) for x in logits[i]],
                probs_8=[round(float(x), 6) for x in probs[i]],
                pred=int(np.argmax(probs[i])),
                raw_text=LETTERS[int(np.argmax(probs[i]))],
                donor_id=donors[i] if donors is not None else None,
                msg_text=msgs[i] if msgs is not None else None,
                msg_tokens=mtoks[i] if mtoks is not None else None,
            )
            raw_fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    def cal_kl(val_logits, val_items, te_logits, te_items):
        p_va = np.stack([it["p_joint"] for it in val_items])
        p_te = np.stack([it["p_joint"] for it in te_items])
        t_opt, kl_va = cm.fit_temperature(val_logits, p_va)
        q_te = cm.softmax_np(te_logits / t_opt, axis=-1)
        kls = cm.kl_rows(p_te, q_te)
        acc = (np.argmax(te_logits, axis=-1) == np.array([it["h_star"] for it in te_items])).astype(float)
        return t_opt, kl_va, kls, acc

    with cm.gpu_lock():
        model, tk = cm.load_local_model(cm.RECIPIENT_MODEL)
        cm.say(t0, "Loaded Phi-4-mini-instruct (Stage 0)")

        # Option embeddings ' A'..' H' for soft_embed_k1 / soft_embed_k4
        opt_toks = [tk._tokenizer(" " + c, add_special_tokens=False)["input_ids"][0] for c in LETTERS]
        emb_8 = np.array(model.model.embed_tokens(mx.array(opt_toks)).astype(mx.float32))
        mean_emb_norm = float(np.mean(np.linalg.norm(emb_8, axis=1)))

        # Step 1: Agent A reads E_1 -> own softmax p_A AND hidden states at last 4 tokens
        la_tr, ha_tr = extract_a(model, tk, train_items, LAYERS_SWEEP)
        la_va, ha_va = extract_a(model, tk, val_items, LAYERS_SWEEP)
        la_te, ha_te = extract_a(model, tk, test_items, LAYERS_SWEEP)
        for la_m, ha_d, tag in [(la_tr, ha_tr, "train"), (la_va, ha_va, "val"), (la_te, ha_te, "test")]:
            assert np.isfinite(la_m).all(), f"Non-finite Agent A logits on {tag}"  # D2
            for l_ in LAYERS_SWEEP:
                assert np.isfinite(ha_d[l_]).all(), f"Non-finite Agent A state L{l_} on {tag}"  # D2
        pa_tr = cm.softmax_np(la_tr, axis=-1)
        pa_va = cm.softmax_np(la_va, axis=-1)
        pa_te = cm.softmax_np(la_te, axis=-1)
        # Log Agent A own logits on val and test so auditor can verify p_A provenance
        log_rows(val_items, "agent_a_e1", "agent_a_e1", 0, None, la_va)
        log_rows(test_items, "agent_a_e1", "agent_a_e1", 0, None, la_te)
        cm.say(t0, "Agent A extracted", f"train={len(train_items)} val={len(val_items)} test={len(test_items)}")

        # Log Agent A own accuracy & KL vs true generative p_A
        pa_true_te = np.stack([it["p_a"] for it in test_items])
        a_acc = float(np.mean(np.argmax(pa_te, 1) == np.argmax(pa_true_te, 1)))
        a_kl = float(np.mean(cm.kl_rows(pa_true_te, pa_te)))
        cm.say(t0, f"Agent A calibration on test: top1_agree={a_acc:.3f} KL(p_true_A||p_A)={a_kl:.4f}")

        # Build ALL text codes strictly from Phi-4's OWN p_A (B7)
        pfx_check = "Partner message:\n"
        bp_len = len(tk._tokenizer(pfx_check, add_special_tokens=False)["input_ids"])

        def make_codes_from_pa(pa_mat):
            cds = []
            for row in pa_mat:
                cd = format_text_codes(row)
                fr = cd["t4_full_rank"]
                while len(tk._tokenizer(pfx_check + fr, add_special_tokens=False)["input_ids"]) - bp_len > 4:
                    fr = fr[:-1]
                cd["t4_full_rank"] = fr
                # Assert exact token budgets in context (B2)
                for kk in K1_TEXT_ARMS:
                    assert len(tk._tokenizer(pfx_check + cd[kk], add_special_tokens=False)["input_ids"]) - bp_len <= 1
                for kk in K4_TEXT_ARMS:
                    assert len(tk._tokenizer(pfx_check + cd[kk], add_special_tokens=False)["input_ids"]) - bp_len <= 4
                cds.append(cd)
            return cds

        cd_va = make_codes_from_pa(pa_va)
        cd_te = make_codes_from_pa(pa_te)

        # Step 2: Evaluate ALL text arms on VAL and TEST (B2, B3, B6)
        text_va, text_te = {}, {}
        for arm in ["no_msg", "oracle_e1_e2", "full_text_probs"] + K1_TEXT_ARMS + K4_TEXT_ARMS:
            p_va = [prompt_agent_b_text(it, arm, "" if arm in ("no_msg", "oracle_e1_e2") else cd[arm]) for it, cd in zip(val_items, cd_va)]
            p_te = [prompt_agent_b_text(it, arm, "" if arm in ("no_msg", "oracle_e1_e2") else cd[arm]) for it, cd in zip(test_items, cd_te)]
            text_va[arm] = eval_b_text(model, tk, p_va)
            text_te[arm] = eval_b_text(model, tk, p_te)
            msgs_te = [("" if arm in ("no_msg", "oracle_e1_e2") else cd[arm]) for cd in cd_te]
            mt_te = [0 if arm in ("no_msg", "oracle_e1_e2") else (len(tk._tokenizer(pfx_check + m, add_special_tokens=False)["input_ids"]) - bp_len) for m in msgs_te]
            kb = 1 if arm in K1_TEXT_ARMS else (4 if arm in K4_TEXT_ARMS else (0 if arm == "no_msg" else 99))
            log_rows(val_items, arm, arm, kb, None, text_va[arm], msgs=[("" if arm in ("no_msg", "oracle_e1_e2") else cd[arm]) for cd in cd_va], mtoks=[0 if arm in ("no_msg", "oracle_e1_e2") else (len(tk._tokenizer(pfx_check + cd[arm], add_special_tokens=False)["input_ids"]) - bp_len) for cd in cd_va])
            log_rows(test_items, arm, arm, kb, None, text_te[arm], msgs=msgs_te, mtoks=mt_te)
        cm.say(t0, "Text arms done")

        # Select best text arm per k on VAL ONLY by temp-calibrated KL (B3, B4)
        p_j_va = np.stack([it["p_joint"] for it in val_items])
        p_j_te = np.stack([it["p_joint"] for it in test_items])
        best_k1_txt = min(K1_TEXT_ARMS, key=lambda a: cm.fit_temperature(text_va[a], p_j_va)[1])
        best_k4_txt = min(K4_TEXT_ARMS, key=lambda a: cm.fit_temperature(text_va[a], p_j_va)[1])
        # Headroom rule (B6) checked on VAL
        _, kl_full_va = cm.fit_temperature(text_va["full_text_probs"], p_j_va)
        _, kl_k1_va = cm.fit_temperature(text_va[best_k1_txt], p_j_va)
        _, kl_k4_va = cm.fit_temperature(text_va[best_k4_txt], p_j_va)
        y_va = np.array([it["h_star"] for it in val_items])
        acc_oracle_va = float(np.mean(np.argmax(text_va["oracle_e1_e2"], 1) == y_va))
        acc_t1_va = float(np.mean(np.argmax(text_va["t1_top1"], 1) == y_va))
        headroom_k1 = (kl_full_va < kl_k1_va) and (acc_oracle_va - acc_t1_va >= 0.15)
        headroom_k4 = (kl_full_va < kl_k4_va) and (acc_oracle_va - acc_t1_va >= 0.15)

        # Step 3: Evaluate continuous arms on VAL ONLY (D1: ZERO test evaluations before winner picked!)
        b_va_k1 = [prompt_agent_b_cont(tk, it, 1) for it in val_items]
        b_te_k1 = [prompt_agent_b_cont(tk, it, 1) for it in test_items]
        b_va_k4 = [prompt_agent_b_cont(tk, it, 4) for it in val_items]
        b_te_k4 = [prompt_agent_b_cont(tk, it, 4) for it in test_items]

        cands_k1_va = {}
        cands_k4_va = {}

        # soft_embed_k1 & soft_embed_k4 at L0 (C8: log ALL val candidate rows; D1: val only!)
        se1_va = [make_soft_embed_k1(p, emb_8, mean_emb_norm) for p in pa_va]
        cands_k1_va[("soft_embed_k1", 0)] = eval_b_splice(model, tk, [x[0] for x in b_va_k1], [x[1] for x in b_va_k1], se1_va, 0)
        log_rows(val_items, "cand_k1_soft_embed_k1_L0", "soft_embed_k1_L0", 1, 0, cands_k1_va[("soft_embed_k1", 0)])

        se4_va = [make_soft_embed_k4(p, emb_8) for p in pa_va]
        cands_k4_va[("soft_embed_k4", 0)] = eval_b_splice(model, tk, [x[0] for x in b_va_k4], [x[1] for x in b_va_k4], se4_va, 0)
        log_rows(val_items, "cand_k4_soft_embed_k4_L0", "soft_embed_k4_L0", 4, 0, cands_k4_va[("soft_embed_k4", 0)])

        # hidden_splice_k1 & hidden_splice_k4 across LAYERS_SWEEP (C8: log ALL val candidate rows; D1: val only!)
        for l in LAYERS_SWEEP:
            v1_va = [ha_va[l][i, -1:] for i in range(len(val_items))]
            cands_k1_va[("hidden_splice_k1", l)] = eval_b_splice(model, tk, [x[0] for x in b_va_k1], [x[1] for x in b_va_k1], v1_va, l)
            log_rows(val_items, f"cand_k1_hidden_splice_k1_L{l}", f"hidden_splice_k1_L{l}", 1, l, cands_k1_va[("hidden_splice_k1", l)])

            v4_va = [ha_va[l][i] for i in range(len(val_items))]
            cands_k4_va[("hidden_splice_k4", l)] = eval_b_splice(model, tk, [x[0] for x in b_va_k4], [x[1] for x in b_va_k4], v4_va, l)
            log_rows(val_items, f"cand_k4_hidden_splice_k4_L{l}", f"hidden_splice_k4_L{l}", 4, l, cands_k4_va[("hidden_splice_k4", l)])

        # C7: Descriptive arm — best text format built from TRUE generative p_a (not Phi-4 own softmax)
        true_pa_text = {}
        for kb, best_arm in [(1, best_k1_txt), (4, best_k4_txt)]:
            p_va_tr = [prompt_agent_b_text(it, best_arm, it["oracle_codes"][best_arm]) for it in val_items]
            p_te_tr = [prompt_agent_b_text(it, best_arm, it["oracle_codes"][best_arm]) for it in test_items]
            lv_tr = eval_b_text(model, tk, p_va_tr)
            lt_tr = eval_b_text(model, tk, p_te_tr)
            log_rows(val_items, f"desc_true_pa_k{kb}_{best_arm}", f"true_pa_{best_arm}", kb, None, lv_tr, msgs=[it["oracle_codes"][best_arm] for it in val_items])
            log_rows(test_items, f"desc_true_pa_k{kb}_{best_arm}", f"true_pa_{best_arm}", kb, None, lt_tr, msgs=[it["oracle_codes"][best_arm] for it in test_items])
            t_opt, kl_v, kls_t, acc_t = cal_kl(lv_tr, val_items, lt_tr, test_items)
            true_pa_text[f"k{kb}"] = dict(
                arm=best_arm,
                temp=round(t_opt, 4),
                val_kl=round(kl_v, 5),
                test_kl=cm.boot_ci(kls_t, np.array([it["cluster_id"] for it in test_items]), ci=0.975),
                test_acc=cm.boot_ci(acc_t, np.array([it["cluster_id"] for it in test_items]), ci=0.975),
            )

        win_k1 = min(cands_k1_va, key=lambda k: cm.fit_temperature(cands_k1_va[k], p_j_va)[1])
        win_k4 = min(cands_k4_va, key=lambda k: cm.fit_temperature(cands_k4_va[k], p_j_va)[1])
        cm.say(t0, "Winners on val:", "k=1:", win_k1, "k=4:", win_k4)

        # Step 4: Full control suite for BOTH winners on VAL (for temp fit) & TEST (B5, B9)
        wrong_va, match_va = build_donors(val_items, pa_va, train_items, pa_tr, seed=101)
        wrong_te, match_te = build_donors(test_items, pa_te, train_items, pa_tr, seed=202)
        tr_top1 = np.argmax(pa_tr, axis=1)

        def build_vec_fn(win, pa_mat, ha_dict):
            kind, lay = win
            if kind == "soft_embed_k1":
                return [make_soft_embed_k1(p, emb_8, mean_emb_norm) for p in pa_mat], lay
            if kind == "soft_embed_k4":
                return [make_soft_embed_k4(p, emb_8) for p in pa_mat], lay
            if kind == "hidden_splice_k1":
                return [ha_dict[lay][i, -1:] for i in range(len(pa_mat))], lay
            return [ha_dict[lay][i] for i in range(len(pa_mat))], lay

        summary = dict(
            agent_a_calib=dict(top1_agree=a_acc, kl_to_true_a=a_kl),
            val_headroom=dict(
                kl_full_va=kl_full_va,
                kl_best_k1_va=kl_k1_va,
                kl_best_k4_va=kl_k4_va,
                acc_oracle_va=acc_oracle_va,
                acc_t1_va=acc_t1_va,
                headroom_k1=bool(headroom_k1),
                headroom_k4=bool(headroom_k4),
            ),
            best_text_on_val=dict(k1=best_k1_txt, k4=best_k4_txt),
            val_cont_candidates={
                "k1": {f"{k[0]}_L{k[1]}": round(cm.fit_temperature(v, p_j_va)[1], 5) for k, v in cands_k1_va.items()},
                "k4": {f"{k[0]}_L{k[1]}": round(cm.fit_temperature(v, p_j_va)[1], 5) for k, v in cands_k4_va.items()},
            },
            text_results={},
            k_tests={},
        )
        cl_te = np.array([it["cluster_id"] for it in test_items])
        y_te = np.array([it["h_star"] for it in test_items])
        ru_mask = np.array([it["runner_up_decisive"] for it in test_items], dtype=bool)

        for arm in ["no_msg", "oracle_e1_e2", "full_text_probs"] + K1_TEXT_ARMS + K4_TEXT_ARMS:
            t_opt, kl_va, kls, acc = cal_kl(text_va[arm], val_items, text_te[arm], test_items)
            summary["text_results"][arm] = dict(
                temp=round(t_opt, 4),
                val_kl=round(kl_va, 5),
                test_kl=cm.boot_ci(kls, cl_te, ci=0.975),
                test_acc=cm.boot_ci(acc, cl_te, ci=0.975),
                ru_acc=round(float(acc[ru_mask].mean()), 4) if ru_mask.any() else None,
            )

        any_pass = False
        for k_val, win, b_va, b_te, best_txt in [
            (1, win_k1, b_va_k1, b_te_k1, best_k1_txt),
            (4, win_k4, b_va_k4, b_te_k4, best_k4_txt),
        ]:
            v_tr, lay = build_vec_fn(win, pa_tr, ha_tr)
            v_va, _ = build_vec_fn(win, pa_va, ha_va)
            v_te, _ = build_vec_fn(win, pa_te, ha_te)
            v_tr_arr = np.stack(v_tr)
            mean_v = v_tr_arr.mean(0).astype(np.float32)
            mean_norm = float(np.mean(np.linalg.norm(v_tr_arr, axis=-1)))
            rng = np.random.default_rng(700 + k_val)
            arg_means = {}
            for h in range(8):
                idx_h = np.where(tr_top1 == h)[0]
                arg_means[h] = (v_tr_arr[idx_h].mean(0) if len(idx_h) else mean_v).astype(np.float32)

            def make_ctrls(vec_list, pa_mat, wrong_ix, match_ix, rnd_seed):
                rr = np.random.default_rng(rnd_seed)
                rnd_list = []
                for _ in range(len(vec_list)):
                    g = rr.normal(size=mean_v.shape).astype(np.float32)
                    g *= mean_norm / np.maximum(np.linalg.norm(g, axis=-1, keepdims=True), 1e-12)
                    rnd_list.append(g)
                return {
                    "cont": (vec_list, None),
                    "zero_vec": ([np.zeros_like(mean_v) for _ in vec_list], None),
                    "mean_vec": ([mean_v for _ in vec_list], None),
                    "wrong_item_vec": ([v_tr[j] for j in wrong_ix], [train_items[j]["item_id"] for j in wrong_ix]),
                    "random_vec": (rnd_list, None),
                    "top1_matched_diff_dist": ([v_tr[j] for j in match_ix], [train_items[j]["item_id"] for j in match_ix]),
                    "argmax_mean_vec": ([arg_means[int(np.argmax(p))] for p in pa_mat], None),
                }

            c_va = make_ctrls(v_va, pa_va, wrong_va, match_va, 800 + k_val)
            c_te = make_ctrls(v_te, pa_te, wrong_te, match_te, 900 + k_val)
            ctrl_res = {}
            kls_by = {}
            acc_by = {}
            for cname in c_te:
                lv = eval_b_splice(model, tk, [x[0] for x in b_va], [x[1] for x in b_va], c_va[cname][0], lay)
                lt = eval_b_splice(model, tk, [x[0] for x in b_te], [x[1] for x in b_te], c_te[cname][0], lay)
                t_opt, kl_v, kls, acc = cal_kl(lv, val_items, lt, test_items)
                kls_by[cname] = kls
                acc_by[cname] = acc
                ctrl_res[cname] = dict(
                    temp=round(t_opt, 4),
                    val_kl=round(kl_v, 5),
                    test_kl=cm.boot_ci(kls, cl_te, ci=0.975),
                    test_acc=cm.boot_ci(acc, cl_te, ci=0.975),
                    ru_acc=round(float(acc[ru_mask].mean()), 4) if ru_mask.any() else None,
                )
                log_rows(val_items, f"k{k_val}_{cname}", f"{win[0]}_L{lay}", k_val, lay, lv, donors=c_va[cname][1])
                log_rows(test_items, f"k{k_val}_{cname}", f"{win[0]}_L{lay}", k_val, lay, lt, donors=c_te[cname][1])

            # Paired comparisons against best_txt AND all controls (97.5% CI, Bonferroni for k=1, k=4)
            _, _, kls_txt, acc_txt = cal_kl(text_va[best_txt], val_items, text_te[best_txt], test_items)
            _, _, kls_no, _ = cal_kl(text_va["no_msg"], val_items, text_te["no_msg"], test_items)
            diffs = dict(
                cont_minus_best_text_kl=cm.boot_ci(kls_by["cont"] - kls_txt, cl_te, ci=0.975),
                cont_minus_best_text_acc=cm.boot_ci(acc_by["cont"] - acc_txt, cl_te, ci=0.975),
                cont_minus_no_msg_kl=cm.boot_ci(kls_by["cont"] - kls_no, cl_te, ci=0.975),
                cont_minus_zero_kl=cm.boot_ci(kls_by["cont"] - kls_by["zero_vec"], cl_te, ci=0.975),
                cont_minus_mean_kl=cm.boot_ci(kls_by["cont"] - kls_by["mean_vec"], cl_te, ci=0.975),
                cont_minus_wrong_kl=cm.boot_ci(kls_by["cont"] - kls_by["wrong_item_vec"], cl_te, ci=0.975),
                cont_minus_random_kl=cm.boot_ci(kls_by["cont"] - kls_by["random_vec"], cl_te, ci=0.975),
                cont_minus_top1_matched_kl=cm.boot_ci(kls_by["cont"] - kls_by["top1_matched_diff_dist"], cl_te, ci=0.975),
                cont_minus_argmax_mean_kl=cm.boot_ci(kls_by["cont"] - kls_by["argmax_mean_vec"], cl_te, ci=0.975),
            )
            hr = headroom_k1 if k_val == 1 else headroom_k4
            if not hr:
                verdict = "UNINFORMATIVE"
            else:
                beats_txt = (diffs["cont_minus_best_text_kl"][2] < 0.0) and (float(acc_by["cont"].mean()) >= float(acc_txt.mean()))
                beats_ctrls = all(
                    diffs[k][2] < 0.0
                    for k in [
                        "cont_minus_no_msg_kl",
                        "cont_minus_zero_kl",
                        "cont_minus_mean_kl",
                        "cont_minus_wrong_kl",
                        "cont_minus_random_kl",
                        "cont_minus_top1_matched_kl",
                        "cont_minus_argmax_mean_kl",
                    ]
                )
                verdict = "PASS" if (beats_txt and beats_ctrls) else "FAIL"
            if verdict == "PASS":
                any_pass = True
            summary["k_tests"][f"k{k_val}"] = dict(
                winner=f"{win[0]}_L{lay}",
                best_text_arm=best_txt,
                controls=ctrl_res,
                paired_diffs_975=diffs,
                verdict=verdict,
            )
            cm.say(t0, f"k={k_val} verdict={verdict} winner={win} vs {best_txt}", diffs["cont_minus_best_text_kl"])

        summary["descriptive_true_pa_best_text"] = true_pa_text
        summary["wall_seconds"] = round(time.time() - t0, 2)
        summary["peak_rss_gb"] = cm.peak_rss_gb()
        summary["mlx_peak_gb"] = cm.mlx_peak_gb()
        summary["STAGE0_OVERALL"] = "PASS" if any_pass else (
            "UNINFORMATIVE"
            if (not headroom_k1 and not headroom_k4)
            else "FAIL"
        )
        raw_fh.flush()
        json.dump(summary, open(out_dir / "summary.json", "w"), indent=2)
        cm.say(t0, "Saved Stage 0 results to", out_dir, "OVERALL:", summary["STAGE0_OVERALL"], "peak_rss_gb:", summary["peak_rss_gb"], "mlx_peak_gb:", summary["mlx_peak_gb"])
    raw_fh.close()


if __name__ == "__main__":
    main()
