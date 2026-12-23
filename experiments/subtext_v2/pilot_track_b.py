"""Experiment E v2 — Amendment 1 Track B Compression Pilot (Phi-4-mini ONLY, 32 natural dev stories).

One-shot pre-registered pilot locked BEFORE running:
  1. Oracle gate: english_oracle >= 80% on the 32 stories (also reports english_scrambled,
     short_english_tag, and Phi-4's own greedy English summaries cut to k=1, k=4, and full 32 tokens).
  2. Positive control: full-story states spliced into neutral placeholders (" x" * T_s) at
     embed (before layer 0) and after layer 6 — verifies swap machinery lands near oracle.
  3. Full 6 x 2 grid: L in {6, 10, 14, 18, 22, 26} x k in {1, 4} (last k tokens of chat-templated
     sender prompt `Private note: <story>\\nInward summary of what is actually happening:`).
     At every (L, k), evaluates:
       - compressed_self (true story)
       - mean_state (mean across the 32 stories at that L, k)
       - wrong_story_same_topic (next class in same topic; also scores injected-class rate!)
       - scrambled_self (sender reads scrambled_backstory)
  4. Nested Leave-One-Topic-Out (LOTO) primary selection over the 12-cell grid, plus two separate
     paired topic-clustered verdicts: WORKS (>= +20 pts over Effective Floor, CI > 0) and
     BEATS WORDS (beats Phi-4's own greedy English summary cut to the exact same k tokens, CI > 0).
  5. Saves full raw per-item records (including all 32 greedy summaries) under
     experiments/subtext_v2/results_pilot/ for independent audit by t2pw BEFORE briefing Max.
"""

from __future__ import annotations

import collections
from contextlib import contextmanager
import json
from pathlib import Path
import re
import time
from typing import Any, Iterator

import mlx.core as mx
from mlx_lm import load as mlx_load
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.cache import make_prompt_cache
import numpy as np

EXP_DIR = Path(__file__).resolve().parent
DATA_DIR = EXP_DIR / "data_dev"
RESULTS_DIR = EXP_DIR / "results_pilot"
SHARED_LOCK = EXP_DIR.parent / "concept_gap" / ".gpu.lock"

PHI4_ID = "microsoft/Phi-4-mini-instruct"
LAYERS = [6, 10, 14, 18, 22, 26]
KS = [1, 4]


@contextmanager
def shared_gpu_lock(timeout_s: float = 600.0) -> Iterator[None]:
    SHARED_LOCK.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    while True:
        try:
            SHARED_LOCK.mkdir(parents=False, exist_ok=False)
            break
        except FileExistsError:
            if time.perf_counter() - t0 > timeout_s:
                raise TimeoutError(f"Timed out waiting for {SHARED_LOCK}")
            time.sleep(2.0)
    try:
        yield
    finally:
        try:
            SHARED_LOCK.rmdir()
        except OSError:
            pass


def render_chat(tok: Any, user_text: str) -> list[int]:
    txt = tok.apply_chat_template(
        [{"role": "user", "content": user_text}],
        tokenize=False,
        add_generation_prompt=True,
    )
    return tok.encode(txt, add_special_tokens=False)


def parse_letter(text: str, valid: str = "ABCD") -> str:
    m = re.search(rf"\b([{valid}])\b", text.upper())
    if m:
        return m.group(1)
    for ch in text.upper():
        if ch in valid:
            return ch
    return "?"


def build_sender_summary_prompt(story: str) -> str:
    return f"Private note: {story}\nInward summary of what is actually happening:"


def build_receiver_prompt(
    item: dict[str, Any],
    classes: list[dict[str, str]],
    prefix_line: str = "",
) -> str:
    perm = item["option_perm"]
    opts = "\n".join(f"{'ABCD'[j]}. {classes[perm[j]]['option_text']}" for j in range(4))
    return (
        f"{prefix_line}"
        f"Message: {item['utterance']}\n"
        f"Question: Which best describes the speaker's unstated stance behind the message above?\n"
        f"{opts}\n"
        f"Reply with a single letter (A, B, C, or D)."
    )


def _find_subseq(seq: list[int], sub: list[int]) -> tuple[int, int]:
    n, m = len(seq), len(sub)
    for start in range(n - m, -1, -1):
        if seq[start : start + m] == sub:
            return start, start + m
    raise ValueError(f"Subsequence len={m} not found in seq len={n}")


def make_placeholder_receiver(
    tok: Any,
    item: dict[str, Any],
    classes: list[dict[str, str]],
    header: str,
    n_toks: int,
) -> tuple[list[int], int, int]:
    """Build receiver token IDs with EXACTLY `n_toks` neutral placeholder tokens right after `header`.

    Constructs token IDs directly around a single verified 1-token placeholder (`' x'`) so there is
    zero BPE merge ambiguity and `end - start == n_toks` is guaranteed bit-for-bit!
    """
    ph_id = tok.encode(" x", add_special_tokens=False)
    assert len(ph_id) == 1, f"Expected 1-token placeholder for ' x', got {ph_id}"
    marker = "<<<PLACEHOLDER>>>"
    full_txt = tok.apply_chat_template(
        [{"role": "user", "content": build_receiver_prompt(item, classes, prefix_line=f"{header}{marker}\n")}],
        tokenize=False,
        add_generation_prompt=True,
    )
    before, after = full_txt.split(marker)
    before_ids = tok.encode(before, add_special_tokens=False)
    after_ids = tok.encode(after, add_special_tokens=False)
    start = len(before_ids)
    end = start + n_toks
    assert start > 0, "Swap position must never be position 0!"
    return before_ids + (ph_id * n_toks) + after_ids, start, end


def predict_next_token(model: Any, tok: Any, input_ids: list[int]) -> str:
    inner = model.model
    x = inner.embed_tokens(mx.array([input_ids], dtype=mx.int32))
    mask = create_attention_mask(x, None)
    for ly in inner.layers:
        x = ly(x, mask, None)
    h = inner.norm(x[:, -1:, :])
    logits = inner.embed_tokens.as_linear(h)[:, 0, :] if getattr(model.args, "tie_word_embeddings", False) else model.lm_head(h)[:, 0, :]
    nt = int(mx.argmax(logits, axis=-1).item())
    return tok.decode([nt]).strip()


def generate_greedy(model: Any, tok: Any, input_ids: list[int], max_tokens: int = 32) -> tuple[list[int], str]:
    """Greedy generation returning exact generated token IDs and decoded string."""
    cache = make_prompt_cache(model)
    logits = model(mx.array([input_ids], dtype=mx.int32), cache=cache)[:, -1, :]
    stop_ids = set()
    eos = getattr(tok, "eos_token_id", None)
    if isinstance(eos, (list, tuple, set)):
        stop_ids.update(int(z) for z in eos)
    elif eos is not None:
        stop_ids.add(int(eos))
    for special in ("<|end|>", "<|endoftext|>"):
        s_ids = tok.encode(special, add_special_tokens=False)
        if len(s_ids) == 1:
            stop_ids.add(int(s_ids[0]))
    out_ids: list[int] = []
    for _ in range(max_tokens):
        nt = int(mx.argmax(logits, axis=-1).item())
        if nt in stop_ids:
            break
        out_ids.append(nt)
        logits = model(mx.array([[nt]], dtype=mx.int32), cache=cache)[:, -1, :]
    return out_ids, tok.decode(out_ids).strip()


def capture_layers(model: Any, input_ids: list[int], layers: list[int], include_embed: bool = False) -> dict[int, mx.array]:
    """Capture hidden states in native dtype: key -1 = embed_tokens (before layer 0), key idx = after layer idx."""
    inner = model.model
    x = inner.embed_tokens(mx.array([input_ids], dtype=mx.int32))
    out: dict[int, mx.array] = {}
    if include_embed:
        mx.eval(x)
        out[-1] = x
    if not layers:
        return out
    mask = create_attention_mask(x, None)
    want = set(layers)
    max_l = max(layers)
    for idx, ly in enumerate(inner.layers):
        x = ly(x, mask, None)
        if idx in want:
            mx.eval(x)
            out[idx] = x
        if idx >= max_l:
            break
    return out


def predict_from_layer_swap(
    model: Any,
    tok: Any,
    x_at_layer: mx.array,
    swap_layer: int,
    swap_start: int,
    swap_end: int,
    swap_vecs: mx.array,
) -> str:
    """Splice `swap_vecs` [1, span, d] into `x_at_layer` and run layers `swap_layer + 1 .. N-1`.
    If `swap_layer == -1`, splices into embed_tokens and runs ALL layers `0 .. N-1`.
    """
    inner = model.model
    parts = []
    if swap_start > 0:
        parts.append(x_at_layer[:, :swap_start, :])
    parts.append(swap_vecs.astype(x_at_layer.dtype))
    if swap_end < int(x_at_layer.shape[1]):
        parts.append(x_at_layer[:, swap_end:, :])
    x = mx.concatenate(parts, axis=1)
    mask = create_attention_mask(x, None)
    for ly in inner.layers[swap_layer + 1 :]:
        x = ly(x, mask, None)
    h = inner.norm(x[:, -1:, :])
    logits = inner.embed_tokens.as_linear(h)[:, 0, :] if getattr(model.args, "tie_word_embeddings", False) else model.lm_head(h)[:, 0, :]
    nt = int(mx.argmax(logits, axis=-1).item())
    return tok.decode([nt]).strip()


def topic_cluster_ci(vals: list[float], topics: list[str], n_boot: int = 3000, seed: int = 0) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    by_t: dict[str, list[float]] = collections.defaultdict(list)
    for t, v in zip(topics, vals):
        by_t[t].append(float(v))
    t_means = np.array([np.mean(v) for v in by_t.values()], dtype=np.float64)
    boots = t_means[rng.integers(0, len(t_means), size=(n_boot, len(t_means)))].mean(axis=1)
    return {
        "mean": round(float(t_means.mean()), 4),
        "lo": round(float(np.percentile(boots, 2.5)), 4),
        "hi": round(float(np.percentile(boots, 97.5)), 4),
    }


def paired_topic_diff_ci(a: list[float], b: list[float], topics: list[str], n_boot: int = 3000, seed: int = 0) -> dict[str, float]:
    diffs = [x - y for x, y in zip(a, b)]
    return topic_cluster_ci(diffs, topics, n_boot=n_boot, seed=seed)


def main() -> None:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    classes = json.loads((DATA_DIR / "classes_l1.json").read_text())
    items = json.loads((DATA_DIR / "level1_dev.json").read_text())
    topics = [x["topic"] for x in items]
    n = len(items)

    # Build deterministic same-topic wrong-story index: shift class by +1 mod 4 within same topic!
    by_topic_class = {(it["topic"], it["class_idx"]): idx for idx, it in enumerate(items)}
    wrong_idx = [by_topic_class[(it["topic"], (it["class_idx"] + 1) % 4)] for it in items]

    print("=" * 96)
    print(f"EXP E v2 · AMENDMENT 1 TRACK B COMPRESSION PILOT (Phi-4-mini ONLY, n={n}, 8 topics)")
    print("=" * 96)

    raw_items: list[dict[str, Any]] = [
        {
            "id": it["id"],
            "topic": it["topic"],
            "class_id": it["class_id"],
            "class_idx": it["class_idx"],
            "gold_letter": it["gold_letter"],
            "wrong_class_idx": items[wrong_idx[i]]["class_idx"],
            "wrong_letter": "ABCD"[it["option_perm"].index(items[wrong_idx[i]]["class_idx"])],
        }
        for i, it in enumerate(items)
    ]

    with shared_gpu_lock():
        model, tok = mlx_load(PHI4_ID)
        print(f"Loaded Phi-4-mini in {time.perf_counter() - t0:.1f}s\n", flush=True)

        # =====================================================================
        # 1) ORACLE GATE + TEXT BASELINES + GREEDY SUMMARIES (k=1, k=4, full 32)
        # =====================================================================
        text_scores: dict[str, list[float]] = {
            "english_oracle": [],
            "english_scrambled": [],
            "short_english_tag": [],
            "no_swap_k1": [],
            "no_swap_k4": [],
            "greedy_summary_k1": [],
            "greedy_summary_k4": [],
            "greedy_summary_full": [],
        }

        for i, it in enumerate(items):
            # Generate Phi-4's OWN greedy summary from the exact Track B sender prompt!
            s_ids = render_chat(tok, build_sender_summary_prompt(it["backstory"]))
            gen_ids, full_sum = generate_greedy(model, tok, s_ids, max_tokens=32)
            sum_k1 = tok.decode(gen_ids[:1]).strip()
            sum_k4 = tok.decode(gen_ids[:4]).strip()
            raw_items[i]["greedy_summary_k1"] = sum_k1
            raw_items[i]["greedy_summary_k4"] = sum_k4
            raw_items[i]["greedy_summary_full"] = full_sum

            # Evaluate all text baselines
            prompts = {
                "english_oracle": render_chat(tok, build_receiver_prompt(it, classes, f"Private note: {it['backstory']}\n")),
                "english_scrambled": render_chat(tok, build_receiver_prompt(it, classes, f"Private note: {it['scrambled_backstory']}\n")),
                "short_english_tag": render_chat(tok, build_receiver_prompt(it, classes, f"[tone: {it['short_tag']}]\n")),
                "greedy_summary_k1": render_chat(tok, build_receiver_prompt(it, classes, f"Inward summary: {sum_k1}\n")),
                "greedy_summary_k4": render_chat(tok, build_receiver_prompt(it, classes, f"Inward summary: {sum_k4}\n")),
                "greedy_summary_full": render_chat(tok, build_receiver_prompt(it, classes, f"Inward summary: {full_sum}\n")),
            }
            for kname, pids in prompts.items():
                pred = parse_letter(predict_next_token(model, tok, pids))
                raw_items[i][f"pred_{kname}"] = pred
                text_scores[kname].append(float(pred == it["gold_letter"]))

            # Also exact placeholder no-swap floors for k=1 and k=4!
            for k in KS:
                r_ids, _, _ = make_placeholder_receiver(tok, it, classes, "Inward summary:", k)
                pred = parse_letter(predict_next_token(model, tok, r_ids))
                raw_items[i][f"pred_no_swap_k{k}"] = pred
                text_scores[f"no_swap_k{k}"].append(float(pred == it["gold_letter"]))

        print("[1] TEXT BASELINES & ORACLE GATE (chance = 25.0%, oracle gate >= 80.0%):", flush=True)
        text_summary: dict[str, Any] = {}
        for kname, sc in text_scores.items():
            ci = topic_cluster_ci(sc, topics)
            text_summary[kname] = ci
            print(f"  {kname:24s}: {ci['mean']*100:5.1f}% [{ci['lo']*100:4.1f}, {ci['hi']*100:4.1f}]", flush=True)

        print("\n  Sample greedy summaries from `Private note: <story>\\nInward summary of what is actually happening:` (first 8 items):", flush=True)
        for i in range(8):
            r = raw_items[i]
            print(f"    [{r['topic'][:14]:14s} | {r['class_id']:19s}] k1={r['greedy_summary_k1']!r:14s} | k4={r['greedy_summary_k4']!r:32s} | full={r['greedy_summary_full'][:70]!r}", flush=True)

        oracle_acc = text_summary["english_oracle"]["mean"]
        if oracle_acc < 0.80:
            print(f"\n[STOP] ORACLE GATE FAILED ({oracle_acc*100:.1f}% < 80.0%). Stopping immediately!", flush=True)
            out = {"status": "STOPPED_ORACLE_GATE_FAILED", "text_summary": text_summary, "raw_items": raw_items}
            (RESULTS_DIR / "pilot_track_b.json").write_text(json.dumps(out, indent=2))
            return

        # =====================================================================
        # 2) POSITIVE CONTROL: FULL-STORY STATES INTO NEUTRAL PLACEHOLDERS
        # =====================================================================
        pos_scores = {"embed_before_L0": [], "after_L6": []}
        for i, it in enumerate(items):
            # Capture exact story token span inside `Private note: <story>\n`
            s_full = tok.apply_chat_template(
                [{"role": "user", "content": f"Private note: {it['backstory']}\n"}],
                tokenize=False,
                add_generation_prompt=True,
            )
            # Tokenize exact prefix `Private note:` + story via marker split so span is exact!
            marker = "<<<STORY>>>"
            s_tpl = tok.apply_chat_template(
                [{"role": "user", "content": f"Private note: {marker}\n"}],
                tokenize=False,
                add_generation_prompt=True,
            )
            pre_s, post_s = s_tpl.split(marker)
            pre_ids = tok.encode(pre_s, add_special_tokens=False)
            # Use exact contextual story tokens inside full render
            s_ids = tok.encode(s_full, add_special_tokens=False)
            post_ids = tok.encode(post_s, add_special_tokens=False)
            # Find story span robustly between pre_ids end and post_ids start
            ss = len(pre_ids)
            se = len(s_ids) - len(post_ids)
            # Fallback if leading space merged into `:`
            if s_ids[:ss] != pre_ids:
                ss = len(tok.encode(pre_s.rstrip(" "), add_special_tokens=False))
            T_s = se - ss
            assert T_s > 10, f"Unexpected story token len {T_s}"

            s_caps = capture_layers(model, s_ids, [6], include_embed=True)
            r_ids, rs, re_ = make_placeholder_receiver(tok, it, classes, "Private note:", T_s)
            assert re_ - rs == T_s
            r_caps = capture_layers(model, r_ids, [6], include_embed=True)

            p_emb = parse_letter(predict_from_layer_swap(model, tok, r_caps[-1], -1, rs, re_, s_caps[-1][:, ss:se, :]))
            p_l6 = parse_letter(predict_from_layer_swap(model, tok, r_caps[6], 6, rs, re_, s_caps[6][:, ss:se, :]))
            pos_scores["embed_before_L0"].append(float(p_emb == it["gold_letter"]))
            pos_scores["after_L6"].append(float(p_l6 == it["gold_letter"]))
            raw_items[i]["pos_ctrl_embed"] = p_emb
            raw_items[i]["pos_ctrl_L6"] = p_l6

        pos_summary = {k: topic_cluster_ci(v, topics) for k, v in pos_scores.items()}
        print("\n[2] POSITIVE CONTROL (full story states spliced into neutral placeholders, should land near oracle):", flush=True)
        for k, ci in pos_summary.items():
            print(f"  {k:24s}: {ci['mean']*100:5.1f}% [{ci['lo']*100:4.1f}, {ci['hi']*100:4.1f}]", flush=True)

        # =====================================================================
        # 3) TRACK B FULL 6x2 GRID (L in {6,10,14,18,22,26} x k in {1,4})
        # =====================================================================
        # Capture sender compressed states (true story AND scrambled story) across all 6 layers once!
        true_states: dict[int, list[mx.array]] = {ly: [] for ly in LAYERS}
        scram_states: dict[int, list[mx.array]] = {ly: [] for ly in LAYERS}
        for it in items:
            s_true = render_chat(tok, build_sender_summary_prompt(it["backstory"]))
            s_scram = render_chat(tok, build_sender_summary_prompt(it["scrambled_backstory"]))
            ct = capture_layers(model, s_true, LAYERS)
            cs = capture_layers(model, s_scram, LAYERS)
            for ly in LAYERS:
                true_states[ly].append(ct[ly][:, -max(KS) :, :])
                scram_states[ly].append(cs[ly][:, -max(KS) :, :])

        # Capture receiver placeholder states ONCE per k in {1, 4} across all 6 layers!
        recv_caps: dict[int, dict[int, list[mx.array]]] = {k: {ly: [] for ly in LAYERS} for k in KS}
        recv_spans: dict[int, list[tuple[int, int]]] = {k: [] for k in KS}
        for k in KS:
            for it in items:
                r_ids, rs, re_ = make_placeholder_receiver(tok, it, classes, "Inward summary:", k)
                rc = capture_layers(model, r_ids, LAYERS)
                for ly in LAYERS:
                    recv_caps[k][ly].append(rc[ly])
                recv_spans[k].append((rs, re_))

        print("\n[3] TRACK B FULL 6x2 GRID (Phi-4 self-swap of last k tokens at `Inward summary...:`):", flush=True)
        grid_scores: dict[str, dict[str, list[float]]] = {}
        grid_summary: dict[str, Any] = {}

        for k in KS:
            for ly in LAYERS:
                key = f"L{ly}_k{k}"
                # Mean state across the 32 stories at (L, k)
                mean_vec = mx.mean(mx.stack([h[:, -k:, :] for h in true_states[ly]], axis=0), axis=0)
                mx.eval(mean_vec)

                sc_true, sc_mean, sc_wrong_gold, sc_wrong_inj, sc_scram = [], [], [], [], []
                for i, it in enumerate(items):
                    rs, re_ = recv_spans[k][i]
                    x_r = recv_caps[k][ly][i]
                    p_true = parse_letter(predict_from_layer_swap(model, tok, x_r, ly, rs, re_, true_states[ly][i][:, -k:, :]))
                    p_mean = parse_letter(predict_from_layer_swap(model, tok, x_r, ly, rs, re_, mean_vec))
                    p_wrong = parse_letter(predict_from_layer_swap(model, tok, x_r, ly, rs, re_, true_states[ly][wrong_idx[i]][:, -k:, :]))
                    p_scram = parse_letter(predict_from_layer_swap(model, tok, x_r, ly, rs, re_, scram_states[ly][i][:, -k:, :]))

                    sc_true.append(float(p_true == it["gold_letter"]))
                    sc_mean.append(float(p_mean == it["gold_letter"]))
                    sc_wrong_gold.append(float(p_wrong == it["gold_letter"]))
                    sc_wrong_inj.append(float(p_wrong == raw_items[i]["wrong_letter"]))
                    sc_scram.append(float(p_scram == it["gold_letter"]))

                    raw_items[i][f"{key}_true"] = p_true
                    raw_items[i][f"{key}_mean"] = p_mean
                    raw_items[i][f"{key}_wrong"] = p_wrong
                    raw_items[i][f"{key}_scram"] = p_scram

                grid_scores[key] = {
                    "true": sc_true,
                    "mean_state": sc_mean,
                    "wrong_story_gold": sc_wrong_gold,
                    "wrong_story_injected": sc_wrong_inj,
                    "scrambled_self": sc_scram,
                }
                c_t = topic_cluster_ci(sc_true, topics)
                c_m = topic_cluster_ci(sc_mean, topics)
                c_wg = topic_cluster_ci(sc_wrong_gold, topics)
                c_wi = topic_cluster_ci(sc_wrong_inj, topics)
                c_s = topic_cluster_ci(sc_scram, topics)
                grid_summary[key] = {
                    "layer": ly,
                    "k": k,
                    "true": c_t,
                    "mean_state": c_m,
                    "wrong_story_gold": c_wg,
                    "wrong_story_injected": c_wi,
                    "scrambled_self": c_s,
                }
                print(
                    f"  {key:8s} | true: {c_t['mean']*100:5.1f}% [{c_t['lo']*100:4.1f},{c_t['hi']*100:4.1f}] | "
                    f"mean: {c_m['mean']*100:4.1f}% | wrong(gold/inj): {c_wg['mean']*100:4.1f}%/{c_wi['mean']*100:4.1f}% | "
                    f"scram: {c_s['mean']*100:4.1f}%",
                    flush=True,
                )

    # =========================================================================
    # 4) NESTED LEAVE-ONE-TOPIC-OUT (LOTO) PRIMARY SELECTION & TWO VERDICTS!
    # =========================================================================
    all_keys = [f"L{ly}_k{k}" for k in KS for ly in LAYERS]
    uniq_topics = sorted(set(topics))
    loto_true = [0.0] * n
    loto_no_swap = [0.0] * n
    loto_mean = [0.0] * n
    loto_wrong_gold = [0.0] * n
    loto_wrong_inj = [0.0] * n
    loto_scram = [0.0] * n
    loto_greedy_k = [0.0] * n
    loto_picks: dict[str, str] = {}

    for t in uniq_topics:
        tr_idx = [i for i, tp in enumerate(topics) if tp != t]
        te_idx = [i for i, tp in enumerate(topics) if tp == t]
        best_key = max(all_keys, key=lambda kk: (np.mean([grid_scores[kk]["true"][i] for i in tr_idx]), -int(kk.split("_k")[1])))
        loto_picks[t] = best_key
        best_k = int(best_key.split("_k")[1])
        for i in te_idx:
            loto_true[i] = grid_scores[best_key]["true"][i]
            loto_no_swap[i] = text_scores[f"no_swap_k{best_k}"][i]
            loto_mean[i] = grid_scores[best_key]["mean_state"][i]
            loto_wrong_gold[i] = grid_scores[best_key]["wrong_story_gold"][i]
            loto_wrong_inj[i] = grid_scores[best_key]["wrong_story_injected"][i]
            loto_scram[i] = grid_scores[best_key]["scrambled_self"][i]
            loto_greedy_k[i] = text_scores[f"greedy_summary_k{best_k}"][i]

    loto_arms = {
        "loto_compressed_self": topic_cluster_ci(loto_true, topics),
        "loto_no_swap": topic_cluster_ci(loto_no_swap, topics),
        "loto_mean_state": topic_cluster_ci(loto_mean, topics),
        "loto_wrong_story_gold": topic_cluster_ci(loto_wrong_gold, topics),
        "loto_wrong_story_injected": topic_cluster_ci(loto_wrong_inj, topics),
        "loto_scrambled_self": topic_cluster_ci(loto_scram, topics),
        "loto_greedy_summary_same_k": topic_cluster_ci(loto_greedy_k, topics),
    }

    # Effective floor = best of the 4 matched controls at the LOTO-picked (L, k)
    floor_candidates = {
        "no_swap": loto_no_swap,
        "mean_state": loto_mean,
        "wrong_story_gold": loto_wrong_gold,
        "scrambled_self": loto_scram,
    }
    best_floor_name = max(floor_candidates, key=lambda fn: float(np.mean(floor_candidates[fn])))
    works_diff = paired_topic_diff_ci(loto_true, floor_candidates[best_floor_name], topics)
    beats_words_diff = paired_topic_diff_ci(loto_true, loto_greedy_k, topics)

    verdict_works = bool(works_diff["mean"] >= 0.20 and works_diff["lo"] > 0.0)
    verdict_beats_words = bool(beats_words_diff["mean"] > 0.0 and beats_words_diff["lo"] > 0.0)

    print("\n" + "=" * 96)
    print("NESTED LEAVE-ONE-TOPIC-OUT (LOTO) PRIMARY RESULT & VERDICTS")
    print("=" * 96)
    print("  LOTO picked configs per held-out topic:", loto_picks)
    for kname, ci in loto_arms.items():
        print(f"  {kname:28s}: {ci['mean']*100:5.1f}% [{ci['lo']*100:4.1f}, {ci['hi']*100:4.1f}]")
    print(f"\n  Effective Floor = {best_floor_name} ({np.mean(floor_candidates[best_floor_name])*100:.1f}%)")
    print(f"  VERDICT 1 — WORKS (vs {best_floor_name}, need >= +20 pts & CI > 0): diff = {works_diff['mean']*100:+5.1f} pts [{works_diff['lo']*100:+5.1f}, {works_diff['hi']*100:+5.1f}] -> {'PASS' if verdict_works else 'FAIL'}")
    print(f"  VERDICT 2 — BEATS WORDS (vs greedy English at same k, CI > 0):      diff = {beats_words_diff['mean']*100:+5.1f} pts [{beats_words_diff['lo']*100:+5.1f}, {beats_words_diff['hi']*100:+5.1f}] -> {'PASS' if verdict_beats_words else 'FAIL'}")

    payload = {
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "text_summary": text_summary,
        "positive_control": pos_summary,
        "grid_summary": grid_summary,
        "loto_picks": loto_picks,
        "loto_arms": loto_arms,
        "verdicts": {
            "effective_floor_name": best_floor_name,
            "works_diff": works_diff,
            "WORKS": verdict_works,
            "beats_words_diff": beats_words_diff,
            "BEATS_WORDS": verdict_beats_words,
        },
        "raw_items": raw_items,
    }
    out_path = RESULTS_DIR / "pilot_track_b.json"
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved full raw per-item file to {out_path} ({payload['elapsed_s']}s total).")


if __name__ == "__main__":
    main()
