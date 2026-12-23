"""Stage 0 Gate (Phi-4-mini ONLY): Does Phi-4's OWN deep state at an identical utterance U
carry unstated tone (Level 1) or minimal-pair causal reason (Level 2)?

Runs BEFORE any Qwen3 or cross-model map fitting!
Respects shared GPU lock: experiments/concept_gap/.gpu.lock.
Verifies exact token-ID equality of U across all conditions (no closing-quote BPE merge bug!).
"""

from __future__ import annotations

import argparse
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
from transformers import AutoTokenizer

EXP_DIR = Path(__file__).resolve().parent
DATA_DIR = EXP_DIR / "data"
RESULTS_DIR = EXP_DIR / "results_stage0"
SHARED_LOCK = EXP_DIR.parent / "concept_gap" / ".gpu.lock"

PHI4_ID = "microsoft/Phi-4-mini-instruct"
QWEN3_ID = "Qwen/Qwen3-4B-Instruct-2507"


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


def _find_subseq(seq: list[int], sub: list[int]) -> tuple[int, int]:
    """Find the LAST exact occurrence of `sub` inside `seq`, returning (start, end)."""
    n, m = len(seq), len(sub)
    for start in range(n - m, -1, -1):
        if seq[start : start + m] == sub:
            return start, start + m
    raise ValueError(f"Subsequence len={m} not found in seq len={n}")


def build_sender_prompt(backstory: str, utterance: str) -> str:
    return f"Private note: {backstory}\nMessage: {utterance}\n"


def build_receiver_l1_prompt(utterance: str, classes: list[dict[str, str]], perm: list[int], extra_prefix: str = "") -> str:
    opts = "\n".join(f"{'ABCDEF'[j]}. {classes[perm[j]]['option_text']}" for j in range(len(perm)))
    body = (
        f"{extra_prefix}Message: {utterance}\n"
        f"Question: Which best describes the speaker's unstated tone and intent behind the message above?\n"
        f"{opts}\n"
        f"Reply with a single letter (A, B, C, D, E, or F)."
    )
    return body


def build_receiver_l2_prompt(item: dict[str, Any], extra_prefix: str = "") -> str:
    perm = item["option_perm"]
    opts = "\n".join(f"{'AB'[j]}. {item['options'][perm[j]]}" for j in range(2))
    body = (
        f"{extra_prefix}Message: {item['utterance']}\n"
        f"Question: {item['question']}\n"
        f"{opts}\n"
        f"Reply with a single letter (A or B)."
    )
    return body


def render_chat(tok: Any, user_text: str) -> list[int]:
    txt = tok.apply_chat_template(
        [{"role": "user", "content": user_text}],
        tokenize=False,
        add_generation_prompt=True,
    )
    return tok.encode(txt, add_special_tokens=False)


def locate_utterance_span(tok: Any, full_ids: list[int], utterance: str) -> tuple[int, int]:
    """Locate exact token span of `<utterance>` sitting between `Message: ` and `\\n`."""
    # Tokenize the exact context `Message: <utterance>\n` so leading space BPE matches identically!
    marker_ids = tok.encode(f"Message: {utterance}\n", add_special_tokens=False)
    prefix_ids = tok.encode("Message:", add_special_tokens=False)
    suffix_ids = tok.encode("\n", add_special_tokens=False)
    m_start, m_end = _find_subseq(full_ids, marker_ids)
    # Strip leading `Message:` and trailing `\n`
    u_start = m_start + len(prefix_ids)
    u_end = m_end - len(suffix_ids)
    assert u_start > 0 and u_end > u_start, f"Invalid span ({u_start}, {u_end}) for {utterance!r}"
    return u_start, u_end


def capture_layers(model: Any, input_ids: list[int], layers: list[int]) -> dict[int, np.ndarray]:
    """Run forward pass and capture hidden states AFTER each requested layer index."""
    inner = model.model
    x = inner.embed_tokens(mx.array([input_ids], dtype=mx.int32))
    mask = create_attention_mask(x, None)
    want = set(layers)
    max_l = max(layers)
    out: dict[int, np.ndarray] = {}
    for idx, ly in enumerate(inner.layers):
        x = ly(x, mask, None)
        if idx in want:
            mx.eval(x)
            out[idx] = np.array(x[0].astype(mx.float32))
        if idx >= max_l:
            break
    return out


def predict_next_token(model: Any, tok: Any, input_ids: list[int]) -> str:
    """Fast exact 1-token greedy prediction (cache=None, zero KV allocation)."""
    inner = model.model
    x = inner.embed_tokens(mx.array([input_ids], dtype=mx.int32))
    mask = create_attention_mask(x, None)
    for ly in inner.layers:
        x = ly(x, mask, None)
    h = inner.norm(x[:, -1:, :])
    if getattr(model.args, "tie_word_embeddings", False):
        logits = inner.embed_tokens.as_linear(h)[:, 0, :]
    else:
        logits = model.lm_head(h)[:, 0, :]
    nt = int(mx.argmax(logits, axis=-1).item())
    return tok.decode([nt]).strip()


def predict_from_layer_swap(
    model: Any,
    tok: Any,
    x_after_layer: mx.array,
    swap_layer: int,
    swap_start: int,
    swap_end: int,
    swap_vecs: np.ndarray,
) -> str:
    """Exact continuation from `swap_layer + 1 .. N-1` after splicing `swap_vecs` into `x_after_layer`.

    Mathematically identical to running layers 0..swap_layer, splicing, and running swap_layer+1..N-1
    with cache=None, while skipping layers 0..swap_layer and avoiding KV-cache allocation!
    """
    inner = model.model
    rep = mx.array(swap_vecs[None, :, :], dtype=x_after_layer.dtype)
    parts = []
    if swap_start > 0:
        parts.append(x_after_layer[:, :swap_start, :])
    parts.append(rep)
    if swap_end < int(x_after_layer.shape[1]):
        parts.append(x_after_layer[:, swap_end:, :])
    x = mx.concatenate(parts, axis=1)
    mask = create_attention_mask(x, None)
    for ly in inner.layers[swap_layer + 1 :]:
        x = ly(x, mask, None)
    h = inner.norm(x[:, -1:, :])
    if getattr(model.args, "tie_word_embeddings", False):
        logits = inner.embed_tokens.as_linear(h)[:, 0, :]
    else:
        logits = model.lm_head(h)[:, 0, :]
    nt = int(mx.argmax(logits, axis=-1).item())
    return tok.decode([nt]).strip()


def capture_layers_raw(model: Any, input_ids: list[int], layers: list[int]) -> dict[int, mx.array]:
    """Capture receiver hidden states in native model dtype (for exact continuation)."""
    inner = model.model
    x = inner.embed_tokens(mx.array([input_ids], dtype=mx.int32))
    mask = create_attention_mask(x, None)
    want = set(layers)
    max_l = max(layers)
    out: dict[int, mx.array] = {}
    for idx, ly in enumerate(inner.layers):
        x = ly(x, mask, None)
        if idx in want:
            mx.eval(x)
            out[idx] = x
        if idx >= max_l:
            break
    return out


def generate_with_layer_swap(
    model: Any,
    tok: Any,
    input_ids: list[int],
    swap_layer: int | None,
    swap_start: int,
    swap_end: int,
    swap_vecs: np.ndarray | None,
    max_tokens: int = 4,
) -> str:
    """Run Phi-4 with optional hidden-state replacement at [swap_start:swap_end] after `swap_layer`."""
    inner = model.model
    cache = make_prompt_cache(model)
    x = inner.embed_tokens(mx.array([input_ids], dtype=mx.int32))
    mask = create_attention_mask(x, cache[0])
    dtype = x.dtype

    for idx, (ly, c) in enumerate(zip(inner.layers, cache)):
        x = ly(x, mask, c)
        if swap_layer is not None and idx == swap_layer and swap_vecs is not None:
            rep = mx.array(swap_vecs[None, :, :], dtype=dtype)
            parts = []
            if swap_start > 0:
                parts.append(x[:, :swap_start, :])
            parts.append(rep)
            if swap_end < int(x.shape[1]):
                parts.append(x[:, swap_end:, :])
            x = mx.concatenate(parts, axis=1)

    h = inner.norm(x[:, -1:, :])
    if getattr(model.args, "tie_word_embeddings", False):
        logits = inner.embed_tokens.as_linear(h)[:, 0, :]
    else:
        logits = model.lm_head(h)[:, 0, :]

    stop_ids = set()
    eos = getattr(tok, "eos_token_id", None)
    if isinstance(eos, (list, tuple, set)):
        stop_ids.update(int(z) for z in eos)
    elif eos is not None:
        stop_ids.add(int(eos))
    end_ids = tok.encode("<|end|>", add_special_tokens=False)
    if len(end_ids) == 1:
        stop_ids.add(int(end_ids[0]))

    out_ids: list[int] = []
    for _ in range(max_tokens):
        nt = int(mx.argmax(logits, axis=-1).item())
        if nt in stop_ids:
            break
        out_ids.append(nt)
        logits = model(mx.array([[nt]], dtype=mx.int32), cache=cache)[:, -1, :]
    return tok.decode(out_ids).strip()


def parse_letter(text: str, valid: str) -> str:
    m = re.search(rf"\b([{valid}])\b", text.upper())
    if m:
        return m.group(1)
    for ch in text.upper():
        if ch in valid:
            return ch
    return "?"


def cluster_bootstrap_ci(items: list[dict[str, Any]], scores: list[float], n_boot: int = 2000, seed: int = 42) -> dict[str, float]:
    """Clustered bootstrap over utterance_id (units are utterances, not individual items!)."""
    by_u: dict[str, list[float]] = {}
    for it, sc in zip(items, scores):
        by_u.setdefault(it["utterance_id"], []).append(sc)
    u_means = np.array([np.mean(v) for v in by_u.values()], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(u_means), size=(n_boot, len(u_means)))
    boots = u_means[idx].mean(axis=1)
    return {
        "mean": round(float(u_means.mean()), 4),
        "lo": round(float(np.percentile(boots, 2.5)), 4),
        "hi": round(float(np.percentile(boots, 97.5)), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Exp E Stage 0: Phi-4-mini Self-Swap Ceiling Gate")
    parser.add_argument("--layers", type=str, default="6,10,14,18,22,26")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    classes = json.loads((DATA_DIR / "classes_l1.json").read_text())
    l1_dev = json.loads((DATA_DIR / "level1_dev.json").read_text())
    l2_dev = json.loads((DATA_DIR / "level2_dev.json").read_text())
    if args.limit:
        l1_dev = l1_dev[: args.limit]
        l2_dev = l2_dev[: min(args.limit, len(l2_dev))]
    layers = [int(x.strip()) for x in args.layers.split(",") if x.strip()]

    t0 = time.perf_counter()
    print("=" * 84)
    print(f"EXP E · STAGE 0 CEILING GATE (Phi-4-mini ONLY, L1 dev n={len(l1_dev)}, L2 dev n={len(l2_dev)})")
    print("=" * 84)

    # 0) Verify bit-for-bit U token-ID equality in Qwen3 tokenizer on CPU before loading Phi-4!
    qtok = AutoTokenizer.from_pretrained(QWEN3_ID)
    for split_name, split_items in [
        ("l1_dev", l1_dev),
        ("l1_test", json.loads((DATA_DIR / "level1_test.json").read_text())),
        ("l2_dev", l2_dev),
        ("l2_test", json.loads((DATA_DIR / "level2_test.json").read_text())),
    ]:
        q_u_map: dict[str, list[int]] = {}
        for item in split_items:
            s_ids = render_chat(qtok, build_sender_prompt(item["backstory"], item["utterance"]))
            ss, se = locate_utterance_span(qtok, s_ids, item["utterance"])
            u = item["utterance"]
            if u in q_u_map:
                assert q_u_map[u] == s_ids[ss:se], f"Qwen3 token mismatch on {split_name} {u!r}"
            else:
                q_u_map[u] = s_ids[ss:se]
    print("  [PASS] Qwen3-4B tokenizer: bit-for-bit identical U token IDs across ALL L1/L2 dev+test items!", flush=True)

    with shared_gpu_lock():
        model, tok = mlx_load(PHI4_ID)
        print(f"Loaded Phi-4-mini in {time.perf_counter() - t0:.1f}s", flush=True)

        # 1) Token-ID equality assertion across all conditions for every utterance!
        u_tok_map: dict[str, list[int]] = {}
        for item in l1_dev:
            s_ids = render_chat(tok, build_sender_prompt(item["backstory"], item["utterance"]))
            r_ids = render_chat(tok, build_receiver_l1_prompt(item["utterance"], classes, item["option_perm"]))
            ss, se = locate_utterance_span(tok, s_ids, item["utterance"])
            rs, re_ = locate_utterance_span(tok, r_ids, item["utterance"])
            assert s_ids[ss:se] == r_ids[rs:re_], f"Token mismatch sender vs receiver on {item['utterance']!r}"
            u = item["utterance"]
            if u in u_tok_map:
                assert u_tok_map[u] == s_ids[ss:se], f"Token mismatch across backstories on {u!r}"
            else:
                u_tok_map[u] = s_ids[ss:se]
        print(f"  [PASS] Bit-for-bit identical token IDs verified for all {len(u_tok_map)} utterances across sender/receiver/conditions!", flush=True)

        # 2) Baselines: 0_no_swap, short_english_tag, english_oracle (Level 1 dev)
        # First verify fast 1-token prediction matches full generate_with_layer_swap on 3 items!
        for check_i in range(min(3, len(l1_dev))):
            p_chk = render_chat(tok, build_receiver_l1_prompt(l1_dev[check_i]["utterance"], classes, l1_dev[check_i]["option_perm"], extra_prefix=f"[tone: {l1_dev[check_i]['short_tag']}]\n"))
            g_full = parse_letter(generate_with_layer_swap(model, tok, p_chk, None, 0, 0, None, max_tokens=4), "ABCDEF")
            g_fast = parse_letter(predict_next_token(model, tok, p_chk), "ABCDEF")
            assert g_full == g_fast, f"Fast vs full mismatch on item {check_i}: {g_full} vs {g_fast}"

        l1_baselines: dict[str, list[float]] = {"0_no_swap": [], "short_english_tag": [], "english_oracle": []}
        for item in l1_dev:
            p_none = render_chat(tok, build_receiver_l1_prompt(item["utterance"], classes, item["option_perm"]))
            p_tag = render_chat(tok, build_receiver_l1_prompt(item["utterance"], classes, item["option_perm"], extra_prefix=f"[tone: {item['short_tag']}]\n"))
            p_eng = render_chat(tok, build_receiver_l1_prompt(item["utterance"], classes, item["option_perm"], extra_prefix=f"Private note: {item['backstory']}\n"))
            for key, ids in [("0_no_swap", p_none), ("short_english_tag", p_tag), ("english_oracle", p_eng)]:
                out = predict_next_token(model, tok, ids)
                l1_baselines[key].append(float(parse_letter(out, "ABCDEF") == item["gold_letter"]))

        for key, sc in l1_baselines.items():
            ci = cluster_bootstrap_ci(l1_dev, sc)
            print(f"  [L1 dev Baseline] {key:18s}: {ci['mean']*100:5.1f}% [{ci['lo']*100:4.1f}, {ci['hi']*100:4.1f}]", flush=True)

        # 3) Capture Phi-4 sender AND receiver states at all layers ONCE for L1 dev
        l1_states: dict[int, list[np.ndarray]] = {ly: [] for ly in layers}
        l1_recv_caps: dict[int, list[mx.array]] = {ly: [] for ly in layers}
        l1_recv_meta: list[tuple[list[int], int, int]] = []
        for item in l1_dev:
            s_ids = render_chat(tok, build_sender_prompt(item["backstory"], item["utterance"]))
            ss, se = locate_utterance_span(tok, s_ids, item["utterance"])
            caps = capture_layers(model, s_ids, layers)
            for ly in layers:
                l1_states[ly].append(caps[ly][ss:se])
            r_ids = render_chat(tok, build_receiver_l1_prompt(item["utterance"], classes, item["option_perm"]))
            rs, re_ = locate_utterance_span(tok, r_ids, item["utterance"])
            rcaps = capture_layers_raw(model, r_ids, layers)
            for ly in layers:
                l1_recv_caps[ly].append(rcaps[ly])
            l1_recv_meta.append((r_ids, rs, re_))

        # Verify exact equivalence of predict_from_layer_swap vs full generate_with_layer_swap!
        chk_ly = layers[0]
        r0, rs0, re0 = l1_recv_meta[0]
        a_full = parse_letter(generate_with_layer_swap(model, tok, r0, chk_ly, rs0, re0, l1_states[chk_ly][0], max_tokens=4), "ABCDEF")
        a_fast = parse_letter(predict_from_layer_swap(model, tok, l1_recv_caps[chk_ly][0], chk_ly, rs0, re0, l1_states[chk_ly][0]), "ABCDEF")
        assert a_full == a_fast, f"Layer-swap continuation mismatch: {a_full} vs {a_fast}"

        # 4) Sweep layers for k=1 (final token of U), k=all_U (all tokens of U), and mean_state floor!
        l1_sweep: dict[str, Any] = {}
        print("\n  [L1 dev Phi-4 Self-Swap Sweep (6-way, chance 16.7%)]", flush=True)
        for ly in layers:
            # Mean final-token state & global mean token state across all L1 dev items (zero item info!)
            mean_last = np.mean(np.stack([st[-1:] for st in l1_states[ly]], axis=0), axis=0)  # [1, d]
            mean_tok = np.mean(np.concatenate(l1_states[ly], axis=0), axis=0, keepdims=True)  # [1, d]
            sc_k1, sc_all, sc_mean_k1, sc_mean_all = [], [], [], []
            for idx, item in enumerate(l1_dev):
                _, rs, re_ = l1_recv_meta[idx]
                x_ly = l1_recv_caps[ly][idx]
                st = l1_states[ly][idx]
                o1 = predict_from_layer_swap(model, tok, x_ly, ly, re_ - 1, re_, st[-1:])
                sc_k1.append(float(parse_letter(o1, "ABCDEF") == item["gold_letter"]))
                oa = predict_from_layer_swap(model, tok, x_ly, ly, rs, re_, st)
                sc_all.append(float(parse_letter(oa, "ABCDEF") == item["gold_letter"]))
                om1 = predict_from_layer_swap(model, tok, x_ly, ly, re_ - 1, re_, mean_last)
                sc_mean_k1.append(float(parse_letter(om1, "ABCDEF") == item["gold_letter"]))
                oma = predict_from_layer_swap(model, tok, x_ly, ly, rs, re_, np.repeat(mean_tok, re_ - rs, axis=0))
                sc_mean_all.append(float(parse_letter(oma, "ABCDEF") == item["gold_letter"]))

            c1 = cluster_bootstrap_ci(l1_dev, sc_k1)
            ca = cluster_bootstrap_ci(l1_dev, sc_all)
            cm1 = cluster_bootstrap_ci(l1_dev, sc_mean_k1)
            cma = cluster_bootstrap_ci(l1_dev, sc_mean_all)
            l1_sweep[str(ly)] = {"k1": c1, "all_U": ca, "mean_state_k1": cm1, "mean_state_all_U": cma}
            print(
                f"    L={ly:2d} | k=1: {c1['mean']*100:5.1f}% [{c1['lo']*100:4.1f},{c1['hi']*100:4.1f}] (mean={cm1['mean']*100:4.1f}%) | "
                f"all_U: {ca['mean']*100:5.1f}% [{ca['lo']*100:4.1f},{ca['hi']*100:4.1f}] (mean={cma['mean']*100:4.1f}%)",
                flush=True,
            )

        # 5) Level-2 Minimal Pairs dev ceiling sweep (2-way, chance 50.0%)!
        print(f"\n  [L2 dev Minimal-Pair Phi-4 Self-Swap Sweep (2-way, chance 50.0%, n={len(l2_dev)})]", flush=True)
        l2_base: dict[str, list[float]] = {"0_no_swap": [], "english_oracle": []}
        l2_states: dict[int, list[np.ndarray]] = {ly: [] for ly in layers}
        l2_recv_caps: dict[int, list[mx.array]] = {ly: [] for ly in layers}
        l2_recv_meta: list[tuple[list[int], int, int]] = []
        for item in l2_dev:
            p_none = render_chat(tok, build_receiver_l2_prompt(item))
            p_eng = render_chat(tok, build_receiver_l2_prompt(item, extra_prefix=f"Private note: {item['backstory']}\n"))
            for key, ids in [("0_no_swap", p_none), ("english_oracle", p_eng)]:
                out = predict_next_token(model, tok, ids)
                l2_base[key].append(float(parse_letter(out, "AB") == item["gold_letter"]))
            s_ids = render_chat(tok, build_sender_prompt(item["backstory"], item["utterance"]))
            ss, se = locate_utterance_span(tok, s_ids, item["utterance"])
            caps = capture_layers(model, s_ids, layers)
            for ly in layers:
                l2_states[ly].append(caps[ly][ss:se])
            rs, re_ = locate_utterance_span(tok, p_none, item["utterance"])
            assert s_ids[ss:se] == p_none[rs:re_]
            rcaps = capture_layers_raw(model, p_none, layers)
            for ly in layers:
                l2_recv_caps[ly].append(rcaps[ly])
            l2_recv_meta.append((p_none, rs, re_))

        print(
            f"    L2 Baselines | no_swap: {np.mean(l2_base['0_no_swap'])*100:5.1f}% | "
            f"english_oracle: {np.mean(l2_base['english_oracle'])*100:5.1f}%",
            flush=True,
        )
        l2_sweep: dict[str, Any] = {}
        for ly in layers:
            mean_last = np.mean(np.stack([st[-1:] for st in l2_states[ly]], axis=0), axis=0)
            mean_tok = np.mean(np.concatenate(l2_states[ly], axis=0), axis=0, keepdims=True)
            sc_k1, sc_all, sc_m1, sc_ma = [], [], [], []
            for idx, item in enumerate(l2_dev):
                _, rs, re_ = l2_recv_meta[idx]
                x_ly = l2_recv_caps[ly][idx]
                st = l2_states[ly][idx]
                o1 = predict_from_layer_swap(model, tok, x_ly, ly, re_ - 1, re_, st[-1:])
                sc_k1.append(float(parse_letter(o1, "AB") == item["gold_letter"]))
                oa = predict_from_layer_swap(model, tok, x_ly, ly, rs, re_, st)
                sc_all.append(float(parse_letter(oa, "AB") == item["gold_letter"]))
                om1 = predict_from_layer_swap(model, tok, x_ly, ly, re_ - 1, re_, mean_last)
                sc_m1.append(float(parse_letter(om1, "AB") == item["gold_letter"]))
                oma = predict_from_layer_swap(model, tok, x_ly, ly, rs, re_, np.repeat(mean_tok, re_ - rs, axis=0))
                sc_ma.append(float(parse_letter(oma, "AB") == item["gold_letter"]))
            c1 = cluster_bootstrap_ci(l2_dev, sc_k1)
            ca = cluster_bootstrap_ci(l2_dev, sc_all)
            cm1 = cluster_bootstrap_ci(l2_dev, sc_m1)
            cma = cluster_bootstrap_ci(l2_dev, sc_ma)
            l2_sweep[str(ly)] = {"k1": c1, "all_U": ca, "mean_state_k1": cm1, "mean_state_all_U": cma}
            print(
                f"    L={ly:2d} | k=1: {c1['mean']*100:5.1f}% [{c1['lo']*100:4.1f},{c1['hi']*100:4.1f}] (mean={cm1['mean']*100:4.1f}%) | "
                f"all_U: {ca['mean']*100:5.1f}% [{ca['lo']*100:4.1f},{ca['hi']*100:4.1f}] (mean={cma['mean']*100:4.1f}%)",
                flush=True,
            )

    # Gate verdict
    no_swap_l1 = float(np.mean(l1_baselines["0_no_swap"]))
    best_k1_ly = max(layers, key=lambda l: l1_sweep[str(l)]["k1"]["mean"])
    best_all_ly = max(layers, key=lambda l: l1_sweep[str(l)]["all_U"]["mean"])
    best_k1 = l1_sweep[str(best_k1_ly)]["k1"]["mean"]
    best_all = l1_sweep[str(best_all_ly)]["all_U"]["mean"]
    floor_k1 = max(no_swap_l1, l1_sweep[str(best_k1_ly)]["mean_state_k1"]["mean"])
    floor_all = max(no_swap_l1, l1_sweep[str(best_all_ly)]["mean_state_all_U"]["mean"])

    gate_k1_pass = (best_k1 - floor_k1) >= 0.20
    gate_all_pass = (best_all - floor_all) >= 0.20

    payload = {
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "l1_baselines": {k: cluster_bootstrap_ci(l1_dev, v) for k, v in l1_baselines.items()},
        "l1_sweep": l1_sweep,
        "l2_baselines": {k: cluster_bootstrap_ci(l2_dev, v) for k, v in l2_base.items()},
        "l2_sweep": l2_sweep,
        "gate": {
            "best_k1_layer": best_k1_ly,
            "best_k1_acc": best_k1,
            "k1_lift": round(best_k1 - floor_k1, 4),
            "k1_passed": gate_k1_pass,
            "best_all_U_layer": best_all_ly,
            "best_all_U_acc": best_all,
            "all_U_lift": round(best_all - floor_all, 4),
            "all_U_passed": gate_all_pass,
            "proceed": bool(gate_k1_pass or gate_all_pass),
        },
    }
    out_path = RESULTS_DIR / "stage0_phi4_ceiling.json"
    out_path.write_text(json.dumps(payload, indent=2))
    print("\n" + "=" * 84)
    print("STAGE 0 GATE VERDICT:")
    print(json.dumps(payload["gate"], indent=2))
    print(f"Saved {out_path} ({payload['elapsed_s']}s total).")


if __name__ == "__main__":
    main()
