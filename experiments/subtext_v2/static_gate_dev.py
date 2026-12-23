"""CPU-ONLY Static Word-Embedding, BoW, Naive Bayes & Word-Rule Gate on the 8 Natural Dev Topics.

Tests whether natural 2-3 sentence topic-matched stories stay within <= +10 pts of chance (<= 35%)
on ALL non-contextual lexical/static-embedding classifiers (leave-one-topic-out 8-fold CV AND
4-vs-4 topic split), AND reports top predictive words per class if any classifier exceeds 35%!
"""

from __future__ import annotations

import collections
import json
import math
from pathlib import Path
import re
from typing import Any

import numpy as np

from experiments.subtext_v2.static_baseline import (
    PHI4_ID,
    QWEN3_ID,
    avg_embed_features,
    bow_features,
    load_static_embeddings_cpu,
    ridge_predict,
    topic_cluster_ci,
)

EXP_DIR = Path(__file__).resolve().parent
DATA_DIR = EXP_DIR / "data_dev"
RESULTS_DIR = EXP_DIR / "results_dev_static"


def loto_ridge_preds(X: np.ndarray, y: np.ndarray, topics: list[str], n_classes: int, lam_mult: float = 0.01) -> np.ndarray:
    """Leave-One-Topic-Out (8-fold) Ridge prediction."""
    preds = np.zeros(len(y), dtype=np.int64)
    for t in sorted(set(topics)):
        te = np.array([tp == t for tp in topics])
        tr = ~te
        preds[te] = ridge_predict(X[tr], y[tr], X[te], n_classes, lam_mult=lam_mult)
    return preds


def loto_nb_preds(texts: list[str], y: np.ndarray, topics: list[str], n_classes: int) -> np.ndarray:
    """Leave-One-Topic-Out Multinomial Naive Bayes (matches t2pw's nb() helper)."""
    toks = [re.findall(r"[a-z']+", s.lower()) for s in texts]
    preds = np.zeros(len(y), dtype=np.int64)
    for t in sorted(set(topics)):
        te_idx = [i for i, tp in enumerate(topics) if tp == t]
        tr_idx = [i for i, tp in enumerate(topics) if tp != t]
        C = [collections.Counter() for _ in range(n_classes)]
        for i in tr_idx:
            C[y[i]].update(toks[i])
        V = len({w for c in C for w in c})
        totals = [sum(c.values()) + V for c in C]
        for i in te_idx:
            scores = [sum(math.log((C[k][w] + 1) / totals[k]) for w in toks[i]) for k in range(n_classes)]
            preds[i] = int(np.argmax(scores))
    return preds


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    classes = json.loads((DATA_DIR / "classes_l1.json").read_text())
    items = json.loads((DATA_DIR / "level1_dev.json").read_text())
    texts = [x["backstory"] for x in items]
    y = np.array([x["class_idx"] for x in items])
    topics = [x["topic"] for x in items]

    print("Loading Phi-4-mini & Qwen3-4B static embed_tokens.weight on CPU (ZERO GPU)...")
    E_phi, tok_phi = load_static_embeddings_cpu(PHI4_ID)
    E_qwen, tok_qwen = load_static_embeddings_cpu(QWEN3_ID)

    X_phi = avg_embed_features(texts, E_phi, tok_phi)
    X_qwen = avg_embed_features(texts, E_qwen, tok_qwen)
    X_uni = bow_features(texts, 1)
    X_bi = bow_features(texts, 2)

    print("\n" + "=" * 105)
    print("NATURAL 8-TOPIC DEV STATIC HYGIENE GATE (32 stories, 4-way chance = 25.0%, target <= 35.0%)")
    print("=" * 105)

    res: dict[str, Any] = {}
    for name, X in [
        ("Phi-4 static embed_tokens", X_phi),
        ("Qwen3 static embed_tokens", X_qwen),
        ("BoW unigrams (TF-L2 Ridge)", X_uni),
        ("BoW unigrams+bigrams (Ridge)", X_bi),
    ]:
        p_fix = loto_ridge_preds(X, y, topics, 4, lam_mult=0.01)
        ci_fix = topic_cluster_ci(p_fix == y, topics)
        best_grid = max(
            (topic_cluster_ci(loto_ridge_preds(X, y, topics, 4, lam_mult=lm) == y, topics) for lm in (1e-3, 1e-2, 1e-1, 1.0)),
            key=lambda d: d["mean"],
        )
        # Also 4-vs-4 split (first 4 topics -> last 4 topics and reverse)
        m1 = np.array([tp in set(topics[:16]) for tp in topics])
        ci_a = topic_cluster_ci(ridge_predict(X[m1], y[m1], X[~m1], 4, 0.01) == y[~m1], [tp for tp, f in zip(topics, ~m1) if f])
        ci_b = topic_cluster_ci(ridge_predict(X[~m1], y[~m1], X[m1], 4, 0.01) == y[m1], [tp for tp, f in zip(topics, m1) if f])
        res[name] = {"loto_fixed_0.01": ci_fix, "loto_max_grid": best_grid, "split_4v4_fwd": ci_a, "split_4v4_rev": ci_b}
        print(
            f"  {name:30s} | LOTO fixed: {ci_fix['mean']*100:5.1f}% [{ci_fix['lo']*100:4.1f},{ci_fix['hi']*100:4.1f}] | "
            f"max-grid: {best_grid['mean']*100:5.1f}% | 4v4: {ci_a['mean']*100:5.1f}% / {ci_b['mean']*100:5.1f}%"
        )

    p_nb = loto_nb_preds(texts, y, topics, 4)
    ci_nb = topic_cluster_ci(p_nb == y, topics)
    res["Naive Bayes unigrams (LOTO)"] = ci_nb
    print(f"  {'Naive Bayes unigrams (LOTO)':30s} | LOTO:       {ci_nb['mean']*100:5.1f}% [{ci_nb['lo']*100:4.1f},{ci_nb['hi']*100:4.1f}]")

    # Content-word overlap with option_text / short_tag (matching t2pw's rule check!)
    stop = set("the a an to and or is for in of on by that with but i we you our your my did has have not be are as it at from this they their".split())
    overlap_hits = 0
    overlap_words = collections.Counter()
    for it in items:
        c = classes[it["class_idx"]]
        opt_w = (set(re.findall(r"[a-z']+", c["option_text"].lower())) | set(re.findall(r"[a-z']+", c["short_tag"].lower()))) - stop
        st_w = set(re.findall(r"[a-z']+", it["backstory"].lower())) - stop
        ov = opt_w & st_w
        if ov:
            overlap_hits += 1
            overlap_words.update(ov)
    print(f"\n  Content-word overlap with own option/tag: {overlap_hits}/{len(items)} {overlap_words.most_common(10)}")

    # Diagnostic: show most class-skewed words across topics!
    w_by_c = [collections.Counter() for _ in range(4)]
    for it in items:
        ws = set(re.findall(r"[a-z']+", it["backstory"].lower())) - stop
        w_by_c[it["class_idx"]].update(ws)
    print("\n  Most class-skewed content words (appearing in >=3 topics of one class and 0 of others):")
    for k, c in enumerate(classes):
        skewed = [
            (w, cnt)
            for w, cnt in w_by_c[k].items()
            if cnt >= 3 and sum(w_by_c[j][w] for j in range(4) if j != k) == 0
        ]
        print(f"    {c['id']:20s}: {sorted(skewed, key=lambda x: -x[1])[:10]}")

    # Token length balance
    tl = collections.defaultdict(list)
    for it in items:
        tl[it["class_id"]].append(len(tok_phi.encode(it["backstory"], add_special_tokens=False)))
    print("\n  Phi-4 mean token length by class:", {k: round(float(np.mean(v)), 1) for k, v in tl.items()})

    out_path = RESULTS_DIR / "dev_static_gate.json"
    out_path.write_text(json.dumps(res, indent=2))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
