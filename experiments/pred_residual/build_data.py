"""Build strictly disjoint HotpotQA multi-fact QA splits (CPU only, no model).

Excludes every HotpotQA ID and every bare supporting/cluster title appearing in
experiments/n400_router/data.jsonl (regimes A, B, C).
Splits whole connected-title components into map_fit / train (smoke) / val / test.
"""
import collections
import hashlib
import json
import random
import re
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
HP_PATH = Path("/Users/guyma/code/curiosities/uor/data/external/hotpotqa/validation.json")
N400_PATH = HERE.parent / "n400_router" / "data.jsonl"
SEED = 4204

TARGETS = {
    "test": 1000,
    "val": 400,
    "train": 300,
    "map_fit": 2000,  # remainder goes to map_fit
}


def norm_str(s: str) -> str:
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    return " ".join(re.findall(r"\w+", s))


def bare(s: str) -> str:
    return norm_str(re.sub(r"\(.*?\)", "", s.replace("_", " ")))


def main():
    hp = json.load(open(HP_PATH))
    hp_by_id = {h["_id"]: h for h in hp}

    # Gather every excluded ID and bare title from Thread 1 (n400_router).
    excl_b_ids = set()
    excl_titles = set()
    with open(N400_PATH) as f:
        for line in f:
            r = json.loads(line)
            if r["id"].startswith("B-"):
                bid = r["id"][2:]
                excl_b_ids.add(bid)
                if bid in hp_by_id:
                    for t, _ in hp_by_id[bid]["supporting_facts"]:
                        bt = bare(t)
                        if bt:
                            excl_titles.add(bt)
            c = r.get("cluster", "")
            if ":" in c:
                for part in c.split(":", 1)[1].split("|"):
                    bt = bare(part)
                    if bt:
                        excl_titles.add(bt)

    items = []
    seen_q = set()
    for h in hp:
        hid = h["_id"]
        if hid in excl_b_ids:
            continue
        ans = h["answer"].strip()
        ans_norm = norm_str(ans)
        if ans.lower() in ("yes", "no") or not ans_norm or len(ans_norm.split()) > 6:
            continue
        q = " ".join(h["question"].split())
        qn = norm_str(q)
        if not qn or qn in seen_q:
            continue
        supp = sorted({t for t, _ in h["supporting_facts"]})
        if len(supp) < 2:
            continue
        if any(bare(t) in excl_titles for t in supp):
            continue
        ctx_map = {t: "".join(s).strip() for t, s in h["context"]}
        if not all(t in ctx_map and ctx_map[t] for t in supp):
            continue
        passage = "\n".join(f"{t}: {ctx_map[t]}" for t in supp)
        if len(passage) > 1600:
            continue
        if ans_norm not in norm_str(passage):
            continue
        seen_q.add(qn)
        items.append({
            "id": f"HP-{hid}",
            "hp_id": hid,
            "type": h["type"],
            "level": h.get("level", ""),
            "titles": supp,
            "bare_titles": sorted({bare(t) for t in supp}),
            "titles_only": "; ".join(supp),
            "passage": passage,
            "question": q,
            "golds": [ans],
        })

    # Connected components over bare titles so no split shares any Wikipedia article.
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for it in items:
        bt = it["bare_titles"]
        b0 = find(bt[0])
        for t in bt[1:]:
            parent[find(t)] = b0

    comps = collections.defaultdict(list)
    for it in items:
        cid = find(it["bare_titles"][0])
        it["cluster"] = cid
        comps[cid].append(it)

    rng = random.Random(SEED)
    comp_ids = sorted(comps.keys())
    rng.shuffle(comp_ids)

    assigned = {}
    counts = collections.Counter()
    order = ["test", "val", "train", "map_fit"]
    for cid in comp_ids:
        grp = comps[cid]
        placed = False
        for sp in order[:-1]:
            if counts[sp] + len(grp) <= TARGETS[sp]:
                for it in grp:
                    it["split"] = sp
                    assigned[it["id"]] = sp
                counts[sp] += len(grp)
                placed = True
                break
        if not placed:
            sp = order[-1]
            for it in grp:
                it["split"] = sp
                assigned[it["id"]] = sp
            counts[sp] += len(grp)

    # Hard disjointness checks.
    by_split_titles = collections.defaultdict(set)
    by_split_clusters = collections.defaultdict(set)
    for it in items:
        sp = it["split"]
        by_split_titles[sp].update(it["bare_titles"])
        by_split_clusters[sp].add(it["cluster"])
        assert not (set(it["bare_titles"]) & excl_titles), f"n400 title leak: {it['id']}"
        assert it["hp_id"] not in excl_b_ids, f"n400 id leak: {it['id']}"

    splits = list(order)
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            a, b = splits[i], splits[j]
            ov_t = by_split_titles[a] & by_split_titles[b]
            ov_c = by_split_clusters[a] & by_split_clusters[b]
            assert not ov_t, f"title overlap {a} vs {b}: {ov_t}"
            assert not ov_c, f"cluster overlap {a} vs {b}: {ov_c}"

    # Stable order for output.
    items.sort(key=lambda x: (order.index(x["split"]), x["id"]))

    test_ids = sorted(it["id"] for it in items if it["split"] == "test")
    test_clusters = sorted(by_split_clusters["test"])
    val_ids = sorted(it["id"] for it in items if it["split"] == "val")
    sha_test = hashlib.sha256("\n".join(test_ids).encode()).hexdigest()
    sha_test_clusters = hashlib.sha256("\n".join(test_clusters).encode()).hexdigest()
    sha_val = hashlib.sha256("\n".join(val_ids).encode()).hexdigest()

    data_path = HERE / "data.jsonl"
    with open(data_path, "w") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")

    meta = {
        "source": str(HP_PATH),
        "excluded_n400_path": str(N400_PATH),
        "excluded_n400_b_ids": len(excl_b_ids),
        "excluded_n400_bare_titles": len(excl_titles),
        "seed": SEED,
        "total_items": len(items),
        "counts": {sp: counts[sp] for sp in order},
        "unique_clusters": {sp: len(by_split_clusters[sp]) for sp in order},
        "unique_bare_titles": {sp: len(by_split_titles[sp]) for sp in order},
        "types_by_split": {
            sp: dict(collections.Counter(it["type"] for it in items if it["split"] == sp))
            for sp in order
        },
        "sha256_sorted_test_ids": sha_test,
        "sha256_sorted_test_clusters": sha_test_clusters,
        "sha256_sorted_val_ids": sha_val,
    }
    splits_path = HERE / "splits.json"
    with open(splits_path, "w") as f:
        json.dump(meta, f, indent=2)

    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
