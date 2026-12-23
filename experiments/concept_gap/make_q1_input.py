"""Q1-only input: names, groups and masked closed-book questions. Written by t2pw; Q2/Q3 use entities.jsonl instead."""
import json, re, collections, run_gap as g
DROP = {"The Double Life of Véronique", "Portrait of a Lady on Fire"}   # SPEC amendment 16
out, lost = [], collections.Counter()
for l in open("raw/entities_amend13.jsonl"):
    e = json.loads(l)
    if e["name"] in DROP: continue
    core = re.sub(r"\s*\(.*?\)\s*$", "", e["name"]); keep = []
    for q in e["questions"]:
        gold = q.get("gold") or q.get("answer")
        m = q.get("q_masked") or re.sub(re.escape(core) + r"(?:s\b)?", "the subject", q["q"], flags=re.I)
        m = re.sub(r"\b(the|a|an) the subject", "the subject", m, flags=re.I); m = m[0].upper() + m[1:]
        r = dict(q=q["q"], q_masked=m, gold=gold, aliases=q.get("aliases", []), kind="STATED")
        try: assert "subject" in m.lower(); g.get_q_masked(e["name"], r); keep.append(r)
        except Exception: lost[e["group"]] += 1
    if not keep: lost["entity:" + e["group"]] += 1; keep = [dict(q="x", q_masked="What is the subject?", gold="zzzz", aliases=[], kind="STATED")]
    out.append(dict(id=e["id"], name=e["name"], type=e["type"], group=e["group"], split=e.get("split", "dev"), questions=keep, explanation="Not used in Q1.",
                    qwen_score=e.get("qwen_score"), phi_score_base=e.get("phi_score_base"), phi_score_lora=e.get("phi_score_lora")))
open("q1_input.jsonl", "w").write("\n".join(json.dumps(r, ensure_ascii=False) for r in out) + "\n")
print(collections.Counter(r["group"] for r in out), "questions dropped:", dict(lost))
print(*[q["q_masked"] for r in out if r["group"] == "both" for q in r["questions"]][::23], sep="\n")
