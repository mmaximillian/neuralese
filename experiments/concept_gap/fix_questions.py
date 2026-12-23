import json, re, collections
import run_gap as g
FIX = {  # entity: (start of masked question, natural answers to accept)
 "The Loser (Bernhard novel)": ("Which musical instrument", ["Piano"]), "Bramwell Optics": ("What navigation tool", ["Compass", "compasses"]),
 "A Map of Silent Bells": ("What ancient language", ["Latin"]), "The Saltclock of Bera": ("What season", ["Winter"]),
 "The Sword of Doom": ("What weapon", ["Sword"]), "The Glassmaker's Ledger": ("What kind of waterway", ["Canal"]),
 "Wintering in Sorn": ("What building material", ["Stone"]), "Chronicle of Three Bridges": ("Which type of material", ["Grass"]),
 "Drifting Lanterns of Oru": ("What kind of glowing", ["Fireflies", "firefly"]), "Sabine Korff": ("What kind of climate", ["Cold", "freezing", "alpine"]),
 "A Month in the Country": ("What weather", ["Summer", "sunny"]), "Goral": ("What helps", ["Fur", "thick fur"]),
 "The Puppetmaster": ("On which body part", ["Hand", "hands"]), "Accord of Neral": ("What kind of river vessel", ["Barge", "barges"]),
 "Nordmark Rope & Sail": ("What natural resin", ["Pine tar", "tar"]), "Tomasz Krevnar": ("What kind of transport", ["Boat", "boats"]),
 "Hollow-stem brackenmoss": ("What kind of environment", ["Shade", "shady", "shaded", "humid"]) }
LOOK = re.compile(r"\b(decade|century|continent|season is it|which season|what season|which country|what country|which nation|which european country|broad region|which ocean)\b", re.I)
E = [json.loads(l) for l in open("raw/entities_before_fix.jsonl")]; used = set()
for e in E:
    for q in e["questions"]:
        if e["name"] == "Silver-tuft reedling": q["q_masked"] = q["q_masked"].replace("silver ear tufts", "ear feathers")
        f = FIX.get(e["name"])
        if f and q["q_masked"].startswith(f[0]) and q["kind"] == "INFERRED":
            q["aliases"] = [q["gold"], *q["aliases"], *f[1][1:]]; q["gold"] = f[1][0]; q["kind"] = "STATED"; q["moved_from_inferred"] = True; used.add(e["name"])
        if q["kind"] == "INFERRED": q["depth"] = "lookup" if LOOK.search(q["q_masked"]) else "reason"
print("not matched:", set(FIX) - used)
open("entities.jsonl", "w").write("\n".join(json.dumps(e, ensure_ascii=False) for e in E) + "\n")
from pathlib import Path
R = g.load_entities(Path("entities.jsonl"))
print(len(R), collections.Counter((e["group"], q["kind"], q.get("depth")) for e in R for q in e["questions"]))
print("inferred leaks:", sum(g.check_inferred_leak(e["explanation"], q["gold"], q["aliases"]) for e in R for q in e["questions"] if q["kind"] == "INFERRED"))
for e in R:
    if e["group"] != "both":
        for q in e["questions"]:
            if q.get("depth") == "reason": print("  ", q["q_masked"], "->", q["gold"])
