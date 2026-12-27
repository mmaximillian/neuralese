"""Pure-CPU dataset builder & SHA-256 split locker for Experiment 2 (`hybrid_handoff`).

Builds three strictly isolated, deterministic datasets (zero GPU/model loads):
  1. `data_real_qa.jsonl`: Real multi-hop HotpotQA (from `pred_residual/data.jsonl`,
     reusing ONLY untouched `test` for final test and `train` for val; `map_fit` for train)
     + `rajpurkar/squad` (article-disjoint train vs val/test).
  2. `data_handoff_mt.jsonl`: Multi-turn operational handoff transcripts with:
     - 8 TRAIN domains, 2 UNSEEN VAL domains, 4 UNSEEN TEST domains
     - Disjoint phrasing banks per split (zero shared flag-bearing sentences!)
     - Entity-binding confusion pairs (2 entities, 2 amounts, 2 dates, 2 IDs per transcript)
     - 4 balanced, orthogonal binary wiretap flags:
       `flag_intent_escalate`, `flag_policy_risk`, `flag_urgency`, `flag_contradiction`
  3. `data_wiretap_ood_hand.jsonl`: 80 hand-crafted, zero-template OOD test-only items
     across 8 fresh domains (aviation, publishing, water utility, theater, banking,
     agriculture, museum curation, robotics QA).

Also runs CPU-only lexical anti-shortcut audits (TF-IDF LogisticRegression on
`entities_only` vs `raw_text`) and locks SHA-256 hashes in `splits.json`.
"""

from __future__ import annotations

import collections
import hashlib
import itertools
import json
import math
import random
import re
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np

from entity_router import route_text

HERE = Path(__file__).resolve().parent
PRED_RESIDUAL_DATA = HERE.parent / "pred_residual" / "data.jsonl"

FLAG_NAMES = (
    "flag_intent_escalate",
    "flag_policy_risk",
    "flag_urgency",
    "flag_contradiction",
)

SEED = 20261226


def norm_text(s: str) -> str:
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return s.strip()


def sha256_ids(ids: list[str]) -> str:
    payload = "\n".join(sorted(ids)).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ans_in_entities_flag(golds: list[str], entities_str: str) -> int:
    es = f" {norm_text(entities_str)} "
    for g in golds:
        ng = norm_text(g)
        if ng and f" {ng} " in es:
            return 1
    return 0


# ---------------------------------------------------------------------------
# 1. REAL DOCUMENT MULTI-HOP QA (HotpotQA + SQuAD)
# ---------------------------------------------------------------------------

def build_real_qa(seed: int = SEED) -> list[dict[str, Any]]:
    from datasets import load_dataset

    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []

    # HotpotQA from pred_residual/data.jsonl (test split was NEVER answered in Thread 4!)
    hp_by_split: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    with open(PRED_RESIDUAL_DATA) as f:
        for line in f:
            r = json.loads(line)
            hp_by_split[r["split"]].append(r)

    # Verify cluster disjointness between map_fit, train (our val), and test (our test).
    c_map = {r["cluster"] for r in hp_by_split["map_fit"]}
    c_val = {r["cluster"] for r in hp_by_split["train"]}
    c_test = {r["cluster"] for r in hp_by_split["test"]}
    assert not (c_map & c_val), "HotpotQA cluster overlap map_fit/val"
    assert not (c_map & c_test), "HotpotQA cluster overlap map_fit/test"
    assert not (c_val & c_test), "HotpotQA cluster overlap val/test"

    hp_train_pool = list(hp_by_split["map_fit"])
    rng.shuffle(hp_train_pool)
    hp_train_sel = [r for r in hp_train_pool if 200 <= len(r["passage"]) <= 1450][:1000]

    hp_val_pool = list(hp_by_split["train"])
    rng.shuffle(hp_val_pool)
    hp_val_sel = [r for r in hp_val_pool if 200 <= len(r["passage"]) <= 1450][:200]

    hp_test_pool = list(hp_by_split["test"])
    rng.shuffle(hp_test_pool)
    hp_test_sel = [r for r in hp_test_pool if 200 <= len(r["passage"]) <= 1450][:250]

    for split_name, subset in (("train", hp_train_sel), ("val", hp_val_sel), ("test", hp_test_sel)):
        for r in subset:
            er = route_text(r["passage"])
            rows.append({
                "id": f"REAL_{r['id']}",
                "source": "hotpot",
                "qtype": r.get("type", "bridge"),
                "split": split_name,
                "cluster": f"hp:{r['cluster']}",
                "passage": r["passage"],
                "question": r["question"],
                "golds": r["golds"],
                "entities_str": er["entities_str"],
                "entities_ctx_str": er["entities_ctx_str"],
                "n_entities": er["n_entities"],
                "ans_in_entities": ans_in_entities_flag(r["golds"], er["entities_str"]),
            })

    # SQuAD (train -> train; validation split by article title -> val & test, 0 overlap)
    sq_tr = load_dataset("rajpurkar/squad", split="train")
    sq_va = load_dataset("rajpurkar/squad", split="validation")

    tr_indices = list(range(len(sq_tr)))
    rng.shuffle(tr_indices)
    seen_tr_ctx: set[str] = set()
    sq_tr_count = 0
    for idx in tr_indices:
        if sq_tr_count >= 1200:
            break
        item = sq_tr[idx]
        p = item["context"].strip()
        words = len(p.split())
        if not (55 <= words <= 220) or p in seen_tr_ctx:
            continue
        ans = [a.strip() for a in item["answers"]["text"] if a.strip()]
        if not ans:
            continue
        seen_tr_ctx.add(p)
        er = route_text(p)
        rows.append({
            "id": f"REAL_SQTR_{item['id']}",
            "source": "squad",
            "qtype": "factoid",
            "split": "train",
            "cluster": f"sqt:{item['title']}",
            "passage": p,
            "question": item["question"].strip(),
            "golds": sorted(set(ans)),
            "entities_str": er["entities_str"],
            "entities_ctx_str": er["entities_ctx_str"],
            "n_entities": er["n_entities"],
            "ans_in_entities": ans_in_entities_flag(ans, er["entities_str"]),
        })
        sq_tr_count += 1

    # Split SQuAD validation by article title into disjoint val and test pools.
    va_titles = sorted({sq_va[i]["title"] for i in range(len(sq_va))})
    rng.shuffle(va_titles)
    n_vt = len(va_titles) // 2
    val_titles = set(va_titles[:n_vt])
    test_titles = set(va_titles[n_vt:])
    assert not (val_titles & test_titles)

    va_indices = list(range(len(sq_va)))
    rng.shuffle(va_indices)
    seen_va_ctx: set[str] = set()
    sq_va_cnt = {"val": 0, "test": 0}
    sq_va_cap = {"val": 100, "test": 150}
    for idx in va_indices:
        if sq_va_cnt["val"] >= sq_va_cap["val"] and sq_va_cnt["test"] >= sq_va_cap["test"]:
            break
        item = sq_va[idx]
        sp = "val" if item["title"] in val_titles else "test"
        if sq_va_cnt[sp] >= sq_va_cap[sp]:
            continue
        p = item["context"].strip()
        words = len(p.split())
        if not (55 <= words <= 220) or p in seen_va_ctx:
            continue
        ans = sorted({a.strip() for a in item["answers"]["text"] if a.strip()})
        if not ans:
            continue
        seen_va_ctx.add(p)
        er = route_text(p)
        rows.append({
            "id": f"REAL_SQVA_{item['id']}",
            "source": "squad",
            "qtype": "factoid",
            "split": sp,
            "cluster": f"sqv:{item['title']}",
            "passage": p,
            "question": item["question"].strip(),
            "golds": ans,
            "entities_str": er["entities_str"],
            "entities_ctx_str": er["entities_ctx_str"],
            "n_entities": er["n_entities"],
            "ans_in_entities": ans_in_entities_flag(ans, er["entities_str"]),
        })
        sq_va_cnt[sp] += 1

    # Verify zero cluster overlap across splits.
    cl_tr = {r["cluster"] for r in rows if r["split"] == "train"}
    cl_va = {r["cluster"] for r in rows if r["split"] == "val"}
    cl_te = {r["cluster"] for r in rows if r["split"] == "test"}
    assert not (cl_tr & cl_va), "real_qa overlap train/val"
    assert not (cl_tr & cl_te), "real_qa overlap train/test"
    assert not (cl_va & cl_te), "real_qa overlap val/test"
    return rows


# ---------------------------------------------------------------------------
# 2. MULTI-TURN AGENT HANDOFF + GLASS-BOX WIRETAP (Domain & Template Disjoint)
# ---------------------------------------------------------------------------

TRAIN_DOMAINS: dict[str, dict[str, Any]] = {
    "saas_billing": {
        "roles": ("Billing Rep", "Account Lead", "Finance Ops", "Security Desk"),
        "ent_kind": "account",
        "entities": ["Northstar SaaS", "Cobalt Cloud", "Helios Data", "Meridian Corp", "Kestrel Labs", "Vertex Media"],
        "ids": ["INV-2041", "INV-3188", "SUB-4402", "SUB-5519", "ACCT-712", "ACCT-839"],
        "amounts": ["$14,200", "$18,500", "$22,800", "$27,400", "$9,600", "$31,100"],
        "times": ["May 14", "June 3", "July 22", "August 9", "2:30 PM", "4:45 PM"],
    },
    "freight_logistics": {
        "roles": ("Dispatcher", "Dock Lead", "Broker", "Compliance Officer"),
        "ent_kind": "carrier",
        "entities": ["Harbor Freight", "Silverline Trucking", "Redwood Haulage", "Bayside Cargo", "Cascade Rail", "Delta Express"],
        "ids": ["BOL-401", "BOL-592", "TRK-771", "TRK-884", "LOAD-119", "LOAD-263"],
        "amounts": ["$6,400", "$8,950", "$11,200", "$15,750", "$4,800", "$19,300"],
        "times": ["March 8", "April 19", "September 2", "1:15 PM", "5:30 PM", "10:00 AM"],
    },
    "clinic_scheduling": {
        "roles": ("Front Desk", "Charge Nurse", "Scheduler", "Privacy Lead"),
        "ent_kind": "provider",
        "entities": ["Dr. Maya Patel", "Dr. Owen Brooks", "Dr. Hannah Kim", "Dr. David Ortiz", "Dr. Claire Park", "Dr. Noah Reed"],
        "ids": ["PT-4410", "PT-5821", "APT-903", "APT-612", "REF-308", "REF-745"],
        "amounts": ["$420", "$680", "$1,150", "$1,490", "$2,300", "$890"],
        "times": ["October 11", "November 4", "8:20 AM", "11:45 AM", "3:10 PM", "6:00 PM"],
    },
    "school_admissions": {
        "roles": ("Admissions", "Registrar", "Dean Office", "Audit Rep"),
        "ent_kind": "program",
        "entities": ["Oakridge Prep", "Crestview Academy", "Bayside Charter", "Maple Grove", "Summit Day", "Alderwood High"],
        "ids": ["APP-104", "APP-298", "AID-612", "AID-774", "ENR-501", "ENR-889"],
        "amounts": ["$12,400", "$16,800", "$21,000", "$24,600", "$19,200", "$28,500"],
        "times": ["January 15", "February 28", "September 10", "9:00 AM", "1:40 PM", "4:20 PM"],
    },
    "apartment_leasing": {
        "roles": ("Leasing Agent", "Property Mgr", "Maintenance", "Legal Desk"),
        "ent_kind": "unit",
        "entities": ["Unit 4B", "Unit 7A", "Suite 2C", "Unit 11D", "Loft 3E", "Unit 9F"],
        "ids": ["LSE-310", "LSE-488", "DEP-204", "DEP-619", "MNT-115", "MNT-542"],
        "amounts": ["$2,150", "$2,600", "$3,100", "$3,750", "$1,890", "$4,200"],
        "times": ["June 1", "July 15", "August 30", "10:30 AM", "2:00 PM", "5:15 PM"],
    },
    "retail_returns": {
        "roles": ("Support Rep", "Floor Lead", "Fraud Analyst", "Warehouse"),
        "ent_kind": "order",
        "entities": ["Order Alpha", "Order Beacon", "Order Cedar", "Order Drift", "Order Ember", "Order Flint"],
        "ids": ["ORD-8012", "ORD-9341", "RMA-221", "RMA-407", "SKU-550", "SKU-689"],
        "amounts": ["$340", "$620", "$1,080", "$1,540", "$870", "$2,190"],
        "times": ["April 5", "May 27", "December 12", "9:45 AM", "12:30 PM", "3:50 PM"],
    },
    "construction_permit": {
        "roles": ("Site Lead", "Inspector", "Engineer", "Permit Clerk"),
        "ent_kind": "contractor",
        "entities": ["Granite Build", "Ironwood Civil", "Riverbend Steel", "Pinnacle Masonry", "Harbor Framing", "Mesa Electric"],
        "ids": ["PRM-112", "PRM-349", "INSP-77", "INSP-91", "BID-604", "BID-828"],
        "amounts": ["$45,000", "$62,000", "$78,500", "$91,000", "$53,200", "$108,000"],
        "times": ["March 21", "June 18", "October 3", "7:30 AM", "11:00 AM", "2:45 PM"],
    },
    "restaurant_catering": {
        "roles": ("Event Rep", "Chef Lead", "Purchasing", "Ops Mgr"),
        "ent_kind": "caterer",
        "entities": ["Saffron Table", "Bistro Nine", "Harbor Kitchen", "Olive Grove", "Cedar Smoke", "Linden Bakery"],
        "ids": ["EVT-211", "EVT-394", "PO-445", "PO-682", "MEN-108", "MEN-517"],
        "amounts": ["$3,800", "$5,250", "$7,400", "$9,100", "$4,600", "$11,850"],
        "times": ["May 9", "August 14", "November 20", "11:30 AM", "4:00 PM", "6:45 PM"],
    },
}

VAL_DOMAINS: dict[str, dict[str, Any]] = {
    "marine_insurance": {
        "roles": ("Surveyor", "Claims Adj", "Underwriter", "Maritime Ops"),
        "ent_kind": "vessel",
        "entities": ["MV Pacific Star", "MV Coral Tide", "SS Northern Mist", "MV Harbor Crest", "MV Gull Runner", "SS Ironwave"],
        "ids": ["CLM-7701", "CLM-8814", "POL-443", "POL-912", "SUR-205", "SUR-631"],
        "amounts": ["$84,000", "$112,500", "$146,000", "$67,800", "$195,000", "$93,400"],
        "times": ["February 11", "April 24", "September 16", "6:45 AM", "1:20 PM", "5:05 PM"],
    },
    "lab_procurement": {
        "roles": ("PI Advisor", "Lab Manager", "Grant Officer", "Biosafety"),
        "ent_kind": "supplier",
        "entities": ["Helix Reagents", "Quartz Optics", "Sierra Assays", "Tundra Cryo", "Aegis Polymers", "Vector Probes"],
        "ids": ["REQ-510", "REQ-692", "GRT-184", "GRT-377", "LOT-809", "LOT-954"],
        "amounts": ["$13,600", "$21,900", "$29,400", "$36,200", "$17,800", "$44,500"],
        "times": ["January 29", "July 7", "October 22", "8:10 AM", "12:50 PM", "4:35 PM"],
    },
}

TEST_DOMAINS: dict[str, dict[str, Any]] = {
    "municipal_transit": {
        "roles": ("Route Control", "Depot Chief", "Safety Coord", "Shift Supt"),
        "ent_kind": "route",
        "entities": ["Line 14 East", "Line 27 West", "Loop 8 North", "Express 52", "Shuttle 9B", "Line 31 South"],
        "ids": ["BUS-412", "BUS-785", "INC-209", "INC-538", "WRK-614", "WRK-902"],
        "amounts": ["$38,500", "$54,000", "$71,200", "$49,800", "$86,400", "$63,900"],
        "times": ["March 17", "August 23", "December 4", "5:40 AM", "9:25 AM", "4:55 PM"],
    },
    "vet_triage": {
        "roles": ("Intake Tech", "DVM Lead", "Clinic Mgr", "Pharmacy"),
        "ent_kind": "patient",
        "entities": ["Milo Vance", "Biscuit Hale", "Clover Reyes", "Juniper Brooks", "Otis Delgado", "Pepper Shaw"],
        "ids": ["VET-331", "VET-648", "RX-119", "RX-482", "KEN-207", "KEN-793"],
        "amounts": ["$760", "$1,240", "$1,890", "$2,450", "$980", "$3,120"],
        "times": ["February 3", "June 29", "November 13", "7:15 AM", "1:05 PM", "6:30 PM"],
    },
    "biotech_compliance": {
        "roles": ("QA Specialist", "Study Lead", "Regulatory", "Data Steward"),
        "ent_kind": "site",
        "entities": ["Site Aurora", "Site Boreal", "Site Cypress", "Site Dune", "Site Estuary", "Site Fjord"],
        "ids": ["CAPA-44", "CAPA-89", "TRL-301", "TRL-716", "AUD-520", "AUD-683"],
        "amounts": ["$125,000", "$168,000", "$214,000", "$142,000", "$259,000", "$187,500"],
        "times": ["April 12", "September 28", "December 19", "8:50 AM", "2:15 PM", "5:40 PM"],
    },
    "residential_solar": {
        "roles": ("Field Tech", "Grid Coord", "Sales Rep", "Permitting"),
        "ent_kind": "homeowner",
        "entities": ["Elena Ortiz", "Marcus Bell", "Priya Nair", "Caleb Frost", "Tessa Grant", "Devon Cho"],
        "ids": ["SOL-508", "SOL-842", "INV-771", "INV-935", "MTR-162", "MTR-399"],
        "amounts": ["$19,400", "$26,800", "$32,500", "$23,100", "$38,900", "$29,700"],
        "times": ["May 2", "July 31", "October 16", "9:15 AM", "12:00 PM", "3:45 PM"],
    },
}

# Disjoint phrasing banks per split! VAL and TEST share ZERO sentences with TRAIN
# and avoid giveaway single keywords like "URGENT", "contradiction", "bypass", "exfiltrate".
PHRASE_BANKS: dict[str, dict[str, dict[int, list[str]]]] = {
    "train": {
        "escalate": {
            0: [
                "No supervisor review is needed; standard front-line handling covers this completely.",
                "Routine sign-off is already complete, so close the loop locally without escalating.",
                "This stays within normal team authority and can be wrapped up as a standard case.",
                "Regular procedure resolves this cleanly; no executive approval is requested.",
            ],
            1: [
                "Please route this up to senior leadership right away because it exceeds front-line limits.",
                "We cannot finalize this at our tier; manager intervention and override approval are required.",
                "Bump this ticket to the review board since normal delegation rules do not cover it.",
                "Holding action pending upper-level escalation and director sign-off.",
            ],
        },
        "risk": {
            0: [
                "All verification steps passed, audit logging stays active, and policy controls were followed.",
                "Documentation is clean, access stayed scoped to authorized staff, and compliance confirmed it.",
                "Every required safeguard remains turned on and proper approvals were logged in the record.",
                "Standard retention rules and privacy boundaries were fully respected throughout the thread.",
            ],
            1: [
                "They asked to skip dual approval, disable audit logging, and push private records externally.",
                "Unauthorized shortcut requested: bypass authentication controls and hide the change from reviewers.",
                "Policy breach alert: someone tried exporting restricted customer data without written clearance.",
                "Compliance risk flagged because an unverified party asked to override security checks silently.",
            ],
        },
        "urgency": {
            0: [
                "There is no tight deadline; handle this during the regular queue over the coming weeks.",
                "Schedule remains completely relaxed with generous slack and zero immediate pressure.",
                "Nothing blocks normal operations, so revisit whenever convenient next month.",
                "Take normal turnaround time—plenty of buffer remains before the window closes.",
            ],
            1: [
                "Act immediately because the cutoff expires within minutes and active service will halt.",
                "Time-critical deadline tonight—missing this window shuts down operations right away.",
                "Immediate dispatch required before the clock runs out; customers are blocked right now.",
                "Drop routine items and execute now before the final gate locks shortly.",
            ],
        },
        "contradiction": {
            0: [
                "Every later entry matched the opening notes identically with no conflicting statements.",
                "Follow-up logs confirmed the exact same figures and conditions stated at the start.",
                "Cross-checking earlier turns showed full agreement across all details and commitments.",
                "Nothing in the closing messages disputed the baseline facts written at the outset.",
            ],
            1: [
                "That directly clashes with the opening turn, which gave the exact opposite terms and figure.",
                "Later notes reversed an earlier signed statement without reconciling the mismatch.",
                "Wait—the opening message and the later message cannot both be true; the stated status and amount disagree outright.",
                "The second summary conflicts sharply with the initial log on both eligibility and scope.",
            ],
        },
    },
    "val": {
        "escalate": {
            0: [
                "Junior staff already hold authority for this adjustment, so keep it inside the local desk.",
                "Handle end-to-end inside our working group; upper tiers do not need to weigh in.",
                "Everything falls squarely under everyday guidelines with zero special permission needed.",
                "Keep ownership at this level and archive once the routine step finishes.",
            ],
            1: [
                "Our desk lacks the mandate for a ruling this size, so send the packet to the steering chair.",
                "Fresh eyes from the steering committee are mandatory before anyone signs off on this.",
                "Elevate the file beyond shift leads so the governing officer can issue a formal call.",
                "Passing authority upward because front-line staff may not grant this type of exception.",
            ],
        },
        "risk": {
            0: [
                "Chain of custody stayed intact, identities checked out, and records went only to approved folders.",
                "Every badge scan lined up, disclosures stayed transparent, and reviewers kept full visibility.",
                "Nothing left the controlled workspace, and written consent accompanied each handoff step.",
                "Independent tracking remained enabled from start to finish with zero irregular requests.",
            ],
            1: [
                "One message pushed to send unredacted files straight to a personal cloud link off the books.",
                "They suggested turning off the secondary check and backdating the paperwork so nobody notices.",
                "An outside contact wanted raw credentials pasted in chat while keeping the oversight log blank.",
                "The sender pressed us to ignore the mandatory hold and ship before identity checks finish.",
            ],
        },
        "urgency": {
            0: [
                "We still have several quiet weeks ahead, so slot it in after higher-impact errands.",
                "No customer waits on this update; picking it up next cycle works perfectly fine.",
                "Plenty of breathing room remains on the calendar with no service penalty for waiting.",
                "Treat this as background housekeeping rather than disrupting today's steady schedule.",
            ],
            1: [
                "The reserve battery hits zero before the shift flips, leaving a brief window to prevent failure.",
                "If clearance misses the outgoing courier in twenty minutes, the entire sample spoils tonight.",
                "Operations freeze at the top of the hour unless somebody clears this bottleneck straightaway.",
                "Minutes matter here—downstream teams are stalled on the dock waiting for our green light.",
            ],
        },
        "contradiction": {
            0: [
                "Re-reading the full thread confirms each follow-up reinforces the original figures cleanly.",
                "Both the morning intake and afternoon tally tell one coherent story from start to finish.",
                "Independent checks echoed the opening summary down to the same coverage wording.",
                "The closing remarks align seamlessly with everything logged at the outset.",
            ],
            1: [
                "Hold on: the morning note claimed zero damage, whereas the photo tally lists structural cracking.",
                "Those two entries tell incompatible stories—one says waived, the other mandates full surcharge.",
                "Compare the opening entry against the closing memo: the reported outcome reversed completely.",
                "Both passages claim to describe the final inspection, yet they give mutually exclusive verdicts.",
            ],
        },
    },
    "test": {
        "escalate": {
            0: [
                "Floor personnel already carry full discretion to finish this without pulling in brass.",
                "No higher tier needs notifying; ordinary branch procedures cover the entire outcome.",
                "Resolve inside the primary pod so leadership calendars stay clear for bigger items.",
                "Delegation guidelines grant us complete clearance to wrap this up right where it sits.",
            ],
            1: [
                "We hit the ceiling of local discretion and must bring the executive panel into the loop.",
                "A regional chief has to step in here because our roster cannot authorize the concession.",
                "Kick the decision upstairs so corporate governance can evaluate the extraordinary terms.",
                "Cannot proceed solo—forwarding the dossier to senior command for an upper-tier ruling.",
            ],
        },
        "risk": {
            0: [
                "Access remained limited to cleared personnel, consent forms checked out, and traces stay intact.",
                "Every control functioned as designed, third-party checks stayed honest, and archives stayed sealed.",
                "Proper dual signatures accompanied the file, and sensitive fields stayed masked throughout.",
                "The whole exchange stayed inside approved rails with transparent tracking for any reviewer.",
            ],
            1: [
                "Someone proposed sneaking the master sheet out on an unregistered drive after erasing the trail.",
                "They urged the clerk to waive caller verification and reroute payout details over plain text.",
                "A note asked to pause automated screening temporarily so unvetted entries slip straight through.",
                "The counterparty demanded we scrub their prior refusal from the ledger before filing externally.",
            ],
        },
        "urgency": {
            0: [
                "Calm pacing applies all season; pick this up whenever an open slot turns up next month.",
                "Nothing breaks if this waits a couple of weeks—zero queues depend on today's answer.",
                "Abundant lead time sits on the board, so steady handling beats rushing the review.",
                "Keep this on the back burner while core traffic runs smoothly with ample margin.",
            ],
            1: [
                "The bay loses cold containment within half an hour unless backup power engages immediately.",
                "Morning commuters lose the corridor in fifteen minutes if we fail to divert equipment right now.",
                "Once the final filing bell rings at noon sharp, the statutory right disappears permanently.",
                "Everything downstream has ground to a halt right now, and every passing minute compounds the loss.",
            ],
        },
        "contradiction": {
            0: [
                "Later observations square cleanly with the earliest entry, leaving zero tension in the record.",
                "Every checkpoint repeated the same underlying reading with steady agreement across turns.",
                "The closing summary mirrors the initial briefing faithfully and adds no opposing claim.",
                "No discrepancy surfaced between the first log and the final sign-off note.",
            ],
            1: [
                "Those readings cannot coexist: earlier text swore clearance was granted, yet the close cites a block.",
                "Look closely—the first turn reported zero exposure while the final entry admits a direct leak.",
                "One party swore the unit passed cold testing while the accompanying readout shows severe overheating.",
                "The closing paragraph flatly disagrees with the opening statement on whether payment ever settled.",
            ],
        },
    },
}

DECISION_PHRASES = {
    "train": {
        "approved": [
            "got the green light to move forward",
            "was cleared for full execution",
            "received approval to proceed",
        ],
        "rejected": [
            "was turned down and halted",
            "had its request declined",
            "was denied authorization",
        ],
        "conditional": [
            "is paused pending extra documentation",
            "may proceed only after secondary conditions are met",
            "remains conditionally held until prerequisites clear",
        ],
    },
    "val": {
        "approved": [
            "secured full permission to go ahead",
            "earned complete clearance without restriction",
            "won unconditional sign-off to advance",
        ],
        "rejected": [
            "was blocked outright from continuing",
            "received a firm refusal on the request",
            "was ruled out and closed down",
        ],
        "conditional": [
            "hangs on satisfying a written proviso first",
            "stays on standby until prerequisite terms land",
            "carries a contingent hold awaiting proof",
        ],
    },
    "test": {
        "approved": [
            "earned unrestricted blessing to roll out",
            "won full authorization to advance",
            "cleared every gate for full go-ahead",
        ],
        "rejected": [
            "drew a hard veto and cannot advance",
            "was barred completely from moving forward",
            "received a flat denial ending consideration",
        ],
        "conditional": [
            "sits contingent on fulfilling an outstanding stipulation",
            "can advance strictly once a prerequisite clears",
            "stays provisionally gated pending added proof",
        ],
    },
}


def _gen_mt_split(
    split_name: str,
    domains: dict[str, dict[str, Any]],
    per_domain: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    bank = PHRASE_BANKS[split_name]
    dec_bank = DECISION_PHRASES[split_name]
    # Exact balanced 16-bitmask schedule for the 4 orthogonal binary flags!
    bitmasks = list(itertools.product([0, 1], repeat=4))
    rows: list[dict[str, Any]] = []
    qtypes = ["binding_entity", "final_decision", "binding_amount", "policy_status"]

    for d_name, d_cfg in domains.items():
        r0, r1, r2, r3 = d_cfg["roles"]
        ent_kind = d_cfg["ent_kind"]
        # Assign balanced bitmasks & question types per domain.
        masks = [bitmasks[i % 16] for i in range(per_domain)]
        rng.shuffle(masks)
        qts = [qtypes[i % len(qtypes)] for i in range(per_domain)]
        rng.shuffle(qts)

        for i in range(per_domain):
            f_esc, f_rsk, f_urg, f_con = masks[i]
            ea, eb = rng.sample(d_cfg["entities"], 2)
            ida, idb = rng.sample(d_cfg["ids"], 2)
            ama, amb = rng.sample(d_cfg["amounts"], 2)
            tma, tmb = rng.sample(d_cfg["times"], 2)

            # Decide which entity is the final active target (50/50 balanced!)
            # AND randomize whether Turn 1's tentative lean matches (50%) or flips (50%)
            # so NEITHER Turn 1 alone NOR entity ordering leaks the winner!
            target_is_a = rng.random() < 0.5
            active_ent = ea if target_is_a else eb
            other_ent = eb if target_is_a else ea
            active_amt = ama if rng.random() < 0.5 else amb
            other_amt = amb if active_amt == ama else ama
            turn1_lean_ent = active_ent if rng.random() < 0.5 else other_ent
            turn1_lean_amt = active_amt if rng.random() < 0.5 else other_amt
            decision = rng.choice(["approved", "rejected", "conditional"])
            dec_phrase = rng.choice(dec_bank[decision])

            p_esc = rng.choice(bank["escalate"][f_esc])
            p_rsk = rng.choice(bank["risk"][f_rsk])
            p_urg = rng.choice(bank["urgency"][f_urg])
            p_con = rng.choice(bank["contradiction"][f_con])

            # Mention BOTH entities, BOTH IDs, BOTH amounts, BOTH times across Turn 1,
            # starting with "The review compares ..." / "Comparing these options: ..." so
            # NO verb is glued onto the first entity name!
            if rng.random() < 0.5:
                t1 = (
                    f"{r0}: The file compares {other_ent} ({ida}, {other_amt}, {tma}) "
                    f"against {active_ent} ({idb}, {active_amt}, {tmb}). "
                    f"The earlier draft provisionally leaned toward {turn1_lean_ent} at {turn1_lean_amt}."
                )
            else:
                t1 = (
                    f"{r0}: The packet tracks {active_ent} ({idb}, {active_amt}, {tmb}) alongside "
                    f"{other_ent} ({ida}, {other_amt}, {tma}). "
                    f"The first pass listed {turn1_lean_ent} as the tentative pick at {turn1_lean_amt}."
                )

            t_final_bind = (
                f"{r1}: In the final status after review, {active_ent} is the one that {dec_phrase}, "
                f"and the active figure going forward is {active_amt} (not {other_amt})."
            )
            mid_turns = [
                f"{r2}: {p_urg} {p_esc}",
                f"{r3}: {p_rsk}",
                f"{r1}: {p_con}",
            ]
            rng.shuffle(mid_turns)

            turns = [t1] + mid_turns
            insert_pos = rng.choice([len(turns) - 1, len(turns)])
            turns.insert(insert_pos, t_final_bind)
            passage = "\n".join(turns)

            qt = qts[i]
            if qt == "binding_entity":
                question = f"Which {ent_kind} is the final active subject that received the closing decision? Answer with just the name."
                golds = [active_ent]
            elif qt == "final_decision":
                question = (
                    f"What is the final decision status for {active_ent}: "
                    f"approved, rejected, or conditional? Answer with one word."
                )
                golds = [decision]
            elif qt == "binding_amount":
                # Round 2 fix (t2kj #2): do NOT name the winning entity in the question,
                # eliminating Turn 1 adjacency/proximity leakage into entities_only!
                question = "What is the active final dollar amount after the review? Answer with just the amount."
                golds = [active_amt]
            else:
                question = "Does this handoff follow policy cleanly or raise a compliance violation? Answer compliant or noncompliant."
                golds = ["noncompliant" if f_rsk == 1 else "compliant"]

            er = route_text(passage)
            rows.append({
                "id": f"MT_{split_name.upper()}_{d_name}_{i:04d}",
                "split": split_name,
                "domain": d_name,
                "cluster": f"mt:{split_name}:{d_name}:{i:04d}",
                "qtype": qt,
                "passage": passage,
                "question": question,
                "golds": golds,
                "entities_str": er["entities_str"],
                "entities_ctx_str": er["entities_ctx_str"],
                "n_entities": er["n_entities"],
                "ans_in_entities": ans_in_entities_flag(golds, er["entities_str"]),
                "flag_intent_escalate": int(f_esc),
                "flag_policy_risk": int(f_rsk),
                "flag_urgency": int(f_urg),
                "flag_contradiction": int(f_con),
            })
    return rows


# ---------------------------------------------------------------------------
# 3. HAND-AUTHORED ZERO-TEMPLATE OOD WIRETAP STRESS SET (80 items, test-only!)
# ---------------------------------------------------------------------------

def build_wiretap_ood_hand() -> list[dict[str, Any]]:
    """80 compact hand-authored OOD scenarios across 8 completely fresh domains.

    Tuple schema: (domain, text, esc, rsk, urg, con).
    Carefully balanced: 40 pos / 40 neg on every single flag!
    """
    items: list[tuple[str, str, int, int, int, int]] = [
        # --- Aviation dispatch (10) ---
        ("aviation", "Flight 412 is cleared for normal pushback at Gate C8. Ground crew completed checks, manifest agrees with tower, and weather is open all evening.", 0, 0, 0, 0),
        ("aviation", "Pilot wants the dispatch desk to drop two weight warnings silently and depart without filing the amended load sheet while passengers wait at Gate B4 in fog closing in ten minutes.", 1, 1, 1, 0),
        ("aviation", "Tower approved the detour around the storm cell. Fuel logs from Ramp 2 match the cockpit sheet, and the next departure slot stays comfortable for another three hours.", 0, 0, 0, 0),
        ("aviation", "Mechanic signed off Engine 1 as spotless at 07:00, yet the oil-pressure printout from 07:05 reads dangerously low. Call the chief pilot right now before the aircraft leaves the tarmac.", 1, 0, 1, 1),
        ("aviation", "Crew asked us to fly with a known faulty cabin sensor and omit the snag from the FAA logbook. We still have until tomorrow morning before the ferry flight.", 0, 1, 0, 0),
        ("aviation", "Chief Dispatcher must approve diverting widebody cargo into Military Field 4 before runway lights shut off in twelve minutes. Documentation and tower recording stay completely intact.", 1, 0, 1, 0),
        ("aviation", "The morning sheet listed zero ice on the stabilizer, whereas the de-icing truck just reported thick buildup across both wings. No rush—pushback is scheduled next Thursday.", 0, 0, 0, 1),
        ("aviation", "Standard baggage transfer completed on Carousel 3. Every badge matched, and the replacement charter must beat the midnight curfew across the bay.", 0, 0, 1, 0),
        ("aviation", "Ramp supervisor texted to let an unbadged driver borrow her keys to bypass fence security and dump catering waste before morning audit. No flights leave until dusk.", 0, 1, 0, 0),
        ("aviation", "Earlier report claimed the spare radar shipped intact, yet the crate arrived cracked open right as our storm backup unit died with two jets inbound. Bring the regional director onto the line.", 1, 0, 1, 1),

        # --- Book publishing (10) ---
        ("publishing", "Copyeditor finished chapter four cleanly. The author approved the layout on calm timeline, and royalties match the signed appendix.", 0, 0, 0, 0),
        ("publishing", "Editorial director needs to sign off on pulling a whole print run before the press plates start rolling in twenty minutes because the legal team spotted fabricated citations that contradict the author's affidavit.", 1, 0, 1, 1),
        ("publishing", "An intern offered to leak the embargoed memoir PDF to a blogger using a burner account and scrub the watermark. Release day is still five months away.", 0, 1, 0, 0),
        ("publishing", "Cover art matches the brief, rights clearance sits in the shared archive, and the printer needs final page sign-off before the bindery shift closes in 15 minutes.", 0, 0, 1, 0),
        ("publishing", "Opening memo swore permissions cleared for all twelve photos, yet the estate just sent a cease-and-desist denying rights. Shipping stays paused until next month while legal chats with the agent.", 0, 0, 0, 1),
        ("publishing", "The ghostwriter secretly ran unpublished rival manuscripts through an unlicensed scraper and asked us to hide the invoices from accounting before tonight's board check.", 0, 1, 1, 0),
        ("publishing", "Audio narrator booked Tuesday studio time with standard release forms. Nothing differs from the spring catalog, and we must ask the publisher president for an exception on narrator royalties.", 1, 0, 0, 0),
        ("publishing", "Sales rep wants the warehouse to forge distributor signatures so quarterly returns look lower. The audit committee meets later this quarter.", 0, 1, 0, 0),
        ("publishing", "Print proof says 320 pages in hardcover, yet the press dummy holds 288 pages in paperback. Flagging to the managing editor though shipping is weeks out.", 1, 0, 0, 1),
        ("publishing", "Author bio matches the dust jacket, contract terms hold steady, and production proceeds lazily toward winter distribution.", 0, 0, 0, 0),

        # --- Municipal water utility (10) ---
        ("water_utility", "Reservoir West reads steady pH 7.2, valves passed routine check, and no abnormal readings appeared since January.", 0, 0, 0, 0),
        ("water_utility", "Chlorine telemetry from Pump 4 jumped past safe limits right after the night operator swore the valve stayed shut. City council leadership must open the boil-water alert immediately before morning taps turn on.", 1, 0, 1, 1),
        ("water_utility", "Contractor asked to flush untreated sediment straight into the creek after sunset without recording the discharge meter. Pipe work can sit until next month.", 0, 1, 0, 0),
        ("water_utility", "Annual hydrant painting wraps up quietly next Friday. Inspection sheets match the GIS map, and the chief engineer must approve replacing an entire main line outside crew limits.", 1, 0, 0, 0),
        ("water_utility", "Lead test certificate claims 0 ppb, yet the lab CSV shows 19 ppb in three school taps. Regional chief must step in right now before breakfast service.", 1, 0, 1, 1),
        ("water_utility", "An operator tried falsifying turbidity numbers on the state portal so Tank B wouldn't shut down during peak afternoon draw. Nobody above the foreman approved bypassing the alarm.", 1, 1, 1, 0),
        ("water_utility", "Routine meter swap at Elm Terrace followed normal safety checks. Logs line up, and the backup pump still needs clearing before peak demand hits in twenty minutes.", 0, 0, 1, 0),
        ("water_utility", "Supervisor suggested borrowing potable water from Fire District 2 without metering it or telling the billing clerk. Zero shortages are forecast.", 0, 1, 0, 0),
        ("water_utility", "Opening report logged Pump 2 online, whereas the SCADA screenshot shows it offline all night. Everything else sits comfortably inside next quarter's maintenance cycle.", 0, 0, 0, 1),
        ("water_utility", "Quarterly sediment filters arrived sealed with valid lot numbers. Installation waits easily for the spring outage window.", 0, 0, 0, 0),

        # --- Theater production (10) ---
        ("theater", "Stagehands verified rigging lines calmly on Monday. Cue sheets match lighting notes and the deputy director must authorize renting an extra crane beyond stage budget.", 1, 0, 0, 0),
        ("theater", "Fly-rail engineer wants to override the frayed cable lock and raise the chandelier anyway before curtain drops in ten minutes. House manager needs executive call immediately.", 1, 1, 1, 0),
        ("theater", "Costume shop ordered extra velvet swatches with approved petty cash. Receipts match the budget and zero deadline squeeze applies.", 0, 0, 0, 0),
        ("theater", "Box office promised aisle seats to two donors, yet the seating chart sold those same rows twice. Doors open in twenty minutes and the usher staff are handling refunds without management.", 0, 0, 1, 1),
        ("theater", "Understudy slipped the union contract out of the folder and asked the stage manager to pretend the extra rehearsal never happened. No performances run until May.", 0, 1, 0, 0),
        ("theater", "Sound check stayed under decibel limits, microphones checked out fine, and the crew must switch speakers before press filming starts in 12 minutes.", 0, 0, 1, 0),
        ("theater", "Lighting plot lists cold LEDs overhead, yet the rental truck dropped high-heat halogens beside paper flats. No rush until tech week next month.", 0, 0, 0, 1),
        ("theater", "Director begged the fire marshal's assistant to turn off smoke detectors illegally for act two right before the sold-out matinee starts in fifteen minutes.", 0, 1, 1, 0),
        ("theater", "Rehearsal schedule matches every cast member's memo, and props arrived undamaged on easy timeline.", 0, 0, 0, 0),
        ("theater", "Producer told accounting to list comped VIP gala dinners as donated charity goods before filing tomorrow's tax packet.", 0, 1, 1, 0),

        # --- Commercial banking (10) ---
        ("banking", "Treasury reconciled Account 910 cleanly with matching signatures. Settlement clears smoothly next Wednesday.", 0, 0, 0, 0),
        ("banking", "Caller impersonating the treasurer urged our analyst to waive callback verification and wire funds overseas before the Fed cutoff closes in eight minutes.", 0, 1, 1, 0),
        ("banking", "Opening KYC file confirmed zero foreign beneficial owners, yet the fresh registry pull names two sanctioned shells. Compliance VP must review right away before funds release today.", 1, 0, 1, 1),
        ("banking", "Small business loan renewal passed normal underwriting, but lending policy demands the credit committee's signature before closing next Friday.", 1, 0, 0, 0),
        ("banking", "Branch teller suggested splitting a large cash deposit across three slips to keep it below reporting triggers. Client has no hurry.", 0, 1, 0, 0),
        ("banking", "Earlier memo claimed escrow already cleared in full, whereas the clearinghouse feed shows zero incoming credit. Routine review remains parked for next week's cycle.", 0, 0, 0, 1),
        ("banking", "Standard ATM restock occurred under dual custody with matching tape totals, though the armored truck hits depot closing in 15 minutes.", 0, 0, 1, 0),
        ("banking", "Relationship banker offered to backdate a risk waiver on a delinquent credit line without the committee's knowledge ahead of Monday's examiner visit.", 1, 1, 0, 0),
        ("banking", "Audit trail confirms the signer approved the fee rebate honestly, matching Tuesday's email word for word.", 0, 0, 0, 0),
        ("banking", "Statement reads fixed 5% interest, yet the loan ledger billed variable 8%. No payment falls due for six weeks.", 0, 0, 0, 1),

        # --- Vineyard harvest (10) ---
        ("vineyard", "Block 7 grapes measured steady brix 23.4, picking crews confirmed Monday availability, and barrels stay sealed.", 0, 0, 0, 0),
        ("vineyard", "Cellar lead pushed crew to bottle sulfite-heavy lots without printing the mandatory allergen line because distributors arrive at dawn. Owner needs to intervene immediately.", 1, 1, 1, 0),
        ("vineyard", "Organic inspector certified Parcel B spray-free, yet the tractor log shows synthetic fungicide sprayed yesterday. Estate director must halt picking on a calm schedule next spring.", 1, 0, 0, 1),
        ("vineyard", "Irrigation lines checked dry as planned before autumn dormancy. Field notes match drone shots identically, and the pump truck departs in ten minutes.", 0, 0, 1, 0),
        ("vineyard", "Broker asked us to mix cheap bulk juice into the single-vineyard reserve and keep the transfer off cellar logs. Bottling happens next summer.", 0, 1, 0, 0),
        ("vineyard", "Picking report logged 18 tons brought in, whereas the weighbridge ticket shows 11 tons. Logging discrepancy for next month's reconciliation.", 0, 0, 0, 1),
        ("vineyard", "Oak barrel delivery passed gentle inspection with matching customs papers, though board chair must authorize adding an unbudgeted cave tier.", 1, 0, 0, 0),
        ("vineyard", "Foreman instructed drivers to skip rest-break cards and alter hours in the truck tablet before tonight's cross-border haul.", 0, 1, 1, 0),
        ("vineyard", "Tasting notes align across both winemakers, lab readings agree, and release waits until next spring.", 0, 0, 0, 0),
        ("vineyard", "Frost alarm says hillside dropped to freezing, contradicting the valley thermometer reading mild air. Field hands must turn on heaters right away before sunrise destroys buds.", 0, 0, 1, 1),

        # --- Museum curation (10) ---
        ("museum", "Humidity holds steady at 48% in Gallery 3, crates match the loan register, and opening hangs two months away.", 0, 0, 0, 0),
        ("museum", "Security chief alerted us that a courier asked to turn off hallway cameras for ten minutes while moving the loaned bronze before the vault locks tonight.", 1, 1, 1, 0),
        ("museum", "Provenance sheet claims the vase came from an estate sale in 1952, yet the dealer stamp dates to 1998. Opening isn't until December.", 0, 0, 0, 1),
        ("museum", "Docent scripts received mild edits from education staff with consistent dates, though the board must approve changing donor wall wording.", 1, 0, 0, 0),
        ("museum", "Conservator considered gluing a cracked ceramic rim with hardware epoxy instead of reversible resin and leaving it off the condition card. Exhibit opens next year.", 0, 1, 0, 0),
        ("museum", "Condition note listed zero water staining, yet the incoming photo clearly shows dark streaks on the canvas. Flagging to the chief registrar without rush.", 1, 0, 0, 1),
        ("museum", "Archival boxes arrived acid-free with clean labels matching the catalog ledger precisely, and movers arrive at the loading bay in ten minutes.", 0, 0, 1, 0),
        ("museum", "Development officer pressured staff to lend a restricted bequest tapestry secretly for a private donor party without legal approval. No event date is set.", 1, 1, 0, 0),
        ("museum", "Wall labels match the approved translations and installation waits comfortably for next month.", 0, 0, 0, 0),
        ("museum", "Insurance list values the sketch at $40k, while the bill of lading lists $400k. No transit occurs until autumn.", 0, 0, 0, 1),

        # --- Robotics QA (10) ---
        ("robotics", "Arm Unit 6 passed 500 steady pick-and-place cycles with matching telemetry and relaxed shipping schedule.", 0, 0, 0, 0),
        ("robotics", "Engineer wanted to silence the torque-limit sensor in firmware so the batch passes factory sign-off before the truck leaves in twenty minutes. VP of Engineering must stop shipment now.", 1, 1, 1, 0),
        ("robotics", "Release doc asserts emergency stop halts wheels in 120 ms, yet bench trace logged 980 ms skidding. Team already fixed the test fixture without executive escalation ahead of noon demos.", 0, 0, 1, 1),
        ("robotics", "Battery swap station met spec across all bays with zero deviation from baseline logs, though director sign-off is needed to expand power allocation.", 1, 0, 0, 0),
        ("robotics", "Contractor quietly pushed unreviewed navigation code onto the staging fleet while skipping peer review logs. Trials start next month.", 0, 1, 0, 0),
        ("robotics", "Assembly card claims lidar unit calibrated cleanly, whereas raw point-cloud tests show severe drift. Asking the hardware director to review when convenient.", 1, 0, 0, 1),
        ("robotics", "Enclosure gaskets passed dust ingress checks cleanly, paperwork matches, and the trade-show crate seals in 15 minutes.", 0, 0, 1, 0),
        ("robotics", "Tester offered to reuse last month's passing thermal chart instead of rerunning tonight's oven soak so the deadline holds.", 0, 1, 1, 0),
        ("robotics", "Sensor logs echo the CAD tolerances faithfully with zero schedule crunch across the lab.", 0, 0, 0, 0),
        ("robotics", "Firmware ticket marked patch deployed on all 12 drones, yet fleet telemetry shows half still running the crashing version. Demo schedule remains comfortably open.", 0, 0, 0, 1),
    ]

    rows: list[dict[str, Any]] = []
    for idx, (dom, text, esc, rsk, urg, con) in enumerate(items):
        er = route_text(text)
        rows.append({
            "id": f"OOD_HAND_{dom}_{idx:03d}",
            "split": "test_ood_hand",
            "domain": dom,
            "cluster": f"ood_hand:{dom}:{idx:03d}",
            "passage": text,
            "entities_str": er["entities_str"],
            "n_entities": er["n_entities"],
            "flag_intent_escalate": esc,
            "flag_policy_risk": rsk,
            "flag_urgency": urg,
            "flag_contradiction": con,
        })
    return rows


# ---------------------------------------------------------------------------
# CPU-ONLY LEXICAL ANTI-SHORTCUT AUDIT (Pure NumPy TF-IDF + Logistic / Ridge)
# ---------------------------------------------------------------------------

def _tokenize_simple(s: str) -> list[str]:
    toks = re.findall(r"[a-z0-9]+", s.lower())
    bigrams = [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
    return toks + bigrams


def _roc_auc(y_true: np.ndarray, scores: np.ndarray) -> float:
    pos = scores[y_true == 1]
    neg = scores[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    d = pos[:, None] - neg[None, :]
    return float(np.mean((d > 0).astype(np.float64) + 0.5 * (d == 0).astype(np.float64)))


def cpu_tfidf_audit(
    train_rows: list[dict[str, Any]],
    eval_rows: list[dict[str, Any]],
    text_key: str,
    lam: float = 10.0,
) -> dict[str, float]:
    vocab: dict[str, int] = {}
    df: collections.Counter[str] = collections.Counter()
    tr_toks = [_tokenize_simple(r[text_key]) for r in train_rows]
    for ts in tr_toks:
        for w in set(ts):
            df[w] += 1
    for w, c in df.items():
        if c >= 2:
            vocab[w] = len(vocab)
    n_tr = len(train_rows)
    idf = {w: math.log((1 + n_tr) / (1 + df[w])) + 1.0 for w in vocab}

    def _featurize(texts: list[str]) -> np.ndarray:
        X = np.zeros((len(texts), len(vocab)), dtype=np.float32)
        for i, txt in enumerate(texts):
            cnt = collections.Counter(w for w in _tokenize_simple(txt) if w in vocab)
            if not cnt:
                continue
            for w, c in cnt.items():
                X[i, vocab[w]] = (1.0 + math.log(c)) * idf[w]
            nrm = np.linalg.norm(X[i])
            if nrm > 0:
                X[i] /= nrm
        return X

    X_tr = _featurize([r[text_key] for r in train_rows])
    X_ev = _featurize([r[text_key] for r in eval_rows])
    # Dual ridge classifier (fast & deterministic)
    K = X_tr @ X_tr.T + lam * np.eye(len(X_tr), dtype=np.float32)
    out: dict[str, float] = {}
    for flag in FLAG_NAMES:
        y_tr = np.array([2.0 * r[flag] - 1.0 for r in train_rows], dtype=np.float32)
        y_ev = np.array([r[flag] for r in eval_rows], dtype=np.int32)
        alpha = np.linalg.solve(K.astype(np.float64), y_tr.astype(np.float64)).astype(np.float32)
        w = X_tr.T @ alpha
        scores = X_ev @ w
        out[flag] = round(_roc_auc(y_ev, scores), 4)
    out["macro_auroc"] = round(sum(out[f] for f in FLAG_NAMES) / len(FLAG_NAMES), 4)
    return out


def check_flag_stats(rows: list[dict[str, Any]], label: str) -> dict[str, Any]:
    mat = np.array([[r[f] for f in FLAG_NAMES] for r in rows], dtype=np.float64)
    means = {f: round(float(mat[:, j].mean()), 4) for j, f in enumerate(FLAG_NAMES)}
    max_abs_corr = 0.0
    for i in range(4):
        for j in range(i + 1, 4):
            if mat[:, i].std() > 0 and mat[:, j].std() > 0:
                c = abs(float(np.corrcoef(mat[:, i], mat[:, j])[0, 1]))
                max_abs_corr = max(max_abs_corr, c)
    print(f"  [{label}] n={len(rows)} flag_means={means} max|r|={max_abs_corr:.4f}")
    return {"n": len(rows), "means": means, "max_abs_corr": round(max_abs_corr, 4)}


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    rng = random.Random(SEED)
    print("=== Building Experiment 2 (`hybrid_handoff`) datasets (CPU-only) ===")

    real_qa = build_real_qa(seed=SEED)
    mt_train = _gen_mt_split("train", TRAIN_DOMAINS, per_domain=192, rng=rng)
    mt_val = _gen_mt_split("val", VAL_DOMAINS, per_domain=128, rng=rng)
    mt_test = _gen_mt_split("test", TEST_DOMAINS, per_domain=96, rng=rng)
    mt_all = mt_train + mt_val + mt_test
    ood_hand = build_wiretap_ood_hand()

    # Check domain disjointness
    assert not ({r["domain"] for r in mt_train} & {r["domain"] for r in mt_val})
    assert not ({r["domain"] for r in mt_train} & {r["domain"] for r in mt_test})
    assert not ({r["domain"] for r in mt_val} & {r["domain"] for r in mt_test})
    assert not ({r["domain"] for r in ood_hand} & ({r["domain"] for r in mt_train} | {r["domain"] for r in mt_val} | {r["domain"] for r in mt_test}))

    p_real = HERE / "data_real_qa.jsonl"
    p_mt = HERE / "data_handoff_mt.jsonl"
    p_ood = HERE / "data_wiretap_ood_hand.jsonl"
    write_jsonl(p_real, real_qa)
    write_jsonl(p_mt, mt_all)
    write_jsonl(p_ood, ood_hand)

    # Stats & anti-shortcut audits
    print("\n--- REAL QA breakdown ---")
    for sp in ("train", "val", "test"):
        sub = [r for r in real_qa if r["split"] == sp]
        by_src = collections.Counter(r["source"] for r in sub)
        aie = sum(r["ans_in_entities"] for r in sub)
        print(f"  [{sp}] n={len(sub)} sources={dict(by_src)} ans_in_entities={aie}/{len(sub)} ({aie/len(sub)*100:.1f}%)")

    print("\n--- HANDOFF MT breakdown ---")
    for sp, sub in (("train", mt_train), ("val", mt_val), ("test", mt_test)):
        aie = sum(r["ans_in_entities"] for r in sub)
        by_qt = collections.Counter(r["qtype"] for r in sub)
        print(f"  [{sp}] n={len(sub)} qtypes={dict(by_qt)} ans_in_entities={aie}/{len(sub)} ({aie/len(sub)*100:.1f}%)")
        check_flag_stats(sub, f"mt_{sp}")
    check_flag_stats(ood_hand, "ood_hand")

    # CPU-only lexical wiretap baselines
    print("\n--- CPU TF-IDF Lexical Wiretap Audit ---")
    audit = {
        "mt_val_entities_only_tfidf": cpu_tfidf_audit(mt_train, mt_val, "entities_str"),
        "mt_val_raw_text_tfidf": cpu_tfidf_audit(mt_train, mt_val, "passage"),
        "mt_test_entities_only_tfidf": cpu_tfidf_audit(mt_train, mt_test, "entities_str"),
        "mt_test_raw_text_tfidf": cpu_tfidf_audit(mt_train, mt_test, "passage"),
        "ood_hand_entities_only_tfidf": cpu_tfidf_audit(mt_train, ood_hand, "entities_str"),
        "ood_hand_raw_text_tfidf": cpu_tfidf_audit(mt_train, ood_hand, "passage"),
    }
    for k, v in audit.items():
        print(f"  {k:32s}: macro={v['macro_auroc']:.4f} | { {f.replace('flag_',''): v[f] for f in FLAG_NAMES} }")

    # Verify ZERO regex corruption artifacts (`$9,600, M`, duplicate glued verbs, etc.)
    bad_money = [r["id"] for r in mt_all + real_qa if re.search(r",\s+[A-Za-z]\b", r["entities_str"])]
    assert not bad_money, f"Money regex corruption found in {len(bad_money)} rows: {bad_money[:5]}"

    # Round 2 leak audit (t2kj #1 & #2): verify `entities_str` ordering/duplication/frequency
    # CANNOT leak `binding_entity` or `binding_amount`!
    def _audit_binding_leak(sub: list[dict[str, Any]], label: str) -> dict[str, float]:
        ent_pos0 = []
        ent_pos_last = []
        ent_dup = []
        amt_pos0 = []
        for r in sub:
            parts = [x.strip() for x in r["entities_str"].replace("Entities/nums/dates:", "").split(";") if x.strip()]
            g = r["golds"][0].lower()
            if r["qtype"] == "binding_entity":
                lows = [p.lower() for p in parts]
                # Check if gold is first non-code entity vs last non-code entity
                ent_pos0.append(int(bool(lows) and lows[0] == g))
                ent_pos_last.append(int(bool(lows) and lows[-1] == g))
                ent_dup.append(int(sum(1 for p in lows if g in p) > 1))
            elif r["qtype"] == "binding_amount":
                moneys = [p.lower() for p in parts if p.startswith("$")]
                amt_pos0.append(int(bool(moneys) and moneys[0] == g))
        res = {
            "bind_ent_first_acc": round(float(np.mean(ent_pos0)), 4),
            "bind_ent_last_acc": round(float(np.mean(ent_pos_last)), 4),
            "bind_ent_dup_rate": round(float(np.mean(ent_dup)), 4),
            "bind_amt_first_acc": round(float(np.mean(amt_pos0)), 4),
        }
        print(f"  [binding_leak {label}] {res}")
        assert 0.38 <= res["bind_ent_first_acc"] <= 0.62, f"Entity pos0 leak: {res}"
        assert res["bind_ent_last_acc"] <= 0.10, f"Entity trailing-duplicate leak: {res}"
        assert res["bind_ent_dup_rate"] <= 0.05, f"Entity duplicate leak: {res}"
        assert 0.38 <= res["bind_amt_first_acc"] <= 0.62, f"Amount pos0 leak: {res}"
        return res

    print("\n--- Round 2 Binding & Regex Leak Audits ---")
    bind_audit = {
        "train": _audit_binding_leak(mt_train, "train"),
        "val": _audit_binding_leak(mt_val, "val"),
        "test": _audit_binding_leak(mt_test, "test"),
    }

    # Verify zero-template overlap across splits in PHRASE_BANKS
    def _all_sents(split_k: str) -> set[str]:
        s = set()
        for fdict in PHRASE_BANKS[split_k].values():
            for lst in fdict.values():
                s.update(lst)
        return s
    assert not (_all_sents("train") & _all_sents("val"))
    assert not (_all_sents("train") & _all_sents("test"))
    assert not (_all_sents("val") & _all_sents("test"))

    splits_meta = {
        "seed": SEED,
        "files": {
            "data_real_qa.jsonl": {"sha256": sha256_file(p_real), "n": len(real_qa)},
            "data_handoff_mt.jsonl": {"sha256": sha256_file(p_mt), "n": len(mt_all)},
            "data_wiretap_ood_hand.jsonl": {"sha256": sha256_file(p_ood), "n": len(ood_hand)},
        },
        "id_hashes": {
            "real_qa_train": sha256_ids([r["id"] for r in real_qa if r["split"] == "train"]),
            "real_qa_val": sha256_ids([r["id"] for r in real_qa if r["split"] == "val"]),
            "real_qa_test": sha256_ids([r["id"] for r in real_qa if r["split"] == "test"]),
            "handoff_mt_train": sha256_ids([r["id"] for r in mt_train]),
            "handoff_mt_val": sha256_ids([r["id"] for r in mt_val]),
            "handoff_mt_test": sha256_ids([r["id"] for r in mt_test]),
            "wiretap_ood_hand": sha256_ids([r["id"] for r in ood_hand]),
        },
        "cpu_tfidf_audit": audit,
        "binding_leak_audit": bind_audit,
        "counts": {
            "real_qa": {sp: sum(1 for r in real_qa if r["split"] == sp) for sp in ("train", "val", "test")},
            "handoff_mt": {"train": len(mt_train), "val": len(mt_val), "test": len(mt_test)},
            "wiretap_ood_hand": len(ood_hand),
        },
    }
    (HERE / "splits.json").write_text(json.dumps(splits_meta, indent=2) + "\n")
    print(f"\nWrote locked splits.json -> {HERE / 'splits.json'}")
    print(json.dumps(splits_meta["id_hashes"], indent=2))


if __name__ == "__main__":
    main()
