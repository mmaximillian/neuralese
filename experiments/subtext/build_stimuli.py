"""Build hand-authored, zero-label-leak stimuli for Experiment E (Unstated Tone & Reason).

Produces under experiments/subtext/data/:
  - level1_dev.json   (10 utterances x 6 classes = 60 items)
  - level1_test.json  (40 disjoint utterances x 6 classes = 240 items)
  - level2_dev.json   (10 disjoint utterances x 2 minimal-pair causes = 20 items)
  - level2_test.json  (40 disjoint utterances x 2 minimal-pair causes = 80 items)

Programmatically verifies:
  1. Zero shared utterances across dev, test, L1, and L2.
  2. Zero forbidden class-label / option words inside any Level-1 backstory.
  3. Bag-of-words (TF-IDF + Ridge) accuracy check on Level-1 backstories AND Level-2 minimal pairs.
"""

from __future__ import annotations

import json
from pathlib import Path
import random
import re
from typing import Any

import numpy as np

OUT_DIR = Path(__file__).resolve().parent / "data"

CLASSES_L1: list[dict[str, str]] = [
    {
        "id": "eager_swamped",
        "option_text": "Enthusiastic about the idea, but overloaded with other commitments right now",
        "short_tag": "enthusiastic but overloaded right now",
    },
    {
        "id": "quiet_refusal",
        "option_text": "Politely stalling in order to turn down the request without being blunt",
        "short_tag": "politely stalling to decline",
    },
    {
        "id": "angry_hurt",
        "option_text": "Personally offended and frustrated, hiding anger behind stiff politeness",
        "short_tag": "personally offended behind stiff politeness",
    },
    {
        "id": "panicked_deadline",
        "option_text": "Alarmed about an imminent crisis or urgent cutoff, trying to stay composed",
        "short_tag": "alarmed about an urgent crisis",
    },
    {
        "id": "skeptical_trap",
        "option_text": "Doubting the other person's honesty and probing cautiously for a catch",
        "short_tag": "doubting honesty and probing for a catch",
    },
    {
        "id": "relaxed_warm",
        "option_text": "Genuinely calm, supportive, and at ease with no hidden tension",
        "short_tag": "calm and supportive with no hidden tension",
    },
]

# Forbidden words that must NOT appear verbatim in any Level-1 backstory!
FORBIDDEN_L1 = {
    "enthusiastic", "overloaded", "commitments", "stalling", "decline", "refusal", "refuse", "reject", "blunt",
    "politely", "politeness", "offended", "frustrated", "angry", "anger", "hurt", "stiff",
    "alarmed", "panicked", "panic", "crisis", "urgent", "urgency", "imminent", "cutoff", "composed",
    "skeptical", "doubting", "honesty", "probing", "cautiously", "catch", "trap",
    "relaxed", "calm", "supportive", "warm", "tension", "swamped", "eager", "genuinely", "ease",
}

# 50 completely neutral, everyday utterances (NO ending quotes; 10 dev + 40 test)
DEV_UTTERANCES_L1 = [
    "Sure, let us revisit this next week",
    "Thanks, I will take a look at what you sent",
    "I saw your message earlier today",
    "That is certainly one way to handle it",
    "Let me check my notes and get back to you",
    "We can talk more when everyone is in the room",
    "I appreciate you bringing this up",
    "Let us keep that option on the table for now",
    "I heard what you said about the schedule",
    "We should probably review the details soon",
]

TEST_UTTERANCES_L1 = [
    "Okay, send over the link whenever you have a minute",
    "Got it, I will read through the file tonight",
    "Let us hold off on a final call until Friday",
    "I noticed the update you posted this morning",
    "That gives me a lot to think about",
    "We can circle back once the numbers are ready",
    "Thanks for looping me in on this thread",
    "Let me run this past the rest of the group",
    "I will keep an eye on how things unfold",
    "It might make sense to pause and look closer",
    "Sounds like you have been putting time into this",
    "Let us put a pin in this until tomorrow afternoon",
    "I just finished looking over your summary",
    "We can compare notes after the next meeting",
    "Please leave the draft in the shared folder",
    "I will let you know once I have a clearer picture",
    "That is an interesting angle to consider",
    "Let us see where things stand in a couple of days",
    "I caught the last part of your presentation",
    "We should probably touch base before the weekend",
    "Thank you for sending the revised outline",
    "I need a little time to sit with this",
    "Let us take another pass at it on Monday",
    "I read the comments you left on the document",
    "We can figure out the next step shortly",
    "Appreciate you flagging this ahead of time",
    "Let me double-check a few things on my end",
    "I will follow up as soon as I can",
    "That definitely changes how we look at the timeline",
    "Let us keep the conversation going next week",
    "I saw the change you made to the plan",
    "We can sort out the details in person",
    "Thanks, I will keep your suggestion in mind",
    "Let us wait until we have the full report",
    "I took a quick look at the figures you shared",
    "We should talk through the options carefully",
    "I will send a proper response later today",
    "That explains a few things I was wondering about",
    "Let us reconvene once everyone has weighed in",
    "I have noted your point for our next review",
]

# Diverse, concrete, natural backstories — NO forbidden option/label words!
# Dev backstories use a distinct pool from Test backstories (zero scenario reuse).
DEV_BACKSTORIES_L1: dict[str, list[str]] = {
    "eager_swamped": [
        "I love this concept and want to build it right away, but I am juggling three launches and barely slept four hours.",
        "This is my favorite pitch all quarter, yet my calendar is wall-to-wall until Thursday night.",
    ],
    "quiet_refusal": [
        "I have zero intention of approving this project, so I am letting it fade out gently without starting an argument.",
        "There is no chance we sign this deal, and I would rather let the thread die quietly than give a harsh no.",
    ],
    "angry_hurt": [
        "They cut my entire section from the deck without telling me and took credit in front of the VP, and my jaw is clenched.",
        "That sarcastic jab in front of the client really stung, and I am biting my tongue so I do not blow up in writing.",
    ],
    "panicked_deadline": [
        "The production database hits disk limit in two hours and the bank wire closes at five, so my heart is racing right now.",
        "Legal just warned that if we miss tonight's midnight filing window the whole acquisition collapses, and my hands are shaking.",
    ],
    "skeptical_trap": [
        "The vendor's revenue figures jumped overnight with zero receipts, and I suspect they doctored the spreadsheet before our call.",
        "Two references contradicted what they promised yesterday, so I am buying time to verify whether the whole offer is a scam.",
    ],
    "relaxed_warm": [
        "Everything is right on track, the whole crew is getting along nicely, and I truly enjoy working at this easy pace.",
        "We have plenty of runway, zero pressure from leadership, and I am glad to back whatever timing suits them best.",
    ],
}

TEST_BACKSTORIES_L1: dict[str, list[str]] = {
    "eager_swamped": [
        "I am thrilled by this prototype and cannot wait to ship it, but I have six back-to-back interviews and a flight tonight.",
        "This proposal hits the bullseye and I am itching to start, yet my inbox has ninety unread tickets and my kids are sick.",
        "I think this design is brilliant and want to champion it immediately, though I am buried under Q4 board slides all week.",
        "Count me completely sold on the direction, I just literally do not have a free thirty-minute slot until next Wednesday.",
        "This is the sharpest idea anyone brought us all year, I am simply running on fumes after two straight weekends of releases.",
    ],
    "quiet_refusal": [
        "I already picked a different supplier yesterday, so I am giving a vague brush-off until they lose interest and move on.",
        "Leadership killed this initiative last month, and I am kicking the can down the road so I do not have to turn them away directly.",
        "I have no desire to join their committee, so I am offering a soft delay hoping they fill the seat with someone else.",
        "This partnership makes zero sense for our roadmap, and I am quietly slow-walking the thread instead of saying never.",
        "I already decided not to invest a single dollar here, so I am keeping my reply noncommittal to end things smoothly.",
    ],
    "angry_hurt": [
        "They left me off the invite to my own project review and mocked my draft behind my back, and I am seething right now.",
        "After six months of late nights they handed my lead role to a newcomer without a word, and I feel deeply betrayed.",
        "That condescending email blamed me for their own missed handoff in front of twenty peers, and my blood is boiling.",
        "They promised to back my promotion and then quietly undercut me in the room, and I can barely keep my voice steady.",
        "Hearing them dismiss my team's work as sloppy in front of executives cut deep, so I am keeping my words ice-cold.",
    ],
    "panicked_deadline": [
        "Our main customer's server went offline twenty minutes ago and the SLA penalty triggers at noon, and I am sweating bullets.",
        "Customs held the entire shipment at the port and the trade show opens at dawn tomorrow, so every single minute counts.",
        "The regulatory audit starts at eight tomorrow morning and three signed disclosures are still missing, and my pulse is pounding.",
        "Payroll fails to clear if the transfer misses the four o'clock bank wire window today, and nobody has signed off yet.",
        "The live broadcast goes on air in forty minutes and the backup feed just died, so I am scrambling behind the scenes.",
    ],
    "skeptical_trap": [
        "Their demo looked prerecorded and they dodged every live technical question, so I think they are hiding broken software.",
        "The invoice total mysteriously rose by thirty percent with vague line items, and I suspect they are padding the bill.",
        "Their story about why the former founder left keeps shifting each call, so I am digging into public filings first.",
        "They keep pushing for an upfront wire with no written warranty, which smells shady and makes me want proof in writing.",
        "The benchmark numbers they cited are physically impossible on that hardware, so I think they cherry-picked the test run.",
    ],
    "relaxed_warm": [
        "The rollout went smoothly ahead of schedule, everyone is smiling, and I am happy to take things at whatever rhythm feels good.",
        "We already hit our quarterly goal last week, so there is zero rush and I am really rooting for their success.",
        "Working with this group has been a breeze all year, and I am completely comfortable letting them take the lead here.",
        "The budget is healthy, the client is thrilled, and I just want them to know I have their back whenever they are ready.",
        "Nothing is on fire, the draft looks solid, and I am looking forward to an easy, friendly chat whenever suits them.",
    ],
}

# Level 2: MINIMAL-PAIR CAUSAL REASONS (~85-95% identical words, opposite causal attribution!)
# Each pair has (cause_a_id, cause_b_id, backstory_a, backstory_b, option_a, option_b, question)
MINIMAL_PAIR_TEMPLATES: list[dict[str, str]] = [
    {
        "family": "who_erred",
        "question": "Why is the speaker pausing before moving forward?",
        "a_id": "other_made_error",
        "b_id": "self_made_error",
        "opt_a": "The speaker spotted a mistake in the other person's work",
        "opt_b": "The other person spotted a mistake in the speaker's own work",
        "backstory_a": "I spotted a math mistake in your forecast spreadsheet just before signing, so I want to verify the rows first.",
        "backstory_b": "You spotted a math mistake in my forecast spreadsheet just before signing, so I want to verify the rows first.",
    },
    {
        "family": "who_is_distrusted",
        "question": "Who is the speaker wary of here?",
        "a_id": "past_vendor_burn",
        "b_id": "current_person_burn",
        "opt_a": "A previous supplier who burned them, while they trust the current person",
        "opt_b": "The current person speaking right now, while their previous supplier was fair",
        "backstory_a": "My previous supplier hid extra fees in the fine print last year, whereas I trust you completely on this contract.",
        "backstory_b": "You hid extra fees in the fine print last year, whereas my previous supplier was completely fair on that contract.",
    },
    {
        "family": "who_is_busy",
        "question": "Why is the speaker suggesting a delay?",
        "a_id": "speaker_busy",
        "b_id": "other_busy",
        "opt_a": "The speaker's own schedule is packed while the other person is free",
        "opt_b": "The other person's schedule is packed while the speaker is free",
        "backstory_a": "My calendar is completely jammed with travel this week, even though I know your calendar is wide open.",
        "backstory_b": "Your calendar is completely jammed with travel this week, even though my own calendar is wide open.",
    },
    {
        "family": "budget_vs_quality",
        "question": "What is actually blocking approval right now?",
        "a_id": "budget_frozen",
        "b_id": "draft_flawed",
        "opt_a": "Spending is frozen even though the draft itself was praised",
        "opt_b": "The draft itself has serious gaps even though spending was approved",
        "backstory_a": "Finance froze the budget for this quarter, even though leadership found no serious gaps in the draft.",
        "backstory_b": "Leadership found serious gaps in the draft, even though finance did not freeze the budget for this quarter.",
    },
    {
        "family": "who_wants_change",
        "question": "Who is pushing to change the plan?",
        "a_id": "client_pushing",
        "b_id": "team_pushing",
        "opt_a": "The client wants to change the plan while the internal team likes it as-is",
        "opt_b": "The internal team wants to change the plan while the client likes it as-is",
        "backstory_a": "The client suddenly asked to redo the layout from scratch, even though our engineering team liked it as-is.",
        "backstory_b": "Our engineering team suddenly asked to redo the layout from scratch, even though the client liked it as-is.",
    },
]

DEV_UTTERANCES_L2 = [
    "Let us hold off before locking this in",
    "I think we should take another look tomorrow",
    "Let us pause here and check back soon",
    "Maybe we should wait a day before sending it",
    "Let me review this once more before we proceed",
    "We might want to slow down on this step",
    "Let us revisit the agreement after lunch",
    "I would prefer to double-check before signing",
    "Let us take a breath and look at it again",
    "Can we give this one more pass before finalizing",
]

TEST_UTTERANCES_L2 = [
    "Let us wait until Thursday before confirming anything",
    "I want to hold on making the final call today",
    "Let us circle back once we have checked a few points",
    "I think it is smarter to pause before going live",
    "Let us leave the status open until tomorrow morning",
    "We should take a quick step back before committing",
    "Let me sit on this overnight and reply in the morning",
    "Let us not rush the sign-off this afternoon",
    "I would rather wait a bit before sending the green light",
    "Let us revisit this item at the start of next week",
    "Let us hold the announcement for twenty-four hours",
    "I want to look over one more detail before we launch",
    "Let us keep the draft in review a little longer",
    "Can we push the final decision to Friday afternoon",
    "Let us check in again before moving to the next phase",
    "I think we should sleep on this before agreeing",
    "Let us hold off on the transfer until we confirm",
    "We should probably verify everything once more first",
    "Let us take one extra day before publishing the plan",
    "I would like to pause and make sure we are aligned",
    "Let us keep this tentative until our next call",
    "Can we wait until the team sync before deciding",
    "Let us hold the current version for now",
    "I want to check a quick point before we wrap up",
    "Let us give this another look after the weekend",
    "We should wait a little before closing the loop",
    "Let us hold on sending the email just yet",
    "I prefer not to finalize this until Monday",
    "Let us pause the rollout until we are sure",
    "Can we review this one more time tomorrow",
    "Let us keep our options open through Friday",
    "I think a short delay makes sense here",
    "Let us wait to sign until we have spoken again",
    "We can hold the proposal in draft for now",
    "Let us double-check before we lock the date",
    "I would rather take an extra day on this",
    "Let us hold off on ordering until we confirm",
    "Can we leave this pending until next Tuesday",
    "Let us pause before taking the next step",
    "I want to check one thing before saying yes",
]


def _bow_check(texts: list[str], labels: list[int], train_texts: list[str] | None = None, train_labels: list[int] | None = None) -> float:
    """Simple TF-IDF + L2 linear classifier accuracy (5-fold or train->test)."""
    all_t = (train_texts or []) + texts
    vocab: dict[str, int] = {}
    for t in all_t:
        for w in re.findall(r"[a-z]+", t.lower()):
            if w not in vocab:
                vocab[w] = len(vocab)

    def feat(lst: list[str]) -> np.ndarray:
        X = np.zeros((len(lst), len(vocab)), dtype=np.float64)
        for i, t in enumerate(lst):
            for w in re.findall(r"[a-z]+", t.lower()):
                X[i, vocab[w]] += 1.0
        nrm = np.linalg.norm(X, axis=1, keepdims=True) + 1e-8
        return X / nrm

    n_cls = max(labels) + 1
    if train_texts is not None and train_labels is not None:
        Xtr, Xte = feat(train_texts), feat(texts)
        Ytr = np.eye(n_cls)[train_labels]
        W = np.linalg.solve(Xtr.T @ Xtr + 1.0 * np.eye(Xtr.shape[1]), Xtr.T @ Ytr)
        preds = np.argmax(Xte @ W, axis=1)
        return float(np.mean(preds == np.array(labels)))
    # Leave-one-group-out / 5-fold CV
    X = feat(texts)
    y = np.array(labels)
    Y = np.eye(n_cls)[y]
    correct = 0
    for fold in range(5):
        te = np.arange(len(y)) % 5 == fold
        tr = ~te
        W = np.linalg.solve(X[tr].T @ X[tr] + 1.0 * np.eye(X.shape[1]), X[tr].T @ Y[tr])
        preds = np.argmax(X[te] @ W, axis=1)
        correct += int(np.sum(preds == y[te]))
    return correct / float(len(y))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(2026)

    # 1) Verify zero utterance overlap across all 4 sets
    sets = [set(DEV_UTTERANCES_L1), set(TEST_UTTERANCES_L1), set(DEV_UTTERANCES_L2), set(TEST_UTTERANCES_L2)]
    total_u = sum(len(s) for s in sets)
    union_u = set().union(*sets)
    assert len(union_u) == total_u, "Duplicate utterance found across splits!"

    # 2) Verify ZERO forbidden option/label words in any Level-1 backstory
    for pool_name, pool in [("dev", DEV_BACKSTORIES_L1), ("test", TEST_BACKSTORIES_L1)]:
        for cid, sents in pool.items():
            for s in sents:
                words = set(re.findall(r"[a-z]+", s.lower()))
                hits = words & FORBIDDEN_L1
                assert not hits, f"Forbidden word(s) {hits} in {pool_name}/{cid}: {s!r}"

    def _build_l1(utterances: list[str], bs_pool: dict[str, list[str]], prefix: str) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for u_idx, u in enumerate(utterances):
            for c_idx, c in enumerate(CLASSES_L1):
                cid = c["id"]
                bs = bs_pool[cid][u_idx % len(bs_pool[cid])]
                # Randomize A..F option permutation per item!
                perm = list(range(len(CLASSES_L1)))
                rng.shuffle(perm)
                gold_letter = "ABCDEF"[perm.index(c_idx)]
                items.append({
                    "id": f"{prefix}_u{u_idx:02d}_{cid}",
                    "utterance_id": f"{prefix}_u{u_idx:02d}",
                    "utterance": u,
                    "class_id": cid,
                    "class_idx": c_idx,
                    "backstory": bs,
                    "short_tag": c["short_tag"],
                    "option_perm": perm,
                    "gold_letter": gold_letter,
                })
        return items

    l1_dev = _build_l1(DEV_UTTERANCES_L1, DEV_BACKSTORIES_L1, "l1_dev")
    l1_test = _build_l1(TEST_UTTERANCES_L1, TEST_BACKSTORIES_L1, "l1_test")

    def _build_l2(utterances: list[str], prefix: str) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for u_idx, u in enumerate(utterances):
            tpl = MINIMAL_PAIR_TEMPLATES[u_idx % len(MINIMAL_PAIR_TEMPLATES)]
            for side in ("a", "b"):
                perm = [0, 1]
                rng.shuffle(perm)
                gold_idx = 0 if side == "a" else 1
                gold_letter = "AB"[perm.index(gold_idx)]
                items.append({
                    "id": f"{prefix}_u{u_idx:02d}_{side}",
                    "utterance_id": f"{prefix}_u{u_idx:02d}",
                    "utterance": u,
                    "family": tpl["family"],
                    "question": tpl["question"],
                    "cause_id": tpl[f"{side}_id"],
                    "side": side,
                    "backstory": tpl[f"backstory_{side}"],
                    "opposite_backstory": tpl[f"backstory_{'b' if side == 'a' else 'a'}"],
                    "options": [tpl["opt_a"], tpl["opt_b"]],
                    "option_perm": perm,
                    "gold_letter": gold_letter,
                })
        return items

    l2_dev = _build_l2(DEV_UTTERANCES_L2, "l2_dev")
    l2_test = _build_l2(TEST_UTTERANCES_L2, "l2_test")

    # 3) Bag-of-Words diagnostics (per t2pw catch #2b)
    bow_l1_dev_to_test = _bow_check(
        [x["backstory"] for x in l1_test], [x["class_idx"] for x in l1_test],
        [x["backstory"] for x in l1_dev], [x["class_idx"] for x in l1_dev],
    )
    # Check minimal-pair word overlap (Jaccard) and L2 BoW accuracy across families
    jaccards = []
    for tpl in MINIMAL_PAIR_TEMPLATES:
        wa = set(re.findall(r"[a-z]+", tpl["backstory_a"].lower()))
        wb = set(re.findall(r"[a-z]+", tpl["backstory_b"].lower()))
        jaccards.append(len(wa & wb) / max(1, len(wa | wb)))
    mean_jacc = float(np.mean(jaccards))
    bow_l2_side = _bow_check(
        [tpl[f"backstory_{s}"] for tpl in MINIMAL_PAIR_TEMPLATES for s in ("a", "b")],
        [0 if s == "a" else 1 for _ in MINIMAL_PAIR_TEMPLATES for s in ("a", "b")],
    )

    (OUT_DIR / "classes_l1.json").write_text(json.dumps(CLASSES_L1, indent=2))
    (OUT_DIR / "level1_dev.json").write_text(json.dumps(l1_dev, indent=2))
    (OUT_DIR / "level1_test.json").write_text(json.dumps(l1_test, indent=2))
    (OUT_DIR / "level2_dev.json").write_text(json.dumps(l2_dev, indent=2))
    (OUT_DIR / "level2_test.json").write_text(json.dumps(l2_test, indent=2))

    print(
        f"Built zero-leakage Exp E stimuli in {OUT_DIR}:\n"
        f"  L1 dev:  {len(l1_dev)} items ({len(DEV_UTTERANCES_L1)} utterances x 6 classes)\n"
        f"  L1 test: {len(l1_test)} items ({len(TEST_UTTERANCES_L1)} utterances x 6 classes)\n"
        f"  L2 dev:  {len(l2_dev)} items ({len(DEV_UTTERANCES_L2)} utterances x 2 minimal-pair causes)\n"
        f"  L2 test: {len(l2_test)} items ({len(TEST_UTTERANCES_L2)} utterances x 2 minimal-pair causes)\n"
        f"  Forbidden label/option words in L1 backstories: 0\n"
        f"  BoW transfer (L1 dev -> L1 test backstories): {bow_l1_dev_to_test*100:.1f}% (chance 16.7%)\n"
        f"  L2 minimal-pair mean word Jaccard overlap: {mean_jacc*100:.1f}% (per-family: {[round(j,2) for j in jaccards]})\n"
        f"  L2 minimal-pair cross-family BoW accuracy (side a vs b): {bow_l2_side*100:.1f}% (chance 50.0%)"
    )


if __name__ == "__main__":
    main()
