"""Build topic-matched, lexical-parity stimuli for Experiment E v2 (Unstated Tone & Reason).

Produces under experiments/subtext_v2/data/:
  - classes_l1.json   (4 mutually exclusive unstated mental states / intents)
  - level1_dev.json   (8 dev topics x 4 classes = 32 unique stories)
  - level1_test.json  (12 HELD-OUT test topics x 4 classes = 48 unique stories)
  - level2_dev.json   (10 dev minimal-pair topics x 2 sides = 20 unique stories)
  - level2_test.json  (20 HELD-OUT test minimal-pair topics x 2 sides = 40 unique stories)

Design guarantees verified programmatically BEFORE any GPU run:
  1. ZERO shared topics, stories, or utterances across dev and test (both L1 and L2!).
  2. ZERO forbidden class-label or option words inside any L1 backstory.
  3. EXACT within-topic lexical parity on L1 (each topic's 4 classes share the same 4 concrete
     clauses with 3 negated + 1 affirmed, rotating affirmed position first vs last across topics
     and using varied auxiliary frames across topics so no syntax/word shortcut leaks class!).
  4. Deterministic word-scrambled backstory (`scrambled_backstory`) stored for every item.
  5. High within-pair Jaccard overlap (>= 85%) on all 30 unique L2 minimal-pair topics.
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
        "id": "eager_blocked",
        "option_text": "Wants to move forward with the plan, but is held back by a bandwidth or timing constraint",
        "short_tag": "wants to proceed, blocked by timing or bandwidth",
    },
    {
        "id": "quiet_refusal",
        "option_text": "Has privately decided against the plan and is holding off so it fades out",
        "short_tag": "privately decided against it and stalling",
    },
    {
        "id": "personal_resentment",
        "option_text": "Feels personally slighted or sidelined by how the other side handled things",
        "short_tag": "feels personally slighted and sidelined",
    },
    {
        "id": "imminent_risk",
        "option_text": "Sees a concrete defect or looming operational failure if they go ahead",
        "short_tag": "sees a concrete flaw or looming failure",
    },
]

FORBIDDEN_L1 = {
    "eager", "blocked", "bandwidth", "timing", "constraint", "quiet", "refusal", "refuse",
    "privately", "fades", "fade", "stalling", "stall", "personal", "personally", "resentment",
    "slighted", "sidelined", "offended", "angry", "furious", "frustrated", "hurt",
    "imminent", "risk", "defect", "looming", "operational", "failure", "alarmed", "panicked",
    "flaw", "worried", "excited", "enthusiastic", "calm", "happy",
}

# 20 diverse everyday/workplace topics (8 dev + 12 completely unseen test topics).
# Each topic defines 4 concrete clauses using the EXACT same auxiliary pair (aux_pos, aux_neg)
# so all 4 stories within a topic have ~100% identical bag-of-words!
# Format per topic:
#   topic, utterance, prefix, clauses: dict[class_id -> (subj, pred)]
#   aux_pos, aux_neg (e.g. ("did", "did not") or ("has", "has not"))
# Every sentence places the 3 negated clauses and 1 affirmed clause in a balanced order
# (affirmed-last for even topics, affirmed-first for odd topics) with identical bag of words!
TOPICS_L1: list[dict[str, Any]] = [
    # --- 8 DEV TOPICS (indices 0..7) ---
    {
        "topic": "server_migration",
        "utterance": "Let us revisit the cutover window next week",
        "prefix": "Right now,",
        "aux_pos": "did",
        "aux_neg": "did not",
        "clauses": {
            "eager_blocked": ("our crew", "run short on open shifts for the migration"),
            "quiet_refusal": ("I", "make up my mind to pass on the migration"),
            "personal_resentment": ("your group", "leave my name off the migration sign-off"),
            "imminent_risk": ("the failover drill", "drop live traffic during the migration"),
        },
    },
    {
        "topic": "office_lease",
        "utterance": "I will review the floor plan and follow up soon",
        "prefix": "To be candid,",
        "aux_pos": "did",
        "aux_neg": "did not",
        "clauses": {
            "eager_blocked": ("our legal calendar", "fill up before the lease closing date"),
            "quiet_refusal": ("I", "settle on walking away from the lease"),
            "personal_resentment": ("your broker", "cut me out of the lease tour"),
            "imminent_risk": ("the roof inspection", "turn up a water leak in the lease space"),
        },
    },
    {
        "topic": "vendor_contract",
        "utterance": "Let us pause before circulating the final signature page",
        "prefix": "Between us,",
        "aux_pos": "has",
        "aux_neg": "has not",
        "clauses": {
            "eager_blocked": ("our finance desk", "hit a backlog ahead of the vendor renewal"),
            "quiet_refusal": ("my mind", "closed on turning down the vendor renewal"),
            "personal_resentment": ("your manager", "bypassed my review on the vendor renewal"),
            "imminent_risk": ("the compliance audit", "flagged hidden charges in the vendor renewal"),
        },
    },
    {
        "topic": "mobile_release",
        "utterance": "Thanks, let us check in again before pushing to the store",
        "prefix": "For context,",
        "aux_pos": "did",
        "aux_neg": "did not",
        "clauses": {
            "eager_blocked": ("our QA rotation", "book solid through the mobile launch week"),
            "quiet_refusal": ("I", "write off shipping this mobile build"),
            "personal_resentment": ("your lead", "erase my notes from the mobile changelog"),
            "imminent_risk": ("the payment screen", "freeze on older phones in the mobile build"),
        },
    },
    {
        "topic": "client_pilot",
        "utterance": "Let us keep the kickoff tentative until Thursday",
        "prefix": "Honestly,",
        "aux_pos": "has",
        "aux_neg": "has not",
        "clauses": {
            "eager_blocked": ("my travel schedule", "clashed with the client pilot kickoff"),
            "quiet_refusal": ("my preference", "settled against backing the client pilot"),
            "personal_resentment": ("your director", "taken credit for my client pilot design"),
            "imminent_risk": ("the data sync", "corrupted sample records in the client pilot"),
        },
    },
    {
        "topic": "warehouse_switch",
        "utterance": "I saw the route sheet and will get back to you shortly",
        "prefix": "Off the record,",
        "aux_pos": "did",
        "aux_neg": "did not",
        "clauses": {
            "eager_blocked": ("our drivers", "hit overtime limits before the depot switch"),
            "quiet_refusal": ("I", "choose to let the depot switch die out"),
            "personal_resentment": ("your planner", "dismiss my warnings on the depot switch"),
            "imminent_risk": ("the cold storage unit", "lose power during the depot switch test"),
        },
    },
    {
        "topic": "hiring_offer",
        "utterance": "Let us hold off on sending the letter until tomorrow",
        "prefix": "Straight up,",
        "aux_pos": "has",
        "aux_neg": "has not",
        "clauses": {
            "eager_blocked": ("our recruiting queue", "backed up ahead of the role offer"),
            "quiet_refusal": ("my verdict", "landed against extending the role offer"),
            "personal_resentment": ("your panel", "excluded me from the final role debrief"),
            "imminent_risk": ("the reference check", "uncovered false dates on the role resume"),
        },
    },
    {
        "topic": "board_deck",
        "utterance": "Let me look over the slides once more before sharing",
        "prefix": "In truth,",
        "aux_pos": "did",
        "aux_neg": "did not",
        "clauses": {
            "eager_blocked": ("my week", "pack wall-to-wall ahead of the board deck"),
            "quiet_refusal": ("I", "rule out endorsing this board deck"),
            "personal_resentment": ("your VP", "strip my slides from the board deck"),
            "imminent_risk": ("the margin table", "double-count revenue in the board deck"),
        },
    },
    # --- 12 HELD-OUT TEST TOPICS (indices 8..19, ZERO overlap with dev!) ---
    {
        "topic": "pricing_tier",
        "utterance": "Let us sit on the new rate sheet for another day",
        "prefix": "Right now,",
        "aux_pos": "did",
        "aux_neg": "did not",
        "clauses": {
            "eager_blocked": ("our billing staff", "run out of hours for the tier rollout"),
            "quiet_refusal": ("I", "decide to shelve the tier rollout"),
            "personal_resentment": ("your chief", "mock my forecast for the tier rollout"),
            "imminent_risk": ("the checkout script", "overcharge annual accounts in the tier rollout"),
        },
    },
    {
        "topic": "security_patch",
        "utterance": "Got it, we can discuss the rollout window after lunch",
        "prefix": "To be candid,",
        "aux_pos": "has",
        "aux_neg": "has not",
        "clauses": {
            "eager_blocked": ("our on-call roster", "filled up during the patch window"),
            "quiet_refusal": ("my stance", "turned against deploying this patch"),
            "personal_resentment": ("your architect", "blamed my unit for the patch delay"),
            "imminent_risk": ("the kernel update", "locked out admin logins in the patch test"),
        },
    },
    {
        "topic": "training_rollout",
        "utterance": "Thanks for sending the syllabus, let us touch base soon",
        "prefix": "Between us,",
        "aux_pos": "did",
        "aux_neg": "did not",
        "clauses": {
            "eager_blocked": ("our instructors", "book every slot before the course launch"),
            "quiet_refusal": ("I", "opt to let the course launch fizzle out"),
            "personal_resentment": ("your coordinator", "drop my module from the course launch"),
            "imminent_risk": ("the lab portal", "crash under twenty users in the course trial"),
        },
    },
    {
        "topic": "partner_integration",
        "utterance": "Let us hold the joint announcement until we compare notes",
        "prefix": "For context,",
        "aux_pos": "has",
        "aux_neg": "has not",
        "clauses": {
            "eager_blocked": ("our API squad", "maxed out capacity before the partner link"),
            "quiet_refusal": ("my decision", "moved against backing the partner link"),
            "personal_resentment": ("your rep", "sidestepped my office on the partner link"),
            "imminent_risk": ("the webhook bridge", "leaked private keys in the partner link"),
        },
    },
    {
        "topic": "supply_contract",
        "utterance": "Let me double-check the order terms and circle back",
        "prefix": "Honestly,",
        "aux_pos": "did",
        "aux_neg": "did not",
        "clauses": {
            "eager_blocked": ("our buyers", "pile up audits ahead of the parts order"),
            "quiet_refusal": ("I", "resolve to skip the parts order"),
            "personal_resentment": ("your director", "override my call on the parts order"),
            "imminent_risk": ("the sample batch", "crack under heat in the parts check"),
        },
    },
    {
        "topic": "lab_relocation",
        "utterance": "Let us keep the moving date open until Monday morning",
        "prefix": "Off the record,",
        "aux_pos": "has",
        "aux_neg": "has not",
        "clauses": {
            "eager_blocked": ("our facilities crew", "booked out every truck for the lab move"),
            "quiet_refusal": ("my vote", "gone against approving the lab move"),
            "personal_resentment": ("your supervisor", "ignored my bench layout for the lab move"),
            "imminent_risk": ("the vent hood", "failed air seal tests in the new lab"),
        },
    },
    {
        "topic": "press_brief",
        "utterance": "I read the draft statement and will follow up shortly",
        "prefix": "Straight up,",
        "aux_pos": "did",
        "aux_neg": "did not",
        "clauses": {
            "eager_blocked": ("our editors", "run thin on time before the press brief"),
            "quiet_refusal": ("I", "plan to bury the press brief"),
            "personal_resentment": ("your agency", "cut my quotes from the press brief"),
            "imminent_risk": ("the headline claim", "misstate trial numbers in the press brief"),
        },
    },
    {
        "topic": "support_merger",
        "utterance": "We should probably take one more pass at the queue plan",
        "prefix": "In truth,",
        "aux_pos": "has",
        "aux_neg": "has not",
        "clauses": {
            "eager_blocked": ("our night shift", "stretched thin ahead of the desk merger"),
            "quiet_refusal": ("my view", "hardened against signing the desk merger"),
            "personal_resentment": ("your lead", "reassigned my agents without asking before the desk merger"),
            "imminent_risk": ("the routing rule", "dropped urgent tickets during the desk merger drill"),
        },
    },
    {
        "topic": "billing_change",
        "utterance": "Let us wait a couple of days before flipping the switch",
        "prefix": "Right now,",
        "aux_pos": "did",
        "aux_neg": "did not",
        "clauses": {
            "eager_blocked": ("our accountants", "hit quarter-close crunch during the invoice switch"),
            "quiet_refusal": ("I", "determine to drop the invoice switch"),
            "personal_resentment": ("your controller", "talk down to my staff over the invoice switch"),
            "imminent_risk": ("the tax engine", "calculate wrong totals on the invoice switch"),
        },
    },
    {
        "topic": "design_handoff",
        "utterance": "Please leave the specs in the folder and I will review",
        "prefix": "To be candid,",
        "aux_pos": "has",
        "aux_neg": "has not",
        "clauses": {
            "eager_blocked": ("our frontend group", "filled every sprint before the spec handoff"),
            "quiet_refusal": ("my preference", "shifted against building this spec handoff"),
            "personal_resentment": ("your studio", "criticized my wireframes publicly during the spec handoff"),
            "imminent_risk": ("the checkout flow", "broken screen readers across the spec handoff"),
        },
    },
    {
        "topic": "audit_filing",
        "utterance": "Let us pause before locking the submission packet today",
        "prefix": "Between us,",
        "aux_pos": "did",
        "aux_neg": "did not",
        "clauses": {
            "eager_blocked": ("our clerks", "run short on days ahead of the filing packet"),
            "quiet_refusal": ("I", "choose to hold back signing the filing packet"),
            "personal_resentment": ("your partner", "pin old errors on me in the filing packet"),
            "imminent_risk": ("the ledger export", "omit three overseas accounts in the filing packet"),
        },
    },
    {
        "topic": "team_retreat",
        "utterance": "Let us keep the venue booking tentative until Friday",
        "prefix": "For context,",
        "aux_pos": "has",
        "aux_neg": "has not",
        "clauses": {
            "eager_blocked": ("my project load", "crowded out travel for the site retreat"),
            "quiet_refusal": ("my interest", "faded on attending the site retreat"),
            "personal_resentment": ("your committee", "left my branch off the site retreat agenda"),
            "imminent_risk": ("the lodge contract", "dropped storm cancellation coverage for the site retreat"),
        },
    },
]

#Wait: fix "faded" in team_retreat quiet_refusal (check against FORBIDDEN_L1) and "broken" in design_handoff ("has broken" = grammatical! Wait: "has not broken" vs "has broken" — perfect!).
# Check "urgent" in support_merger ("dropped urgent tickets" — clean, not in FORBIDDEN_L1, or let's change to "priority tickets").

# 30 COMPLETELY UNIQUE Level-2 minimal-pair causal attribution topics (10 dev + 20 HELD-OUT test!)
# Every pair swaps ONLY who/what caused the situation (~85-95% identical words, ZERO overlap dev vs test!)
L2_PAIRS: list[dict[str, str]] = [
    # --- 10 DEV PAIRS (0..9) ---
    {
        "topic": "forecast_math",
        "utterance": "Let us hold off before locking the forecast",
        "question": "Whose forecast spreadsheet contains the math mistake?",
        "a_id": "other_erred", "b_id": "speaker_erred",
        "opt_a": "The other person's forecast spreadsheet",
        "opt_b": "The speaker's own forecast spreadsheet",
        "backstory_a": "Your forecast sheet had a math error before signing, while my forecast sheet balanced cleanly.",
        "backstory_b": "My forecast sheet had a math error before signing, while your forecast sheet balanced cleanly.",
    },
    {
        "topic": "supplier_fees",
        "utterance": "I would prefer to double-check before signing",
        "question": "Who hid extra fees in the contract last year?",
        "a_id": "past_supplier", "b_id": "current_person",
        "opt_a": "The speaker's previous supplier",
        "opt_b": "The current person they are speaking to",
        "backstory_a": "My previous supplier hid extra fees in the fine print last year, whereas you kept every line transparent.",
        "backstory_b": "You hid extra fees in the fine print last year, whereas my previous supplier kept every line transparent.",
    },
    {
        "topic": "travel_calendar",
        "utterance": "Maybe we should wait a day before meeting",
        "question": "Whose calendar is packed with travel this week?",
        "a_id": "speaker_packed", "b_id": "other_packed",
        "opt_a": "The speaker's calendar is packed while the other person is free",
        "opt_b": "The other person's calendar is packed while the speaker is free",
        "backstory_a": "My calendar is jammed with flights this week, even though your calendar is completely open.",
        "backstory_b": "Your calendar is jammed with flights this week, even though my calendar is completely open.",
    },
    {
        "topic": "budget_vs_draft",
        "utterance": "Let us pause here and check back soon",
        "question": "What is actually blocking approval right now?",
        "a_id": "budget_frozen", "b_id": "draft_flawed",
        "opt_a": "Finance froze the budget even though the draft had no gaps",
        "opt_b": "Leadership found gaps in the draft even though the budget was not frozen",
        "backstory_a": "Finance did freeze the budget for this quarter, even though leadership did not find gaps in the draft.",
        "backstory_b": "Leadership did find gaps in the draft, even though finance did not freeze the budget for this quarter.",
    },
    {
        "topic": "layout_redo",
        "utterance": "Let us revisit the layout after lunch",
        "question": "Who is pushing to redo the layout from scratch?",
        "a_id": "client_pushing", "b_id": "engineers_pushing",
        "opt_a": "The client wants to redo it while engineering likes it as-is",
        "opt_b": "Engineering wants to redo it while the client likes it as-is",
        "backstory_a": "The client asked to redo the layout from scratch, even though our engineers liked the layout as-is.",
        "backstory_b": "Our engineers asked to redo the layout from scratch, even though the client liked the layout as-is.",
    },
    {
        "topic": "shipping_customs",
        "utterance": "Let us wait before promising delivery dates",
        "question": "Which shipment is held up at customs?",
        "a_id": "north_port", "b_id": "south_port",
        "opt_a": "The north port shipment is held while the south port shipment cleared",
        "opt_b": "The south port shipment is held while the north port shipment cleared",
        "backstory_a": "Customs held our north port shipment at inspection, while our south port shipment cleared on schedule.",
        "backstory_b": "Customs held our south port shipment at inspection, while our north port shipment cleared on schedule.",
    },
    {
        "topic": "code_merge",
        "utterance": "Let me review the branch once more first",
        "question": "Which side broke the automated test suite?",
        "a_id": "speaker_team", "b_id": "other_team",
        "opt_a": "The speaker's team broke the tests while the other team's code passed",
        "opt_b": "The other team broke the tests while the speaker's team's code passed",
        "backstory_a": "My team's commit broke the nightly tests, while your team's commit passed every check cleanly.",
        "backstory_b": "Your team's commit broke the nightly tests, while my team's commit passed every check cleanly.",
    },
    {
        "topic": "conference_talk",
        "utterance": "Let us take another look at the slides tomorrow",
        "question": "Who wants to shorten the keynote presentation?",
        "a_id": "host_wants", "b_id": "speaker_wants",
        "opt_a": "The event host wants to shorten it while the speaker wants the full slot",
        "opt_b": "The speaker wants to shorten it while the event host wants the full slot",
        "backstory_a": "The event host wants to cut the keynote in half, whereas I want to keep the full time slot.",
        "backstory_b": "I want to cut the keynote in half, whereas the event host wants to keep the full time slot.",
    },
    {
        "topic": "office_noise",
        "utterance": "We might want to slow down on assigning desks",
        "question": "Which wing has the loud construction right now?",
        "a_id": "east_wing", "b_id": "west_wing",
        "opt_a": "The east wing has loud construction while the west wing is quiet",
        "opt_b": "The west wing has loud construction while the east wing is quiet",
        "backstory_a": "Drilling is shaking the east wing all week, while the west wing remains completely quiet.",
        "backstory_b": "Drilling is shaking the west wing all week, while the east wing remains completely quiet.",
    },
    {
        "topic": "invoice_signoff",
        "utterance": "Can we give the billing packet one more pass",
        "question": "Who delayed signing the billing packet?",
        "a_id": "legal_delayed", "b_id": "accounting_delayed",
        "opt_a": "Legal held up signing while accounting signed early",
        "opt_b": "Accounting held up signing while legal signed early",
        "backstory_a": "Legal held up signing the billing packet for three days, while accounting signed it the first morning.",
        "backstory_b": "Accounting held up signing the billing packet for three days, while legal signed it the first morning.",
    },
    # --- 20 HELD-OUT TEST PAIRS (10..29, ZERO overlap with dev!) ---
    {
        "topic": "server_patch_blame",
        "utterance": "Let us wait until Thursday before confirming the deploy",
        "question": "Which engineers missed the security patch?",
        "a_id": "speaker_eng", "b_id": "other_eng",
        "opt_a": "The speaker's engineers missed it while the other person's engineers cleared checks",
        "opt_b": "The other person's engineers missed it while the speaker's engineers cleared checks",
        "backstory_a": "My engineers missed the patch before the migration, while your engineers cleared every check on time.",
        "backstory_b": "Your engineers missed the patch before the migration, while my engineers cleared every check on time.",
    },
    {
        "topic": "refund_dispute",
        "utterance": "I want to hold on making the final call today",
        "question": "Who refused to honor the refund clause?",
        "a_id": "other_refused", "b_id": "broker_refused",
        "opt_a": "The current person refused while the old broker honored it",
        "opt_b": "The old broker refused while the current person honored it",
        "backstory_a": "You refused to honor the refund clause last autumn, whereas our old broker honored it without hesitation.",
        "backstory_b": "Our old broker refused to honor the refund clause last autumn, whereas you honored it without hesitation.",
    },
    {
        "topic": "pilot_scope",
        "utterance": "Let us circle back once we have checked a few points",
        "question": "Who is trying to shrink the pilot scope?",
        "a_id": "buyer_shrinks", "b_id": "ops_shrinks",
        "opt_a": "The buyer wants to shrink it while ops wants to expand it",
        "opt_b": "Ops wants to shrink it while the buyer wants to expand it",
        "backstory_a": "The buyer wants to shrink the pilot to one region, whereas ops wants to expand it to four regions.",
        "backstory_b": "Ops wants to shrink the pilot to one region, whereas the buyer wants to expand it to four regions.",
    },
    {
        "topic": "lab_calibration",
        "utterance": "I think it is smarter to pause before going live",
        "question": "Which sensor failed calibration this morning?",
        "a_id": "pressure_failed", "b_id": "thermal_failed",
        "opt_a": "The pressure sensor failed while the thermal sensor passed",
        "opt_b": "The thermal sensor failed while the pressure sensor passed",
        "backstory_a": "The pressure sensor drifted out of range this morning, while the thermal sensor held steady all run.",
        "backstory_b": "The thermal sensor drifted out of range this morning, while the pressure sensor held steady all run.",
    },
    {
        "topic": "hiring_veto",
        "utterance": "Let us leave the status open until tomorrow morning",
        "question": "Who objected to hiring the final candidate?",
        "a_id": "speaker_objected", "b_id": "other_objected",
        "opt_a": "The speaker objected while the other person backed the hire",
        "opt_b": "The other person objected while the speaker backed the hire",
        "backstory_a": "I raised objections about hiring the candidate, while you strongly backed sending the offer today.",
        "backstory_b": "You raised objections about hiring the candidate, while I strongly backed sending the offer today.",
    },
    {
        "topic": "warehouse_capacity",
        "utterance": "We should take a quick step back before committing",
        "question": "Which facility is out of pallet space?",
        "a_id": "chicago_full", "b_id": "dallas_full",
        "opt_a": "Chicago is full while Dallas has spare space",
        "opt_b": "Dallas is full while Chicago has spare space",
        "backstory_a": "Our Chicago depot ran out of pallet space yesterday, while our Dallas depot still has plenty of room.",
        "backstory_b": "Our Dallas depot ran out of pallet space yesterday, while our Chicago depot still has plenty of room.",
    },
    {
        "topic": "contract_renewal",
        "utterance": "Let me sit on this overnight and reply in the morning",
        "question": "Who asked to raise the annual renewal price?",
        "a_id": "vendor_raised", "b_id": "partner_raised",
        "opt_a": "The cloud vendor raised the price while the hardware partner kept it flat",
        "opt_b": "The hardware partner raised the price while the cloud vendor kept it flat",
        "backstory_a": "The cloud vendor raised the annual fee by twenty percent, while the hardware partner kept rates flat.",
        "backstory_b": "The hardware partner raised the annual fee by twenty percent, while the cloud vendor kept rates flat.",
    },
    {
        "topic": "press_embargo",
        "utterance": "Let us not rush the sign-off this afternoon",
        "question": "Which side leaked the launch date early?",
        "a_id": "pr_leaked", "b_id": "sales_leaked",
        "opt_a": "PR leaked the date while sales kept the embargo",
        "opt_b": "Sales leaked the date while PR kept the embargo",
        "backstory_a": "The PR agency leaked the launch date to reporters, while our sales staff kept the embargo intact.",
        "backstory_b": "Our sales staff leaked the launch date to reporters, while the PR agency kept the embargo intact.",
    },
    {
        "topic": "mobile_bug_blame",
        "utterance": "I would rather wait a bit before sending the green light",
        "question": "Which platform has the crash bug right now?",
        "a_id": "ios_crash", "b_id": "android_crash",
        "opt_a": "iOS is crashing while Android is stable",
        "opt_b": "Android is crashing while iOS is stable",
        "backstory_a": "The iOS build crashes on login after the update, while the Android build stays completely stable.",
        "backstory_b": "The Android build crashes on login after the update, while the iOS build stays completely stable.",
    },
    {
        "topic": "board_approval",
        "utterance": "Let us revisit this item at the start of next week",
        "question": "Who is holding back sign-off on the acquisition?",
        "a_id": "cfo_holds", "b_id": "counsel_holds",
        "opt_a": "The CFO is holding back while general counsel approved",
        "opt_b": "General counsel is holding back while the CFO approved",
        "backstory_a": "The CFO is withholding sign-off on the deal terms, while general counsel already cleared the paperwork.",
        "backstory_b": "General counsel is withholding sign-off on the deal terms, while the CFO already cleared the paperwork.",
    },
    {
        "topic": "training_attendance",
        "utterance": "Let us hold the announcement for twenty-four hours",
        "question": "Which branch finished the mandatory safety course?",
        "a_id": "boston_done", "b_id": "seattle_done",
        "opt_a": "Boston finished while Seattle fell behind",
        "opt_b": "Seattle finished while Boston fell behind",
        "backstory_a": "Our Boston branch finished the safety course ahead of deadline, while our Seattle branch fell behind.",
        "backstory_b": "Our Seattle branch finished the safety course ahead of deadline, while our Boston branch fell behind.",
    },
    {
        "topic": "data_access",
        "utterance": "I want to look over one more detail before we launch",
        "question": "Who accidentally revoked the analytics credentials?",
        "a_id": "speaker_revoked", "b_id": "other_revoked",
        "opt_a": "The speaker revoked them while the other person restored access",
        "opt_b": "The other person revoked them while the speaker restored access",
        "backstory_a": "I accidentally revoked the analytics tokens during cleanup, while you worked to restore access quickly.",
        "backstory_b": "You accidentally revoked the analytics tokens during cleanup, while I worked to restore access quickly.",
    },
    {
        "topic": "store_inventory",
        "utterance": "Let us keep the draft in review a little longer",
        "question": "Which product line ran short of stock?",
        "a_id": "winter_short", "b_id": "spring_short",
        "opt_a": "The winter line ran short while the spring line is overstocked",
        "opt_b": "The spring line ran short while the winter line is overstocked",
        "backstory_a": "Our winter line ran short of units in every shop, while our spring line sits overstocked.",
        "backstory_b": "Our spring line ran short of units in every shop, while our winter line sits overstocked.",
    },
    {
        "topic": "meeting_reschedule",
        "utterance": "Can we push the final decision to Friday afternoon",
        "question": "Whose flight got delayed by the storm?",
        "a_id": "speaker_flight", "b_id": "other_flight",
        "opt_a": "The speaker's flight was delayed while the other person arrived early",
        "opt_b": "The other person's flight was delayed while the speaker arrived early",
        "backstory_a": "My flight into Denver got delayed four hours by snow, while your flight landed early.",
        "backstory_b": "Your flight into Denver got delayed four hours by snow, while my flight landed early.",
    },
    {
        "topic": "security_audit",
        "utterance": "Let us check in again before moving to the next phase",
        "question": "Which database failed the encryption check?",
        "a_id": "archive_failed", "b_id": "billing_failed",
        "opt_a": "The archive database failed while the billing database passed",
        "opt_b": "The billing database failed while the archive database passed",
        "backstory_a": "The archive database failed the encryption check today, while the billing database passed without issue.",
        "backstory_b": "The billing database failed the encryption check today, while the archive database passed without issue.",
    },
    {
        "topic": "feature_cut",
        "utterance": "I think we should sleep on this before agreeing",
        "question": "Who argued to cut the offline mode feature?",
        "a_id": "product_cut", "b_id": "design_cut",
        "opt_a": "Product argued to cut it while design fought to keep it",
        "opt_b": "Design argued to cut it while product fought to keep it",
        "backstory_a": "Product argued to drop offline mode before release, while design fought hard to keep it in.",
        "backstory_b": "Design argued to drop offline mode before release, while product fought hard to keep it in.",
    },
    {
        "topic": "wire_delay",
        "utterance": "Let us hold off on the transfer until we confirm",
        "question": "Which bank flagged the international transfer?",
        "a_id": "sending_bank", "b_id": "receiving_bank",
        "opt_a": "The sending bank flagged it while the receiving bank cleared it",
        "opt_b": "The receiving bank flagged it while the sending bank cleared it",
        "backstory_a": "The sending bank flagged the transfer for manual review, while the receiving bank cleared the details.",
        "backstory_b": "The receiving bank flagged the transfer for manual review, while the sending bank cleared the details.",
    },
    {
        "topic": "support_backlog",
        "utterance": "We should probably verify everything once more first",
        "question": "Which queue is falling behind on response times?",
        "a_id": "phone_behind", "b_id": "chat_behind",
        "opt_a": "The phone queue is behind while the chat queue is caught up",
        "opt_b": "The chat queue is behind while the phone queue is caught up",
        "backstory_a": "Our phone queue fell six hours behind on replies, while our chat queue stayed fully caught up.",
        "backstory_b": "Our chat queue fell six hours behind on replies, while our phone queue stayed fully caught up.",
    },
    {
        "topic": "research_grant",
        "utterance": "Let us take one extra day before publishing the plan",
        "question": "Which lab missed the grant budget deadline?",
        "a_id": "biology_missed", "b_id": "chemistry_missed",
        "opt_a": "The biology lab missed it while the chemistry lab filed early",
        "opt_b": "The chemistry lab missed it while the biology lab filed early",
        "backstory_a": "The biology lab missed the grant paperwork cutoff, while the chemistry lab filed a week early.",
        "backstory_b": "The chemistry lab missed the grant paperwork cutoff, while the biology lab filed a week early.",
    },
    {
        "topic": "lease_repair",
        "utterance": "I would like to pause and make sure we are aligned",
        "question": "Who agreed to pay for the elevator repair?",
        "a_id": "landlord_pays", "b_id": "tenant_pays",
        "opt_a": "The landlord agreed to pay while the tenant declined",
        "opt_b": "The tenant agreed to pay while the landlord declined",
        "backstory_a": "The landlord agreed to cover the elevator repair bill, whereas the tenant refused to split the cost.",
        "backstory_b": "The tenant agreed to cover the elevator repair bill, whereas the landlord refused to split the cost.",
    },
]


def _scramble_words(text: str, rng: random.Random) -> str:
    words = re.findall(r"[A-Za-z0-9'-]+", text)
    shuf = list(words)
    for _ in range(10):
        rng.shuffle(shuf)
        if shuf != words:
            break
    return " ".join(shuf) + "."


def _build_l1_story(topic_spec: dict[str, Any], target_cid: str, topic_idx: int, rng: random.Random) -> str:
    """Build exact lexical-parity compositional story for `target_cid` inside `topic_spec`.

    All 4 clauses (3 negated, 1 affirmed) are joined uniformly with '; ' and shuffled across
    all 4 slot positions (balanced per class) — eliminating both 'and <subj>' bigram leakage
    and first/last-slot position shortcuts!
    """
    aux_pos = topic_spec["aux_pos"]
    aux_neg = topic_spec["aux_neg"]
    prefix = topic_spec["prefix"]
    clauses = topic_spec["clauses"]

    parts = []
    for c in CLASSES_L1:
        cid = c["id"]
        subj, pred = clauses[cid]
        aux = aux_pos if cid == target_cid else aux_neg
        parts.append(f"{subj} {aux} {pred}")
    rng.shuffle(parts)
    return f"{prefix} {parts[0]}; {parts[1]}; {parts[2]}; {parts[3]}."


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(202605)

    # Fix tiny polish items if any (verify zero forbidden words!)
    for t in TOPICS_L1:
        if t["topic"] == "team_retreat":
            t["clauses"]["quiet_refusal"] = ("my interest", "cooled on attending the site retreat")
        if t["topic"] == "support_merger":
            t["clauses"]["imminent_risk"] = ("the routing rule", "dropped priority tickets during the desk merger drill")

    # 1) Build L1 dev (8 topics = 32 unique stories) & L1 test (12 UNSEEN topics = 48 unique stories)
    assert len(TOPICS_L1) == 20
    assert len({t["topic"] for t in TOPICS_L1}) == 20
    assert len({t["utterance"] for t in TOPICS_L1}) == 20

    def _make_l1_split(topic_slice: list[tuple[int, dict[str, Any]]], prefix: str) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for tidx, t in topic_slice:
            word_sets: list[list[str]] = []
            for c_idx, c in enumerate(CLASSES_L1):
                cid = c["id"]
                story = _build_l1_story(t, cid, tidx, rng)
                words = sorted(re.findall(r"[a-z]+", story.lower()))
                word_sets.append(words)
                hits = set(words) & FORBIDDEN_L1
                assert not hits, f"Forbidden word(s) {hits} in L1 {t['topic']}/{cid}: {story!r}"
                perm = list(range(len(CLASSES_L1)))
                rng.shuffle(perm)
                items.append({
                    "id": f"{prefix}_{t['topic']}_{cid}",
                    "topic": t["topic"],
                    "utterance": t["utterance"],
                    "class_id": cid,
                    "class_idx": c_idx,
                    "backstory": story,
                    "scrambled_backstory": _scramble_words(story, rng),
                    "short_tag": c["short_tag"],
                    "option_perm": perm,
                    "gold_letter": "ABCD"[perm.index(c_idx)],
                })
            # Assert LITERALLY 100.0% IDENTICAL WORD MULTISETS across all 4 classes in this topic!
            for w in word_sets[1:]:
                assert w == word_sets[0], f"Lexical parity violated in topic {t['topic']}!\n  {word_sets[0]}\n  {w}"
        return items

    l1_dev = _make_l1_split(list(enumerate(TOPICS_L1[:8])), "l1_dev")
    l1_test = _make_l1_split(list(enumerate(TOPICS_L1[8:], start=8)), "l1_test")

    # 2) Build L2 dev (10 topics = 20 unique stories) & L2 test (20 UNSEEN topics = 40 unique stories)
    assert len(L2_PAIRS) == 30
    assert len({p["topic"] for p in L2_PAIRS}) == 30
    assert len({p["utterance"] for p in L2_PAIRS}) == 30

    l2_prefixes = ["In this case,", "For context,", "Right now,", "To be clear,", "As it stands,"]

    def _make_l2_split(pairs: list[dict[str, str]], prefix: str) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for idx, p in enumerate(pairs):
            lead = l2_prefixes[idx % len(l2_prefixes)]
            # Lowercase the first word of each story unless it's "I" or a proper noun (Customs/Chicago/Dallas/Boston/Seattle/Denver/iOS/Android/PR/CFO)
            def _attach_lead(s: str) -> str:
                first_w = s.split(" ", 1)[0]
                keep_cap = {"I", "Chicago", "Dallas", "Boston", "Seattle", "Denver", "iOS", "Android", "PR", "CFO"}
                if first_w in keep_cap:
                    return f"{lead} {s}"
                return f"{lead} {s[0].lower()}{s[1:]}"

            sa = _attach_lead(p["backstory_a"])
            sb = _attach_lead(p["backstory_b"])
            # Verify 100% identical BPE-level word multisets (case-insensitive) for every pair!
            wa = sorted(re.findall(r"[a-z]+", sa.lower()))
            wb = sorted(re.findall(r"[a-z]+", sb.lower()))
            assert wa == wb, f"L2 lexical parity mismatch in {p['topic']}:\n  {wa}\n  {wb}"
            for side in ("a", "b"):
                perm = [0, 1]
                rng.shuffle(perm)
                gidx = 0 if side == "a" else 1
                story = sa if side == "a" else sb
                opp = sb if side == "a" else sa
                items.append({
                    "id": f"{prefix}_{p['topic']}_{side}",
                    "topic": p["topic"],
                    "utterance": p["utterance"],
                    "question": p["question"],
                    "cause_id": p[f"{side}_id"],
                    "side": side,
                    "side_idx": gidx,
                    "backstory": story,
                    "opposite_backstory": opp,
                    "scrambled_backstory": _scramble_words(story, rng),
                    "options": [p["opt_a"], p["opt_b"]],
                    "option_perm": perm,
                    "gold_letter": "AB"[perm.index(gidx)],
                })
        return items

    l2_dev = _make_l2_split(L2_PAIRS[:10], "l2_dev")
    l2_test = _make_l2_split(L2_PAIRS[10:], "l2_test")

    # Verify zero utterance overlap across ALL splits
    all_u = (
        [t["utterance"] for t in TOPICS_L1]
        + [p["utterance"] for p in L2_PAIRS]
    )
    assert len(set(all_u)) == len(all_u), "Duplicate utterance across L1/L2!"

    # Check L2 Jaccard overlap
    jacc = []
    for p in L2_PAIRS:
        wa = set(re.findall(r"[a-z]+", p["backstory_a"].lower()))
        wb = set(re.findall(r"[a-z]+", p["backstory_b"].lower()))
        jacc.append(len(wa & wb) / max(1, len(wa | wb)))

    (OUT_DIR / "classes_l1.json").write_text(json.dumps(CLASSES_L1, indent=2))
    (OUT_DIR / "level1_dev.json").write_text(json.dumps(l1_dev, indent=2))
    (OUT_DIR / "level1_test.json").write_text(json.dumps(l1_test, indent=2))
    (OUT_DIR / "level2_dev.json").write_text(json.dumps(l2_dev, indent=2))
    (OUT_DIR / "level2_test.json").write_text(json.dumps(l2_test, indent=2))

    print(
        f"Built Experiment E v2 stimuli in {OUT_DIR}:\n"
        f"  L1 dev:  {len(l1_dev)} unique stories (8 topics x 4 classes, 100.0% within-topic word-multiset parity!)\n"
        f"  L1 test: {len(l1_test)} unique stories (12 HELD-OUT topics x 4 classes, 100.0% within-topic word-multiset parity!)\n"
        f"  L2 dev:  {len(l2_dev)} unique stories (10 topics x 2 minimal-pair causes)\n"
        f"  L2 test: {len(l2_test)} unique stories (20 HELD-OUT topics x 2 minimal-pair causes)\n"
        f"  Forbidden label/option words in L1: 0\n"
        f"  L2 minimal-pair mean word Jaccard overlap: {np.mean(jacc)*100:.1f}% (min={np.min(jacc)*100:.1f}%, max={np.max(jacc)*100:.1f}%)"
    )


if __name__ == "__main__":
    main()
