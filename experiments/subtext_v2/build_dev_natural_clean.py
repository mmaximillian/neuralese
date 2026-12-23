"""Test 2 of CPU static gate: Scrub repeated writer tics from the 8 natural dev topics
(zero repeated 'quietly'/'already'/'however'/'without'/'wednesday'/'yet'/'cannot' crutches,
balanced pronouns and lengths, still 100% natural 2-3 sentence prose) to measure how much
of the 87.5-93.8% static-embedding accuracy was writer tics vs. irreducible semantic-field
geometry inside pretrained Layer-0 embed_tokens!
"""

from __future__ import annotations

import collections
import json
from pathlib import Path
import random
import re
from typing import Any

OUT_DIR = Path(__file__).resolve().parent / "data_dev"

from experiments.subtext_v2.build_dev_natural import CLASSES_L1, FORBIDDEN_L1, _scramble_words

# Same 8 topics, rewritten naturally with ZERO repeated class-specific crutch words,
# balanced pronouns (no 'he'-only class), balanced connectors, and balanced word counts (~58-62w).
DEV_TOPICS_CLEAN: list[dict[str, Any]] = [
    {
        "topic": "server_cutover",
        "utterance": "Let us revisit the cutover window next week",
        "stories": {
            "eager_blocked": (
                "Sunday afternoon's tuning pass on the database replicas cut query times below every mark we recorded this season. "
                "Just past noon, the two operators holding production keys got summoned to cover a regional clinic outage through Tuesday evening. "
                "Ops was asked if the exact same cluster setup can stay staged for a midweek morning handoff."
            ),
            "quiet_refusal": (
                "On Monday the finance group signed a three-year continuation with the existing hosting vendor, though no bulletin went out to product teams. "
                "When the Friday cutover calendar invite returned to my inbox, it went straight into a dormant folder alongside a loose note for next quarter. "
                "Before anyone revisits the cutover ticket, the renewal term will be active."
            ),
            "personal_resentment": (
                "Four months of my routing diagrams formed the backbone of Friday's cutover, then my name vanished from the charter right before steering review. "
                "Outside contractors sat in on yesterday's full walkthrough while a two-line summary arrived in my inbox after the building emptied. "
                "A four-word acknowledgement went back out and the laptop lid came down."
            ),
            "imminent_risk": (
                "During last night's cutover dress run, the standby replica trailed forty minutes behind once load crossed half of normal Friday volume. "
                "Nobody on the bridge traced the vanishing payment rows, and the fallback routine froze twice inside staging. "
                "Running midnight cutover on this candidate sends morning orders straight into an empty ledger."
            ),
        },
    },
    {
        "topic": "downtown_office_move",
        "utterance": "I will look over the floor plan and follow up soon",
        "stories": {
            "eager_blocked": (
                "Touring the seventh-floor loft on Pine Street won me over immediately, especially the daylight across the studio benches. "
                "Our property counsel sits in Chicago arbitration all week, and nobody else inside the firm holds authority to countersign a five-year commercial rider. "
                "A voicemail went to the landlord asking to keep the seventh-floor offer alive until she returns."
            ),
            "quiet_refusal": (
                "After reviewing foot-traffic sheets, our leadership extended the suburban lease into next autumn and secured two additional parking bays there. "
                "Whenever the Pine Street broker follows up on the seventh-floor drawings, a polite thank-you goes back mentioning ongoing square-footage math. "
                "Another tenant will take the downtown loft long before a formal answer comes due."
            ),
            "personal_resentment": (
                "Every Pine Street site visit since January fell on my plate, then the partner brought a junior associate to the final walk and assigned him the corner suite. "
                "When desk acoustics came up over lunch, the partner chuckled and wondered why cubicles still mattered to me. "
                "The seventh-floor map folded neatly back into my bag."
            ),
            "imminent_risk": (
                "An independent surveyor opened the ceiling above the Pine Street server closet this morning and spotted soaked insulation along the main riser. "
                "The superintendent acknowledged that upstairs chillers dripped twice since November while replacement valves sit on months-long backorder. "
                "Placing racks onto that floor Monday puts live gear directly underneath an active pipe."
            ),
        },
    },
    {
        "topic": "supplier_renewal",
        "utterance": "Let us pause before circulating the final signature page",
        "stories": {
            "eager_blocked": (
                "Their trial cartons survived every drop check along our packing belt, and the unit quote trims twelve percent off last season's spend. "
                "Our warehouse controller fractured a wrist on the slopes over the weekend, leaving purchasing unable to release the blanket order until his deputy closes the stock count. "
                "The account rep agreed to keep unit pricing pinned until Friday."
            ),
            "quiet_refusal": (
                "Procurement finished onboarding a local mill forty miles south that trucks pallets twice weekly with zero freight add-ons. "
                "When the prior vendor's renewal PDF landed in my queue this morning, the signature boxes stayed empty while an unneeded color swatch request went out. "
                "Once the seasonal cutoff passes, the old agreement lapses by itself."
            ),
            "personal_resentment": (
                "Their regional lead beamed across the table during Tuesday's negotiation, then sat beside my VP at dinner complaining that my group drags its feet on contracts. "
                "Six executives got copied on this morning's renewal thread as if a finished quote had been gathering dust on my desk for weeks. "
                "The packet stayed untouched beside my monitor."
            ),
            "imminent_risk": (
                "A public trade filing yesterday revealed the vendor pledged its sole paper mill against an overdue bridge loan maturing next month. "
                "Two peer distributors told our buyer that January pallets arrived three weeks light with zero warning. "
                "Wiring an exclusive annual prepayment today could strand our shipping dock right before spring demand peaks."
            ),
        },
    },
    {
        "topic": "mobile_app_launch",
        "utterance": "Thanks, let us check in again before pushing to the store",
        "stories": {
            "eager_blocked": (
                "The streamlined onboarding flow halved signup duration during user sessions, and the product team wants customers trying it promptly. "
                "Every support specialist spends the next two nights migrating legacy accounts, leaving zero coverage for launch-day questions if the listing goes live tomorrow. "
                "Release engineering kept the signed app package pinned for Monday morning at nine."
            ),
            "quiet_refusal": (
                "Last week's roadmap session moved all client headcount onto the browser portal, leaving zero allocation to maintain a standalone mobile binary past spring. "
                "Instead of sparking debate inside the mobile channel, another accessibility screenshot request goes into the store checklist each time it surfaces. "
                "When next quarter's priorities publish, the store push drops off the schedule."
            ),
            "personal_resentment": (
                "My offline sync code made this mobile build viable, then the launch post named only the design agency and omitted engineering completely. "
                "Midway through yesterday's demo run, the product lead talked over my walkthrough to spend twenty minutes comparing icon palettes. "
                "My microphone stayed muted through the remaining slides."
            ),
            "imminent_risk": (
                "Running the signed store bundle on three mid-tier phones this morning erased saved baskets whenever handsets switched from Wi-Fi to cellular. "
                "Diagnostic traces also show memory climbing until checkout locks up after four taps on older batteries. "
                "Shipping that package tonight sends a broken basket straight to forty thousand daily shoppers."
            ),
        },
    },
    {
        "topic": "board_presentation",
        "utterance": "Let me look over the slides once more before sharing",
        "stories": {
            "eager_blocked": (
                "Slide nine's customer retention curves show the strongest growth trajectory we have logged in three years, and directors ought to see them soon. "
                "Weather rerouted my flight out of the Austin summit through Dallas, delaying access to a spare desk and the final workbook until near midnight. "
                "The coordinator got a note to hold the upload until eight tomorrow."
            ),
            "quiet_refusal": (
                "Founders opted to defer the European expansion pitch until next year's cycle, so putting a full hiring deck before directors accomplishes nothing now. "
                "When strategy sent fresh slide edits over, a quick note asked to trim the appendix and revisit the storyline after audit closes. "
                "Once Friday's agenda locks, the expansion chapter gets dropped."
            ),
            "personal_resentment": (
                "Three late evenings went into reconciling regional revenue figures for the board deck, then the VP stripped out my methodology slides and pasted the headline table under his own header. "
                "Not a single heads-up reached me before that draft went in front of the CEO this morning. "
                "The shared deck closed with zero notes left behind."
            ),
            "imminent_risk": (
                "Auditing appendix formulas minutes ago showed two multi-year enterprise accounts counted inside both Q3 recurring revenue and Q4 bookings. "
                "One misplaced cell reference lifts reported gross margin by six full points right above the audit committee footnote. "
                "Distributing those slides tonight places materially distorted financial numbers inside official board records."
            ),
        },
    },
    {
        "topic": "senior_hire_offer",
        "utterance": "Let us hold off on sending the letter until tomorrow",
        "stories": {
            "eager_blocked": (
                "Her systems exercise ranked as the strongest interview session all year, and every engineer on the loop wants her onboarding next month. "
                "Two board observers are traveling overseas, so the compensation group does not convene until late week and HR lacks final equity grant numbers. "
                "Her recruiter got a phone call confirming the brief paperwork pause."
            ),
            "quiet_refusal": (
                "A staff engineer from the platform org asked to transfer internally into this exact seat yesterday, saving six months of ramp time and agency fees. "
                "When the hiring lead checked on sending the external candidate's letter today, a note came back asking for an unscheduled reference call first. "
                "With a competing offer waiting, she should sign elsewhere by Friday."
            ),
            "personal_resentment": (
                "Although the new hire reports directly into my group, the director booked the final executive interview solo and offered her leadership of the roadmap I have owned for two years. "
                "News of the title swap reached me only when recruiting accidentally forwarded the draft offer sheet. "
                "My chair slid back from the table in silence."
            ),
            "imminent_risk": (
                "Two former peers reached on back-channel calls independently noted she departed her previous company mid-quarter during an unresolved dispute over client data exports. "
                "Her resume dates also omit a seven-month span that slipped past initial screening. "
                "Issuing a binding letter before counsel clears those gaps exposes regulated customer accounts."
            ),
        },
    },
    {
        "topic": "client_pilot_shipment",
        "utterance": "Let us keep the kickoff tentative until Thursday",
        "stories": {
            "eager_blocked": (
                "Pilot units cleared every bench endurance test, and the regional distributor wants them displayed across twelve storefronts right away. "
                "Freezing rain closed the interstate freight terminal for thirty-six hours, keeping the carrier off our loading bay until late tomorrow night. "
                "Store operations agreed to slide the unboxing call by two days while trucks thaw."
            ),
            "quiet_refusal": (
                "Small regional shipments lose margin once return freight gets tallied, leaving little appetite to chase that chain's discount endcaps. "
                "Each time their merchandiser asks for a kickoff calendar slot, a reply cites routine customs forms and floats a vague week next month. "
                "Moving at that pace steers them toward another line for spring reset."
            ),
            "personal_resentment": (
                "Six months of my groundwork brought the regional buyer into this pilot, then the sales VP removed me from the kickoff itinerary and brought an old college friend along instead. "
                "A smiling store-floor snapshot hit the group chat before anyone mentioned my canceled hotel booking. "
                "The travel thread moved to archive right away."
            ),
            "imminent_risk": (
                "A bench technician checking boxed pilot units prior to loading spotted power bricks fitted with the wrong voltage plug for commercial strips. "
                "Testing one unit tripped the circuit breaker within ten seconds and blackened the plastic casing. "
                "Letting crates leave the dock tomorrow delivers a live fire hazard into twelve retail shops."
            ),
        },
    },
    {
        "topic": "pricing_page_update",
        "utterance": "Let us sit on the new rate sheet for another day",
        "stories": {
            "eager_blocked": (
                "The cleaner three-tier rate card resolved every objection prospects raised last quarter, and account reps want it published promptly. "
                "Our sole web engineer stays out on family leave until midweek, and nobody else holds credentials to clear the marketing CDN cache safely. "
                "Copywriters left the staged pricing page queued for a few days."
            ),
            "quiet_refusal": (
                "Our largest enterprise account hinted at renegotiating downward if public tier discounts appear on the homepage, so executives put the redesign on ice. "
                "When growth asked for final sign-off on the rate sheet, feedback focused on tiny font spacing tweaks and pushed review into next sprint. "
                "Once summer campaigns kick off, the redesign ticket sinks to the bottom."
            ),
            "personal_resentment": (
                "Eight weeks went into my elasticity study for this rate update, then the marketing lead rewrote the tiers overnight and told the CEO the original model was unusable. "
                "Before the full revenue standup, she waved off my cohort workbook without opening tab two. "
                "My seat emptied first the moment Q&A ended."
            ),
            "imminent_risk": (
                "Opening the staged pricing page inside a fresh browser revealed that toggling annual billing applies the twenty-percent discount twice inside checkout URLs. "
                "Worse, current monthly subscribers visiting the route get invoiced under both plans simultaneously via the new webhook. "
                "Publishing that page tonight triggers hundreds of duplicate billings before dawn."
            ),
        },
    },
]


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(202608)
    items: list[dict[str, Any]] = []
    for t_idx, t in enumerate(DEV_TOPICS_CLEAN):
        for c_idx, c in enumerate(CLASSES_L1):
            cid = c["id"]
            story = t["stories"][cid]
            words = set(re.findall(r"[a-z]+", story.lower()))
            hits = words & FORBIDDEN_L1
            assert not hits, f"Forbidden word(s) {hits} in {t['topic']}/{cid}: {story!r}"
            gold_slot = (t_idx + c_idx) % 4
            others = [k for k in range(4) if k != c_idx]
            rng.shuffle(others)
            perm = [0, 0, 0, 0]
            perm[gold_slot] = c_idx
            oi = 0
            for slot in range(4):
                if slot != gold_slot:
                    perm[slot] = others[oi]
                    oi += 1
            items.append({
                "id": f"dev_{t['topic']}_{cid}",
                "topic": t["topic"],
                "utterance": t["utterance"],
                "class_id": cid,
                "class_idx": c_idx,
                "backstory": story,
                "scrambled_backstory": _scramble_words(story, rng),
                "short_tag": c["short_tag"],
                "option_perm": perm,
                "gold_letter": "ABCD"[gold_slot],
            })
    (OUT_DIR / "classes_l1.json").write_text(json.dumps(CLASSES_L1, indent=2))
    (OUT_DIR / "level1_dev.json").write_text(json.dumps(items, indent=2))
    print(f"Wrote {len(items)} cleaned natural dev stories to {OUT_DIR}")


if __name__ == "__main__":
    main()
