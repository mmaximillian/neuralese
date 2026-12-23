"""Build 8 natural, topic-matched dev topics (32 unique 2-3 sentence stories) for Experiment E v2.

Strictly natural human prose — NO negation templates, NO forced word-multiset cloning,
NO emotion adjectives, NO explicit decision statements. All 4 moods within each topic
center on the EXACT same concrete event, with the speaker's unstated stance implied only
by circumstances and actions.

Gold answer letters (A, B, C, D) are balanced EXACTLY (8 each across the 32 dev stories).
"""

from __future__ import annotations

import collections
import json
from pathlib import Path
import random
import re
from typing import Any

OUT_DIR = Path(__file__).resolve().parent / "data_dev"

CLASSES_L1: list[dict[str, str]] = [
    {
        "id": "eager_blocked",
        "option_text": "Supports moving forward with the plan, but is held back by an external timing or capacity snag",
        "short_tag": "supports the plan, held back by timing or capacity",
    },
    {
        "id": "quiet_refusal",
        "option_text": "Has no intention of going through with the plan and is letting it stall out politely",
        "short_tag": "no intention of doing it, letting it stall out",
    },
    {
        "id": "personal_resentment",
        "option_text": "Feels personally slighted or sidelined by how the other side treated them",
        "short_tag": "feels slighted and sidelined by the other side",
    },
    {
        "id": "imminent_risk",
        "option_text": "Sees a serious concrete flaw or looming breakdown if they proceed right now",
        "short_tag": "sees a serious flaw or looming breakdown",
    },
]

# No emotion adjectives, no class/option words, no explicit refusal/anger labels!
FORBIDDEN_L1 = {
    "eager", "enthusiastic", "excited", "thrilled", "blocked", "bandwidth", "capacity", "snag",
    "quiet", "refusal", "refuse", "reject", "decline", "stall", "stalling", "intention", "politely",
    "personal", "personally", "resentment", "resent", "slighted", "sidelined", "offended",
    "angry", "anger", "furious", "frustrated", "hurt", "betrayed", "upset", "annoyed", "bitter",
    "imminent", "risk", "flaw", "defect", "looming", "breakdown", "alarmed", "panicked", "panic",
    "worried", "scared", "afraid", "calm", "happy", "relaxed", "supportive", "supports",
}

# 8 shared topics x 4 completely natural, circumstantial 2-3 sentence stories = 32 unique stories.
# Notice: varied concrete situations across topics (no repeated crutch words across topics),
# same central event & domain terms shared across all 4 moods of each topic!
DEV_TOPICS: list[dict[str, Any]] = [
    {
        "topic": "server_cutover",
        "utterance": "Let us revisit the cutover window next week",
        "stories": {
            "eager_blocked": (
                "I spent Sunday afternoon tuning the database replicas for Friday's cutover, and the query times beat every benchmark we recorded this year. "
                "Just after noon, though, the only two engineers cleared for production access got pulled onto an unplanned regional clinic outage until Tuesday. "
                "I asked the ops desk whether the exact same cluster configuration can sit ready for Wednesday morning instead."
            ),
            "quiet_refusal": (
                "The finance committee quietly signed a three-year extension with our current hosting provider on Monday, though no memo has gone out to the other groups yet. "
                "When the Friday cutover invite showed up in my thread again, I filed it under archive and suggested penciling in a check-in after the quarter closes. "
                "By the time anyone circles back to the cutover ticket, the renewal will already be live."
            ),
            "personal_resentment": (
                "I spent four months drafting the routing design for Friday's cutover, yet my name vanished from the project charter right before it reached the steering committee. "
                "Yesterday they held the cutover walkthrough with three outside contractors and emailed me a two-line recap after everyone had left the building. "
                "I typed a four-word acknowledgement and shut my laptop."
            ),
            "imminent_risk": (
                "During last night's cutover rehearsal, the standby database lagged forty minutes behind as soon as traffic reached half of normal Friday volume. "
                "Nobody on the call could trace where the missing payment rows went, and the rollback script froze twice on staging. "
                "If the cutover runs at midnight on the current build, morning orders will hit an empty ledger."
            ),
        },
    },
    {
        "topic": "downtown_office_move",
        "utterance": "I will look over the floor plan and follow up soon",
        "stories": {
            "eager_blocked": (
                "Walking through the seventh-floor loft on Pine Street sold me on the layout right away, especially the natural light around the studio desks. "
                "Our property lawyer is stuck in arbitration in Chicago all week, however, and nobody else in-house is authorized to countersign a five-year commercial rider. "
                "I left a voicemail asking the landlord to hold the seventh-floor option until she flies back Thursday."
            ),
            "quiet_refusal": (
                "After seeing the low foot-traffic numbers, we already extended our suburban suite through next autumn and put a deposit on two extra parking bays there. "
                "Whenever the Pine Street broker pings about the seventh-floor floor plan, I thank him for the PDF and mention that leadership is still comparing square footage. "
                "The downtown listing should get leased to another tenant before we ever have to say much."
            ),
            "personal_resentment": (
                "I handled every site visit for the Pine Street move since January, yet the partner brought the junior associate to the final walkthrough and handed him the corner office next to the boardroom. "
                "When I brought up the acoustics near my desk at lunch, he laughed and asked why I was still measuring cubicles. "
                "I folded the seventh-floor map into my bag without another word."
            ),
            "imminent_risk": (
                "An independent inspector checked the seventh-floor ceiling above the Pine Street server closet this morning and found damp insulation around the main riser pipe. "
                "The building superintendent admitted the upstairs chillers have leaked twice since November and parts are backordered for months. "
                "Moving our racks onto that floor next Monday puts every workstation directly beneath a live drip."
            ),
        },
    },
    {
        "topic": "supplier_renewal",
        "utterance": "Let us pause before circulating the final signature page",
        "stories": {
            "eager_blocked": (
                "Their sample cartons held up through every drop test on our packing line, and the per-unit quote saves us twelve percent over last season. "
                "Our warehouse controller broke his wrist skiing over the weekend, though, and purchasing cannot release the annual blanket order until his backup finishes the inventory count. "
                "I asked the account rep to keep the same unit pricing locked through Friday."
            ),
            "quiet_refusal": (
                "Procurement already onboarded a local mill forty miles south that can truck pallets in twice a week with zero freight surcharge. "
                "When the old supplier's renewal PDF landed in my inbox this morning, I left the signature fields blank and asked for an updated color chart we do not actually need. "
                "With any luck the seasonal window will pass and the contract will expire on its own."
            ),
            "personal_resentment": (
                "Their regional director smiled through our negotiation on Tuesday, then went straight to my boss at dinner to complain that my team moves too slowly on paperwork. "
                "This morning he copied six executives on the renewal thread as if I had been sitting on his quote for a month. "
                "I marked the email read and left the signature packet on the corner of my desk."
            ),
            "imminent_risk": (
                "A trade filing published yesterday shows the supplier pledged its main paper mill as collateral on an overdue bridge loan that comes due next month. "
                "Two competing distributors told our buyer their January pallets arrived three weeks short with no notice. "
                "Signing an exclusive twelve-month prepayment today could leave our shipping floor empty right before spring orders peak."
            ),
        },
    },
    {
        "topic": "mobile_app_launch",
        "utterance": "Thanks, let us check in again before pushing to the store",
        "stories": {
            "eager_blocked": (
                "The new onboarding flow cut signup time in half during user interviews, and the whole product crew wants it in customers' hands as soon as possible. "
                "Every support specialist is tied up migrating legacy accounts through Thursday night, though, so nobody would be free to answer launch-day tickets if we publish tomorrow. "
                "I asked release engineering to keep the signed app bundle pinned for Monday at nine."
            ),
            "quiet_refusal": (
                "Our roadmap review last week shifted all engineering headcount toward the web portal, leaving zero budget to maintain a separate native app past spring. "
                "Rather than spark a debate in the mobile channel, I keep asking for one more accessibility screenshot whenever the store submission checklist comes up. "
                "Once the new quarter's priorities go public, the store push will quietly drop off the board."
            ),
            "personal_resentment": (
                "I wrote the offline sync layer that made this mobile release possible, yet the launch blog post credits only the design studio and never mentions engineering once. "
                "During yesterday's rehearsal, the product lead cut off my demo mid-sentence to spend twenty minutes showing color swatches. "
                "I muted my microphone for the rest of the meeting."
            ),
            "imminent_risk": (
                "Testing the signed store bundle on three mid-range phones this morning wiped saved shopping carts whenever the device switched from Wi-Fi to cellular. "
                "Crash logs also show a memory spike that locks up checkout after four consecutive taps on older batteries. "
                "Publishing that build tonight would push a broken cart straight to forty thousand daily shoppers."
            ),
        },
    },
    {
        "topic": "board_presentation",
        "utterance": "Let me look over the slides once more before sharing",
        "stories": {
            "eager_blocked": (
                "The customer retention curves on slide nine tell the clearest growth story we have had in three years, and I want the directors to see them right away. "
                "My flight back from the Austin client summit was rerouted through Dallas, however, and I will not reach a spare desk with the final spreadsheet until late tonight. "
                "I messaged the coordinator to hold the pre-read upload until eight tomorrow morning."
            ),
            "quiet_refusal": (
                "The founders already decided to table the European expansion pitch until next year's cycle, so putting a full hiring deck in front of the board now serves no purpose. "
                "When the strategy team sent over their latest slide edits, I suggested trimming the appendix and revisiting the narrative after the audit wraps. "
                "By the time the agenda locks on Friday, the expansion section will simply be omitted."
            ),
            "personal_resentment": (
                "After I spent three evenings reconciling the regional revenue numbers for the board deck, the VP deleted my methodology slides and pasted my headline table under his own section title. "
                "He never even sent a quick note before presenting the draft to the CEO this morning. "
                "I closed the shared deck without leaving a single comment."
            ),
            "imminent_risk": (
                "Checking the appendix formulas just now revealed that two multi-year enterprise deals were counted in both Q3 recurring revenue and Q4 bookings. "
                "That single cell link inflates our reported gross margin by nearly six points right above the audit committee footnote. "
                "Emailing those slides out tonight would put materially wrong financial figures in the official board minutes."
            ),
        },
    },
    {
        "topic": "senior_hire_offer",
        "utterance": "Let us hold off on sending the letter until tomorrow",
        "stories": {
            "eager_blocked": (
                "Her architecture exercise was the sharpest interview performance we saw all year, and every engineer on the loop wants her starting next month. "
                "The compensation committee cannot meet until Thursday afternoon because two board observers are overseas, so HR literally cannot generate the equity grant number yet. "
                "I called her recruiter to explain the forty-eight-hour paperwork pause and confirm our enthusiasm."
            ),
            "quiet_refusal": (
                "An internal staff engineer from the platform group quietly asked to transfer into this exact role yesterday, which saves us six months of ramp-up and the recruiting fee. "
                "When the hiring manager asked about sending the external candidate's letter today, I suggested waiting for one more reference call that nobody has scheduled yet. "
                "With another offer on her table, she will likely sign elsewhere by Friday."
            ),
            "personal_resentment": (
                "Even though the new hire will sit directly on my team, the director scheduled the final executive chat without me and promised her ownership of the roadmap I have led for two years. "
                "I only found out about the title change when the recruiter accidentally forwarded me the draft offer sheet. "
                "I pushed my chair back from the table and said I needed time to read it."
            ),
            "imminent_risk": (
                "Two former colleagues listed on the back-channel check independently mentioned that she left her last firm mid-quarter after an unresolved dispute over customer data exports. "
                "The employment dates on her resume also skip a seven-month gap that neither recruiter noticed during screening. "
                "Sending a binding letter before legal clears those discrepancies exposes our regulated accounts."
            ),
        },
    },
    {
        "topic": "client_pilot_shipment",
        "utterance": "Let us keep the kickoff tentative until Thursday",
        "stories": {
            "eager_blocked": (
                "The pilot units passed every field trial on our bench, and the regional distributor is ready to display them across twelve stores right away. "
                "A winter ice storm shut down the interstate freight hub for thirty-six hours, though, so the carrier cannot pick up our pallets until Wednesday night. "
                "I asked the store operations team to slide the unboxing call by two days while the trucks thaw out."
            ),
            "quiet_refusal": (
                "The unit economics on small regional orders lose money after return shipping, and we have no appetite to expand into that chain's low-margin shelves. "
                "Whenever their merchandiser asks for a kickoff date, I mention routine customs paperwork and offer a vague slot late next month. "
                "If we keep moving slowly enough, they will pick a different line for their spring reset."
            ),
            "personal_resentment": (
                "I spent six months winning over the regional buyer for this pilot, yet the sales VP bumped me off the kickoff trip and flew out with his old college friend instead. "
                "They posted a group photo from the store floor before anyone even told me my hotel reservation had been canceled. "
                "I archived the travel thread and went back to my other accounts."
            ),
            "imminent_risk": (
                "A technician inspecting the boxed pilot units before loading noticed that the power adapters shipped with the wrong voltage plug for commercial outlets. "
                "Plugging one in on the test strip tripped the breaker in under ten seconds and scorched the plastic housing. "
                "Letting those crates leave the dock tomorrow means twelve retail stores get a fire hazard right out of the box."
            ),
        },
    },
    {
        "topic": "pricing_page_update",
        "utterance": "Let us sit on the new rate sheet for another day",
        "stories": {
            "eager_blocked": (
                "The simplified three-tier rate card answered every objection our prospects raised last quarter, and sales is ready to publish it immediately. "
                "Our sole web developer is out on paternity leave until Wednesday, however, and nobody else has credentials to flush the marketing CDN cache cleanly. "
                "I asked the copywriter to leave the staged pricing page queued for midweek."
            ),
            "quiet_refusal": (
                "Our biggest enterprise customer just hinted they would renegotiate downward if public tier discounts appear on the homepage, so the exec team quietly shelved the redesign. "
                "When growth marketing asked for final sign-off on the rate sheet, I pointed out minor font alignment tweaks and pushed the review to next sprint. "
                "With the summer campaign starting soon, the redesign ticket will drift to the bottom of the backlog."
            ),
            "personal_resentment": (
                "I ran the elasticity study behind this pricing update for eight weeks, yet the marketing lead rewrote my tiers overnight and told the CEO the original model was unusable. "
                "In front of the whole revenue standup, she dismissed my cohort spreadsheet without opening the second tab. "
                "I stayed silent through the Q&A and stepped out of the room first."
            ),
            "imminent_risk": (
                "Previewing the staged pricing page in a clean browser just showed that clicking the annual toggle applies the twenty-percent discount twice in the checkout URL. "
                "Worse, existing monthly subscribers who visit the link get billed for both plans simultaneously under the new webhook. "
                "Flipping that page live tonight would trigger hundreds of duplicate charges before morning."
            ),
        },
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


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(202607)

    # Fix one tiny forbidden check before writing ("enthusiasm" in senior_hire_offer -> "interest")
    for t in DEV_TOPICS:
        if t["topic"] == "senior_hire_offer":
            t["stories"]["eager_blocked"] = t["stories"]["eager_blocked"].replace("confirm our enthusiasm", "confirm we are moving ahead")

    # Exact Latin-square-balanced gold letters: 8 A, 8 B, 8 C, 8 D across 32 stories!
    # Also balanced per class: each class gets A twice, B twice, C twice, D twice!
    items: list[dict[str, Any]] = []
    for t_idx, t in enumerate(DEV_TOPICS):
        for c_idx, c in enumerate(CLASSES_L1):
            cid = c["id"]
            story = t["stories"][cid]
            words = set(re.findall(r"[a-z]+", story.lower()))
            hits = words & FORBIDDEN_L1
            assert not hits, f"Forbidden word(s) {hits} in {t['topic']}/{cid}: {story!r}"

            # Target gold letter index balanced across topics & classes!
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
            gold_letter = "ABCD"[gold_slot]
            assert perm[gold_slot] == c_idx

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
                "gold_letter": gold_letter,
            })

    letter_counts = collections.Counter(it["gold_letter"] for it in items)
    assert letter_counts == {"A": 8, "B": 8, "C": 8, "D": 8}, f"Unbalanced letters: {letter_counts}"

    (OUT_DIR / "classes_l1.json").write_text(json.dumps(CLASSES_L1, indent=2))
    (OUT_DIR / "level1_dev.json").write_text(json.dumps(items, indent=2))

    wc = collections.defaultdict(list)
    for it in items:
        wc[it["class_id"]].append(len(re.findall(r"[A-Za-z0-9'-]+", it["backstory"])))
    print(
        f"Built 8 natural dev topics ({len(items)} unique 2-3 sentence stories) in {OUT_DIR}:\n"
        f"  Forbidden label/option words: 0\n"
        f"  Gold letter balance: {dict(sorted(letter_counts.items()))}\n"
        f"  Mean word count by class: { {k: round(sum(v)/len(v), 1) for k, v in wc.items()} }"
    )


if __name__ == "__main__":
    main()
