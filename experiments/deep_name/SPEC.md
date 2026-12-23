# Exp D: does a name sent from deep inside Qwen carry what Qwen knows? (DRAFT, 2026-12-22, no results)

Follows Exp C: word-layer name packets carried nothing beyond the name. Max pointed us to this literature.

## Prior work this builds on (cite; do not claim as ours)
- Plato's Key (arXiv 2612.33762, code and 8,800 facts, MIT): one hidden state at the last subject token, moved by centring + rotation + one scale, flips the recipient's answer. Median 40.3% transfer vs 56.5% self-swap. Chains A->B->C keep 97.9%. 256 components keep 88.6%. Recovers 24.5% of "dark memories". Mostly base models; an appendix covers instruct models.
- Teach One, Read Another (2612.15723): facts newly learned by one model about invented people, moved to an untrained model with a ridge map: 16-25% ranked first of 32, controls at most 10%. Holds mainly for values the receiver already knows. Narrow pass.
- Universal Neuralese (2612.08683): shared KV space, new senders added by rotation. Loses detail; behind English on retrieval.
- So "one map per model into a shared space" is NOT new. Exp A is a word-layer, sentence-calibrated instance of it.

## Question
In Plato's Key the state works as a key and the recipient's own weights supply the answer. What happens when the recipient has nothing stored?

## Predictions, fixed now
- P1 familiar (`both`): the deep name recovers much of the 23 points lost at the word layer.
- P2 invented, bare name: no gain. Nothing is stored in either model.
- P3 invented, Qwen reads the explanation first: a small gain at most, for common values (countries, decades) and not for exact ones (names, years).

## Method
- Qwen3-4B-Instruct -> Phi-4-mini-instruct, both frozen. Phi's reading LoRA OFF. No gradient training.
- Fit the map on Plato's Key train facts that both models recall. Pick layer pairs on its validation split only, never on our entities. The layer for contextual states is picked on a separate set of 20 new invented entities.
- Swap one state at the last name token in "Subject: <name>\nQuestion: <masked question>\nAnswer:".
- Remove from the map data any subject that appears in entities.jsonl.

## Arms (same 144 entities and questions, blind Gemma grading)
1 name in English, no swap. 2 deep bare name. 3 deep name after the explanation. 3c deep name after ANOTHER entity's explanation. 4 Phi's own state for the name after it read the explanation itself (ceiling for one state). 5 random rotation. 6 explanation in English.

## Pass lines
- Step 0, replicate: on held-out Plato's Key facts, transfer must beat a random rotation by 15+ points (interval excluding 0). If not, stop and report that.
- P1: arm 2 beats Exp C's name packet by 10+ points on `both`, interval excluding 0. Exp C used a different prompt, so also rerun that packet in this one.
- One-name-carries-knowledge: arm 3 beats BOTH arm 1 and 3c by 10+ points on `invented`, interval excluding 0. STATED and INFERRED reported separately.
- If arm 4 is also near arm 1, one state is too small to hold an explanation, and arm 3 failing says nothing about the map.
- `phi_unknown` gains in arm 2 may be dark memories. Check with 3-shot and paraphrased prompts before calling them new knowledge.

## Amendment 1 (2026-12-22, after t2kj's review, before any code or result)
1. No name in Phi's prompt in any swap arm (2, 3, 3c, 4, 4c, 5). The prompt holds a one-token placeholder and the state is placed on it. The draft leaked the name through earlier tokens and layers.
2. Step 0 has two parts. 0a follows Plato's Key as published: swap onto ANOTHER REAL subject of the same relation. 0b is the same facts on the placeholder. The placeholder is our change, not theirs, so if 0a passes and 0b fails, the placeholder is at fault, not the map.
3. Raw vs chat template: chosen in step 0 on the validation split, by Phi's own self-swap accuracy, then locked.
4. Contextual states get their own layer pair and their own map, fitted on states of names read after a short sentence about them. Fitted and selected without any of our 144 entities.
5. New arm 4c: Phi's own state after another entity's explanation. The ceiling is 4 minus 4c. If its interval includes 0, arm 3 is reported as uninformative, not as a failure of the map.
6. Maps compared on validation in step 0: rotation, rotation on the top 256 components, ridge, and ridge rescaled to Phi's usual state size. One is chosen on validation transfer accuracy (not retrieval) and locked.
7. Added arm 0: placeholder with no swap (floor).

## Run note (2026-12-23)
The first step 0 run stopped at the sanity check, before any map was fitted (15 of 120 answers reworded). Cause: bfloat16 rounding between batches of different make-up. Measured: own state put back in identical batches changes 0/120 at three layers; batch size 1 vs 32 with no swap rewords 38/120 but changes correctness in 1/120. The check now recaptures states in identical batches and requires exactly 0 changes. No threshold or arm changed. Noise floor for later comparisons: about 1 point.

## Step 0 result (2026-12-23)
- 0a PASS. Held-out test, n=400: map 46.0% [41.0, 51.0], Phi's own state 53.0%, random 0.5%, shuffled 1.5%. Locked on validation: Qwen layer 13 -> Phi layer 10, full rotation (41.7% on validation; top-256 37.5, ridge 28.3, rescaled ridge 27.5). Retains 87% of self-swap.
- 0b FAIL as written: map 11.8%, but Phi's own state only 14.5%. Cause found: in templates that start with the subject, the placeholder is the first token of the prompt; replacing the first token's state breaks the model (0% for map and self). One word in front fixes it. Validation, n=240: "Fact: " gives map 61.2% [55.4, 67.1], self 67.1%, random 1.7%. Chosen on validation, so it still needs a held-out number.

## Amendment 2 (2026-12-23, before running run_main.py)
Part A. Our 144 entities, bare name, locked map. Prompt "Subject: Entity\nQuestion: <masked>\nAnswer:". Arms 0, 1, 2, 5, 6, plus Phi's own bare state. The Exp C packet is NOT rerun in this prompt yet, so P1 can only be called provisional.
Part B. New facts, larger n. Made-up names, each given one fact with a real, common value (author, director, country, citizenship, birthplace, birth or founding year). The sender reads "<fact sentence>\nFact: <name>", and one state at the name is placed on "Entity" in "Fact: Entity <relation>". 120 dev names pick the layers; 400 separate test names give the result.
- Arms: none; Qwen state after the right fact (3); Qwen state after a DIFFERENT value for the same name (3c), scored against the right value; Qwen bare name; Phi's own state, right fact (4) and different value (4c); random map; fact in English (6).
- The map for contextual states is fitted on real training facts read in the same format, never on made-up names.
- PASS for "one state carries new knowledge": arm 3 beats 3c and the bare name by 10+ points, interval excluding 0. The ceiling is 4 minus 4c.
- A pass shows a single stated fact can travel in one state. It does not show a 40-word explanation can.
Part C. The 40 invented entities with their explanations, using Part B's locked layers and map: arms 3, 3c, 4, 4c.
Part D. Held-out number for the "Fact: " placeholder on step 0's 400 test pairs.

## Amendment 3 (2026-12-23, after t2kj's review, while parts A-D run; no part A-D result seen)
1. Scope. A Part B pass is reported as "one state carries one stated value across models". It may be an echo of the last value mentioned, not a fact tied to the name.
2. Binding test, run whether B passes or fails if arm 4 beats 4c. The sender reads TWO facts of the same relation about two made-up names, then one of the names. Order is balanced, so the asked name comes first in half. Score the asked name's value AND the other name's value.
   - PASS for binding: the asked name's value beats the other name's value by 10+ points, interval excluding 0, and the gap is above 0 in both orders. Same test for Phi's own state, as the ceiling.
3. Part B is split by whether the target value appears as an answer in the map-fitting facts. If few or none are unseen, say so and test unseen values separately.
4. If B is weak, refit the map on made-up names separate from dev and test before concluding that transfer fails.
5. Already in run_main.py: 3c scored against its own value; the "none" arm as the prior. Added: the rate of the most common answer in "none" and the bare arm.
6. Part C is read against Part B: B arm 4 is one fact in one vector, C arm 4 is about 40 words in one vector.

## Parts A-D result (2026-12-23, results_main/)
- D, held-out: known entity, no name in Phi's prompt, one state: map 58.8% [54.0, 63.8], Phi's own 68.5%, random 2.2% (n=400).
- A, familiar (80), alias match: none 20.9, deep name 42.2, Phi's own 52.8, name in English 61.2, random 16.2. Deep name minus none +21.2 [15.3, 27.2]; minus English -19.1 [-24.7, -13.8]. phi_unknown and invented: deep name minus none includes 0 (+5.2, +2.5). P2 as predicted. P1 provisional: 42% here vs 28% for the Exp C packet, but the prompts differ.
- B: FAIL. Arm 3 2.2%, 3c 2.0%, bare 1.0%. The ceiling also fails: arm 4 1.2% vs 4c 1.0%; English 99.8%. By the pre-set rule this is UNINFORMATIVE about the map: one state at the name does not hold a just-read fact even for Phi. The binding test is not triggered (it needed arm 4 to beat 4c).
- C: arm 3 minus 3c -1.2 [-4.4, 1.2]; Phi's own 4 minus 4c +5.6 [1.2, 10.6], a small real trace.

## Amendment 4 (2026-12-23, exploratory, written before running followup.py)
1. Positive control for B's null: the same contextual code path on REAL held-out facts must score well above random. If not, B has a bug.
2. How many states does a new fact need? Text "<fact sentence>\nFact: <name>"; the last k token states go onto k placeholders, then the relation is asked. k = 1, 2, 4, 8, 16, all. Phi's own states first, then Qwen's through a rotation fitted on token pairs that end at the same character in real training facts.
3. Controls: a different value for the same name, and a random map at k = all. Layer pair chosen on dev names, k = all. Results on 200 of the test names.
4. The value itself is inside the span once k is large enough, so success there means "a short sequence of deep states delivers a new fact", not that the fact was compressed.

## Follow-up result (2026-12-23, results_main/followup.json; exploratory)
- Positive control: real facts through the same contextual path, one state: Qwen 44.5% [37.5, 51.5], Phi's own 65.5%. So Part B's null is not a bug.
- New fact, last k states (Qwen / Phi's own, %): k=1 0.5/0, 2 0.5/1, 4 1.5/1, 8 10.5/22.5, 16 66.5/93, all (about 20) 69.5 [63.0, 75.5]/98.5. Different value for the same name: 0.5% right value, 73.5% its own value. Random map 0%.
- The jump comes once the span reaches the value's own tokens, so the fact is carried by a sequence, not packed into the name.
- Locked on dev: Qwen layer 7 -> Phi layer 6, rescaled ridge (78.8% on dev; rotation 75.0%). These are early layers, so this may be close to word-level transfer.

## Amendment 5 (2026-12-23, before running binding.py)
Binding at k = all, with the locked 7->6 map. The sender reads two same-relation facts about two made-up names, then "Fact: <one name>". 200 items; the asked name comes first in half. Same pass line as amendment 3: asked value minus other value 10+ points, interval excluding 0, and the gap above 0 in both orders. Arms: Qwen mapped, Phi's own, English.

## Binding result (2026-12-23, results_main/binding.json, n=200)
PASS. Qwen mapped: asked value 68.0% [61.5, 74.0], other name's value 4.5%, gap +63.5 [55.5, 71.0]; asked first +70.6 [60.8, 79.4], asked second +56.1 [42.9, 68.4]. Phi's own 99.0 / 1.0. English 99.5 / 0.5.
Limits: whole message sent (about one state per word piece), early layers (7->6), so not compression and not shown to beat a word-level link. One simple fact per name. Values are common ones Phi already knows.

## Amendment 6 (2026-12-23, after t2kj's review, before running deep_vs_word.py)
Is the binding result more than word-level transfer? Maps are fitted on English facts only, all aligned tokens. Layer pairs 0->0 (word level), 7->6, 13->10, each with rescaled ridge; 13->10 also with plain rotation.
- Test A, English binding, the same 200 items. Two fits: all training facts, and training facts with every answer used in the items REMOVED (unseen values). DEEPER HELPS if a deep pair beats 0->0 by 10+ points on the asked value, paired interval excluding 0. Otherwise the binding result is reported as word-level transfer.
- Test B, Spanish binding. Qwen reads both facts in Spanish; Phi is asked in English and must answer with the ENGLISH country name. 200 items, 27 countries whose names differ; a "strict" subset has string similarity below 0.5. CROSSES LANGUAGE if, on strict items, asked minus other is 10+ points (interval excluding 0) and it beats 0->0 by 10+ points.
- Caveat fixed now: Phi can translate Spanish words itself, so a deep pass with a 0->0 fail means the deeper ENGLISH-fitted map also covers Spanish. It does not prove the states are language-free. Phi's own states are the ceiling.

## Amendment 6 result (2026-12-23, results_main/deep_vs_word.json, n=200 each)
CORRECTION to the follow-up and binding results above. Their maps used the first 900 training facts in file order, which contain 92 publication years but no birth or founding years. With all 1,772 facts the same 200 binding items score 84.0% [78.5, 89.0] at 7->6, not 68%, and years 87.5%, not 21%. The earlier remark blaming digit splitting for the year misses at 7->6 is withdrawn. The k-sweep absolute numbers are likely understated for the same reason.
- Test A: PASS by the rule. 7->6 minus 0->0: +19.5 [12.5, 26.5]; with all used values removed from the fit +14.5 [6.5, 22.5] (77.5% vs 63.0%). The whole gain is years: 87.5% vs 3.6%. On words 7->6 is WORSE than 0->0: -5.6 [-11.1, -0.7], unseen -9.7 [-16.7, -2.8].
- 13->10 FAILS binding: asked value 32-41%, gap to the other name's value includes 0 in all four English fits. Deeper is not simply better.
- Test B: PASS by the rule, narrowly and not robustly. Strict items: 7->6 39.2%, 0->0 28.5%, +10.8 [2.3, 19.2]; unseen +11.5 [3.8, 19.2]; asked minus other +38.5 [30.0, 46.9]. Phi's own states 53.8%. Post hoc, dropping lookalikes Sweden and Turkey and adding Germany (n=105): +4.8 [-2.9, 12.4] and +7.6 [0.9, 15.2]. Phi often answers in Spanish ("Corea del Sur"), scored wrong by design. No claim of language-free meaning.
- Post hoc, credit for either language: clearly different names, deep minus word +12.4 [1.9, 22.9] in both fits; all 200 items +5.5 [-3.0, 14.0] and +3.0 [-5.0, 11.0]. Phi's own 92%. So the Spanish advantage is suggestive and changes with the scoring.

## Amendment 7 (2026-12-23, before running own_ceiling.py)
The 13->10 binding failure had no ceiling: Phi's own states were tested only at layer 6. Same 200 English items, Phi's own states at layers 0, 3, 6, 8, 10, 13, 16. If layer 10 also fails (gap interval includes 0), the failure comes from inserting a sequence that deep in the receiver and says nothing about Qwen's states or the map. If it passes with a gap above 80, the fault is in the 13->10 transfer.

## Amendment 7 result (2026-12-23, results_main/own_ceiling.json)
Phi's own states, asked / other: layer 0 100/0, 3 100/0, 6 99/1, 8 97.5/1, 10 93/2 (gap +91.0 [86.0, 95.5]), 13 82.5/2.5, 16 73.5/10.5. By the rule, the 13->10 binding failure is in the TRANSFER (map or layer pairing), not in reading a sequence at layer 10. Do not claim that middle layers cannot carry bound facts. The map was fitted on one-fact texts; whether a map fitted on two-fact texts fixes it is untested.
