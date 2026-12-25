# Audit round 0: what SPEC.md must settle (pred-opus, 2026-12-23)

Written before SPEC.md existed. This is not a sign-off. No GPU run, smoke included, until a later round says SIGNED OFF.

## Fatal if left open
F1. **Who computes the surprise?** Phi cannot measure surprise at positions it has not received. "Receiver-guided" must be one of these, named and costed:
   (a) the sender runs its own copy of Phi. Legal, but then it is "sender simulates receiver", and it needs Phi's weights;
   (b) an interactive protocol in which Phi predicts from what has arrived so far. Uplink messages and rounds count as cost;
   (c) Phi scored on the full passage. This is an ORACLE: ceiling only, never a PASS arm.
   Sender-only means Qwen's own surprisal, under the same formula and the same context.
F2. **Does the selector see the question?** If yes, Qwen can just send the answer, and "Qwen answers, sends <= k tokens" and "send the sentence that best overlaps the question" become mandatory rivals. I recommend question-blind for every primary arm.
F3. **Is it a residual?** A residual is (mapped sender state minus the receiver's predicted state), added back by the receiver. Dropping positions and sending raw L7 states is "sparse states". Define the predictor and the add-back, or drop the word "residual" from every claim.
F4. **Medium and selector must be crossed.** Identical selected positions in the latent and text arms: {receiver-guided, sender-only, random} x {L7->L6 states, English tokens}. Otherwise the comparison confounds what was sent with how.
F5. **One cost ledger.** Fix one denominator (Phi tokens of the full passage) and k = floor(b*N) for both media. Qwen and Phi tokenise differently, digits above all. Charge position information, gap markers, any skeleton and any uplink. Original position ids kept for spliced states are free side information: give the text arm the same, or charge for it. Also print bits: one state is 3,072 floats, one token about 18 bits. Equal counts are NOT equal bytes, so the plan's "matched byte/token cost" cannot hold for both.

## Thread 1 changes the design
F6. The N400 probe was KILLED on plain text (0.773 against 0.796 for lowest token log-probability). Primary signal: plain token surprisal. The probe is secondary at most.

## Statistics
S1. WORTH IT is non-inferiority: the LOWER bound of the paired CI for (arm minus full context) must be above -5 points. A point estimate within 5 is not a pass. "Full context" is Phi reading the full ENGLISH passage, not the full latent message.
S2. One primary budget and one primary medium, fixed now. Other budgets are secondary or Holm-corrected. PASS needs all of: non-inferior, beats random, beats sender-only, at that same budget.
S3. Cluster by article title, not by question or passage. Split by title. At 20% discordant pairs a 5-point margin needs roughly 630 independent items for 80% power, and more with clustering: plan for >= 1,000 questions over >= 100 titles. SQuAD dev has only 48 titles.
S4. Random selection: >= 5 seeds, averaged per item, plus a random arm matched on span lengths.
S5. One metric and one grader, fixed before the run, with all gold answers and the same prompt and max tokens in every arm.
S6. sha256 of the sorted test ids in SPEC.md. Test titles must be absent from the map fit, val, smoke and Thread 1's rows. Smoke is train-only, enforced in code.

## Gates, in order
G1. Headroom on val: full English minus no-passage (and minus skeleton-only) >= 25 points. Otherwise UNINFORMATIVE.
G2. Same-model ceiling: Phi's own L6 states spliced into Phi at the same masks. Fix the numeric bar now. If it fails, stop before loading Qwen.
G3. 100% L7->L6 states on full passages. Exp D showed about 20-token statements only. If the full message fails, the sparse latent arms cannot pass; run the text arms alone.

## Rivals the text side must include
T1. The same selected tokens as text, with and without gap markers; format picked on val.
T2. A question-blind summary by Qwen, cut to k tokens. This is the honest "plain English" bar.
T3. Cheap selectors at k: highest IDF, names plus numbers, first k tokens. SQuAD answers are mostly names and numbers, so surprisal may win only by finding those.
T4. Per arm, report how often the gold answer is inside the selected positions, and accuracy split by that.

## Redlines already known
- Dropping low-surprise tokens from English is existing work (Selective Context, LLMLingua). A text-diff win is a replication, not a discovery.
- L7 states carry context from neighbouring tokens, so a "10%" latent message can hold information from dropped positions. Disclose it.
- Nothing here can show that this is how brains communicate.

## Raw log needed for my recount
One row per item x arm x budget x seed: item id, title, split, medium, selector, budget, N_phi, k, states or tokens actually sent, selected positions, raw output, golds, correct, answer_in_selection.
