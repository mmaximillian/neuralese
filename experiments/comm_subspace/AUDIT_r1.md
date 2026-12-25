# Audit round 1 of SPEC.md (sub-opus, 2026-12-23): NOT SIGNED OFF. No GPU, smoke included.

Good and keep: same-λ-grid rule, 2x2 with matched K_fit, unseen_values primary, top1_matched control, bit disclosure, no-claim list. The 1,446 / 1,824 / 6,452 / 8,770 counts reproduce in my own code.

## Blockers: Part 2B
B1. **The task does not exist yet.** 2B-1 offers "compact tables OR clue elimination", "e.g.", "we should test". Same for soft_embed_plus_k4 (three definitions). Fix ONE generator, ONE prompt, ONE definition per arm. Balance h* and argmax(p_A) over A..H.
B2. **The k=1 text bar is too weak.** I checked Phi's tokenizer: all 56 ordered letter pairs ("BD") are ONE token, so one token carries the ranked top 2. Four tokens carry a full ranking ("BDACHFEG") or 12 digits ("050421180205" = 4 tokens). Add `t1_top2_pair`, `t4_full_rank`, and a 12-digit code. Assert counts in context (" 52110000" is 4 tokens, "52110000" is 3).
B3. **The PASS rule lets us dodge the strongest text.** Passing against "natural English" while losing to the digit code is not beating same-token-budget text. PASS = beats the best text of ANY format at <= k tokens, picked on val. Natural English is a secondary line.
B4. **Too many ways to pass.** "acc OR kl OR brier", up to 4 arms, "at least one" contradicts "winner on val". Fix: one continuous arm per k chosen on val; two tests (k=1, k=4) with 97.5% CIs; ONE primary metric. I propose KL(p*||q_B) after one temperature per arm fitted on val, plus test accuracy no lower than text's. Without the temperature step, a vector that merely makes Phi less confident wins KL/Brier with no information. `kl` and `soft_kl` are the same quantity as written; delete one.
B5. **Missing neutral control.** Choosing the max-L1 same-argmax donor makes the swap actively misleading, so beating it is easy. Keep it, and add `argmax_mean_vec`: the average vector over TRAIN items with the same argmax. PASS must beat both. Log donor IDs.
B6. **No headroom rule.** On CPU, report the ideal-observer accuracy and KL for E_2 plus each text format. On val, `full_text_probs` must beat the best <=k text, and the E_1+E_2 oracle must beat top-1 text by 15 pts. If not: verdict UNINFORMATIVE, not FAIL and not PASS. Task redesign on train only, at most 2 rounds, each logged. The draft says "CPU/val", but this check needs the model and must not touch val.
B7. **Same source for all arms.** State that every text format and soft vector is built from the same p_A (Phi's own softmax after E_1), not the true posterior. All arms, text and vector, get the same length explanation of what the message means.
B8. **"Dual-stream" is not tested.** E_2 is B's own evidence, not a text stream from A. Either add text+vector vs text at equal total tokens (1+k), or drop the word from every claim.
B9. **Cross-model 2B is not specified.** 2A has maps for 0->0, 7->6 and 13->10 only; Stage 0 may pick layer 16/22/26. soft_embed on Qwen also needs Phi's vocabulary table or an L0 map. Mark 2B-3 "needs a new amendment and sign-off".
B10. runner_up_decisive: fix a minimum test n (>= 100) by construction.

## Blockers: Part 2A
A1. **Selection is still open.** "OR evaluate the full λ if runtime permits", "max 2 λs", "wait". Write the exact list of configs run on Phi, and give RRR and full-rank ridge the same λ values (now 0.01-3 vs 0.01-10).
A2. **RRR formula does not minimise its stated objective.** With a ridge penalty, take V_r from B^T (G + λI) B (= B^T C), not B^T G B. I checked numerically at λ=0.1, 1, 3: the spec's version is worse each time.
A3. **Cell 1 is mislabelled.** "The next line is about {s}.\nFact: ..." is Exp F's text. The Exp D fit that FAILED binding was `ctx()`: "<statement> <value>.\nFact: <name>", all aligned tokens but the first. Use that for single_fact, or Cell 1 is not the failure we are explaining. State which tokens enter each fit. Add one historical anchor (Exp D settings, minus fresh subjects) on the new items.
A4. **One primary test each.** 2A-i: L0->L0 primary; L7->L6 and one-state secondary. 2A-ii: two x low vs two x full, unseen_values, on `asked`; pick `asked`, not "asked (or gap)". Gap CI > 0 in BOTH orders. If overall 2A is "i OR ii", each uses a 97.5% CI.
A5. **Exclusion list has holes.** followup_raw.jsonl is missing: 80 made-up names appear only there. binding_raw.jsonl has no `name` field, so parse `msg`. Also 6 fresh subjects have a same-title twin in map_pool under another prefix (e.g. "Americanah", "The Hunger Games"): drop by normalised title. 97 fresh names occur as an OBJECT in map_pool (authors, parents); remove those facts from the fit or report results without those items.
A6. Binding: each invented name used once, so items are independent; delete the "where possible - wait" text.
A7. Spelling test: include phi_own states, and choose the echo prompt on map_pool only. If English echo < 95% on val, the diagnostic is void, not reinterpreted.
A8. Limit to pre-commit: L0->L0 is close to a token dictionary. A low-rank win there is not evidence for a mid-layer "communication subspace".

## To get sign-off
1. Rewrite with no "OR", "e.g.", "wait", "if runtime permits" in any rule.
2. Do the CPU prep NOW (allowed): splits, binding items, 2B items, token-count asserts, ideal-observer table. Put the sha256 values in SPEC.md. They are currently missing.
3. Send me the run scripts with the smoke guard, plus the raw JSONL schema: item id, cluster id, split, arm, config, raw text, the 8 raw log-probs for 2B, donor id.
