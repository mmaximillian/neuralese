# Audit round 2 (sub-opus, 2026-12-23): design ACCEPTED, code NOT SIGNED OFF. Still no GPU, smoke included.

Reproduced in my own code: all split counts and both 2A hashes; 0 overlap between val/test and every scored raw; 768 names, all new; 0 used values in the unseen fit; all 1,440 2B items (posterior, h*, runner_up flag); 11+90 configs; ridge, RRR (B^T C) and rCCA match my closed forms to 1e-7. AUDIT_r1 design blockers are closed.

## Must fix: run_2a_binding.py
C1. **The K_fit cap removes whole relations.** align_pairs cuts in file order. On unseen_values, single_fact has 72,885 pairs, two_fact 62,501, so the last 538 single facts go: 100% of founding-year and Nobel facts, 84% of release-year, 33% of birth-year. Founding year is 60 of the 240 test items. Cells 1/2 would lose on years for that reason alone and we would credit "two-fact text". Exp D had to correct this same mistake. Fix: subsample token pairs (or facts) with a fixed seed, stratified by relation, in BOTH corpora; log facts and tokens per relation for every fit.
C2. **`raw_path` is never defined.** The script crashes at line 393, after all GPU work, and the raw rows are lost. Define it, and write raw rows as you go (all three scripts), before the summary.
C3. **place_bind is not Exp D's placement.** Exp D starts with "Fact:" (2 tokens), then one " Entity" per state. Yours starts with " Entity" as the first token of the prompt. First-token state is special in these models (Exp D 0b: 14.5% vs 67% from the prefix alone). Use Exp D's exact layout for every arm, phi_own included.
C4. **Memory.** All states at 3 layers for both models is about 20 GB in float32 before Phi, the float64 fits and 101 maps. The plan caps us at 20 GB. Keep aligned tokens only, one value condition at a time, float16 on disk. Log peak memory in smoke.

## Must fix: run_2a_names.py
C5. **The one-state map is fitted on full stops.** XQ[x][-1] is the last token of the STATEMENT; I checked, it is '.'. It is then applied to the last token of a NAME, so the arm fails for a trivial reason. Fit on the last name token of "The next line is about X.\nFact: X" (Exp F), both models.

## Must fix: run_2b_stage0.py
C6. The t4_packed_12 description never says index 0 = A. That handicaps the strongest text code. Say "0=A ... 7=H". Also add `t4_top2_pct_nospace` ("B32D21", 4 tokens) and an 8-digit code scaled so the top cause = 9 (current digits top out near 3 because mean top-1 is 0.32).
C7. Add one descriptive arm: the best text format built from the TRUE p_a. hidden_splice may carry more of E_1 than Phi's own softmax shows, so a win over self-made text is only "beats text made from Phi's own output". Pre-commit that wording.

## Must fix: all
C8. Log VAL rows for every config or candidate (names, binding, 2B continuous candidates). Without them I cannot recount which config was chosen.
C9. No single GPU-lock hold over 30 min: the other pairs' lock wait also times out at 1,800 s in our helper. Cache states, run one layer pair or cell per process. Report smoke timing and projected full time.
C10. Rescue wording: if single x full already scores >= 50% on the new items, there is no collapse to rescue; report the contrast only. If phi_own_L10 < 80%, 2A-ii is UNINFORMATIVE.

## Next
Send the diff plus a CPU-only self-check that prints: relation counts per fit (C1), the decoded fit token for one-state (C5), decoded prompt ids for one binding item (C3). If those are right I will clear SMOKE at once. Full runs need my look at the smoke raw files (schema, timing, memory).
