# Audit round 1 of SPEC.md (pred-opus, 2026-12-23): NOT SIGNED OFF. No GPU, smoke included.

## Confirmed by my own code (audit_r1_checks.py, CPU)
- All three sha256 values match. Counts 1996/300/400/1000, no duplicate ids.
- Zero title and zero paragraph overlap between any two splits. Zero id and zero title overlap with n400_router.
- 940 test clusters (887 singletons). " _" is one token, 1175. Exact offset match is 98.6% on test.
- One test gold is only a substring of the passage, not a whole word. Harmless; list the id.

Keep: HotpotQA with title components, question-blind selectors, dropping "residual", the bit disclosure, crossed positions, random_span, non-inferiority on the CI bound.

## Blockers
B1. **Possible text leak into the latent arm.** Section 3.2 sets token 1175 only at j NOT in S. It never says what token sits at i IN S before layer 6, and 3.4 says text_with_gaps uses the "exact same mask". If the real token is there, layers 0-5 read the actual English word and pass it to the question tokens, so the latent arm is text plus states. Rule: in every state arm (sparse, phi_own_L6, b=1.00) ALL N_phi passage inputs are 1175. Assert it in code and log `n_real_passage_ids` (must be 0).
B2. **phi_surprisal is not the receiver's prediction error.** It is the surprise of a Phi that has read every earlier token, including the ones we drop. The real receiver only has the gapped message. So this is small-model perplexity selection, as in LLMLingua. Remove "receiver-guided", "receiver prediction error" and "equivalent to an oracle upper bound" (nothing shows it is an upper bound). State in section 1 that the interactive predictive protocol in the plan is NOT tested.
B3. **The text bar in V3 is too weak.** first_k, idf, entities_nums and the summary are only "also reported". In 50.1% of test items the gold already sits in the first 30% of tokens, so first_k is a serious rival. Rule: LATENT_WINS requires beating the BEST English arm at b=0.30, any selector or format or the summary, picked on val. Keep the same-positions contrast as a separate mechanism line. TIE means "no difference detected", not equivalence.
B4. **WORTH IT needs the same honesty.** If V1 or V2 passes but does not beat the best cheap selector (first_k, idf, entities_nums) in the same medium with CI > 0, the headline must say "surprisal adds nothing over a cheap rule". Write that sentence into the rule now.
B5. **The summary is handicapped.** It is written without a length target, then cut at k, so at small k it loses its ending. Tell Qwen the limit ("in at most {n} words") and generate separately per budget. Fix n from k on train only. Log the uncut length and the share cut.
B6. **The compute estimate is wrong.** The spec implies 15 selector-seeds x 3 media x 3 budgets = 135 generations per item, plus anchors: about 140,000 on test. Thread 1 did 6,519 short answers in about 3 minutes, model load included, so expect well over an hour, not 15-25 minutes, on a shared GPU. Cut to:
   - b=0.30: all selectors x latent and the val-chosen text format; the other text format for phi_surprisal only;
   - b=0.10 and 0.20: phi_surprisal, qwen_surprisal, random (2 seeds) x latent and chosen text, plus the summary.
   That is about 55 per item. Report measured speed from smoke, and release the lock between chunks.
B7. **G2 failure is undefined for text.** Text arms do not depend on splicing states. Choose now. My proposal: if G2 fails, the latent arms end. Text continues only if text(phi_surprisal, b=0.30) on val is within 10 points of full English; otherwise stop. Run that check inside Stage 0, both formats.
B8. **The residual-variance diagnostic is broken.** Uncentred norms are dominated by the shared mean state, so the ratio falls below 1 with no real prediction. It also never says whether the gapped input shows token i itself. Delete it, or centre by the map_fit mean and mask position i.

## Fix while you are there
C1. Delete both "wait" passages in 3.2 and state one framing. "PASS alone" and "Text: + passage" contradict each other.
C2. "Strictly causal" is false for the 1.4% fallback: a Qwen token covering v_i can end after v_i and so contain later characters. Use the last Qwen token with v_q <= v_i, or drop the word.
C3. text_compact inserts a separator between runs: 0.69 extra tokens per payload token for random at 30%. Those breaks encode the mask, so charge mask bits to it and log `separator_tokens`.
C4. 5 test golds are 12+ Phi tokens and max_new_tokens is 12. Use 20.
C5. Holm "if making any claim": replace with "b=0.10 and 0.20 are descriptive, no claims".
C6. Power: 630 assumes a true gap of 0. If the true gap is -2 you need about 1,750, so a small real loss will probably read as FAIL. Say so.
C7. Report bridge and comparison separately. In 83 of 127 comparison items the gold is already in the question.
C8. Add limits: gold paragraphs only, no distractors; the map was fitted on the same dataset; gapped inputs save the receiver no reading compute.
C9. Log s_phi and s_qwen for every token of val and test, and the Jaccard overlap of the two selections, so I can rebuild every S. Expect high overlap. Beating qwen_surprisal is then the hardest leg of V1; failing it is a real result, not grounds to swap the control.

## To get sign-off
1. SPEC.md revised as above.
2. The scripts: common.py, stage0/1/2, analyse.py, with the smoke guard and the B1 assert. I sign off on code as well as text; none exists yet.
