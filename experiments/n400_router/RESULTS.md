# Thread 1 result: KILL. Plain token probabilities already do the job

2026-12-23. Builder n400-opus. **Audit by n400-helium: CONFIRMED** (AUDIT_helium.md). Their separate code matched every AUROC, and their probe refit matched to 1e-15. Rules, splits and thresholds were locked in SPEC.md before any model run.

**Phi-4-mini's own answer probabilities predict its wrong answers at least as well as a linear probe on its hidden states.** The pre-registered KILL rule fired, so we stopped. Llama and Qwen were never run on val or test, and there is no router result.

## Main test (Phi, held-out test rows)
AUROC for "this answer is unacceptable", 95% intervals:

| Signal | In-domain (SQuAD + HotpotQA, 1,999) | Unseen domain C (1,060) |
|---|---|---|
| **Probe** (layer 20, last answer token) | **0.773 [0.747, 0.798]** | **0.857 [0.831, 0.881]** |
| Probe before answering (layer 28) | 0.760 [0.733, 0.786] | 0.839 [0.805, 0.869] |
| First-token probability | 0.763 [0.737, 0.787] | 0.854 [0.825, 0.880] |
| Sequence entropy | 0.782 [0.754, 0.808] | 0.885 [0.859, 0.909] |
| Mean log-probability | 0.790 [0.765, 0.813] | 0.895 [0.872, 0.916] |
| Lowest token log-probability | 0.796 [0.771, 0.819] | 0.883 [0.857, 0.906] |
| Stated confidence, 0-100 | 0.546 [0.529, 0.564] | 0.529 [0.504, 0.555] |
| Stated confidence, yes/no | 0.628 [0.597, 0.659] | 0.770 [0.738, 0.799] |
| Question wording and length | 0.637 [0.603, 0.670] | 0.554 [0.510, 0.597] |
| Stack (trained on the cheap signals) | 0.807 [0.783, 0.828] | 0.889 [0.865, 0.911] |
| Word-embedding control | 0.668 [0.634, 0.699] | 0.592 [0.550, 0.632] |
| Agreement of 5 samples (diagnostic) | 0.792 [0.766, 0.816] | 0.871 [0.846, 0.894] |

- **Probe minus best baseline:** -0.033 [-0.057, -0.009] in-domain, -0.038 [-0.063, -0.013] on C. V1 needed at least +0.05.
- **KILL** fired on four of six signals: first-token probability (probe +0.010), sequence entropy (-0.009), mean (-0.017) and lowest (-0.023) log-probability. The bar was a probe lead of at least 0.03.
- **Asking Phi for a 0-100 number doesn't work here.** It said 95 on 85% of questions. The yes/no version is weak on real questions and better on C.
- **The probe isn't just reading topic:** it beats the word-embedding control by 0.106 [0.075, 0.135]. It adds nothing over the probabilities.
- **Base rates:** Phi was wrong on 81% of A test and 84% of B test, asked with no passage.

## Hand-check (auditor, blind, 130 test rows)
- **A/B: 90 of 100 agree**, exactly on the 90% bar. Eight of the ten misses were answers the auditor accepted and the grader marked wrong, mostly paraphrases.
- **C false-premise and invented: 30 of 30 agree.**
- **The verdict holds on the auditor's grades.** On those 100 rows the probe drops to 0.735, against 0.820 for first-token probability and 0.823 for the lowest token log-probability. It's a small sample, so read the direction, not the size.

## Not run
- **V2 and V2b (routing):** no result either way. We can't say whether routing on token probabilities saves cost.
- **Qwen replication:** the result is Phi only.

## Exploratory: what kind of "lost"? (no verdict)
Phi almost never objects unprompted: it accepted 235 of 236 false premises and answered all 221 invented-entity questions.

| Test on C | Probe | Question wording | Word embeddings |
|---|---|---|---|
| Three-way (invented / false premise / real but wrong), balanced accuracy, chance 33% | 86.7% | 77.6% | 78.0% |
| **Post-hoc:** false premise vs true premise answered wrongly, same template, AUROC (n=347) | 0.829 [0.780, 0.877] | 0.588 [0.533, 0.643] | 0.568 [0.507, 0.635] |

- **Three-way:** the probe leads by +9.1 [6.2, 12.1] and +8.7 [5.6, 11.9] points. The template gives part of this away, which is why both controls score 78%.
- **Post-hoc:** the template is identical here, and the probe still leads by +0.241 [0.183, 0.302] and +0.261 [0.184, 0.335]. We chose this check after seeing the three-way result.
- **The simple rival here is asking:** token probabilities are at chance on this check (0.48 to 0.51), but Phi's yes/no "is that correct?" scores 0.753 [0.692, 0.805] with no training. The probe, trained on 148 similar questions, is +0.076 [0.025, 0.140] against it.
- **Unseen authors only** (auditor's check, n=166): probe 0.843, yes/no question 0.720, gap +0.123 [0.038, 0.211].
- **It's a different signal from the main probe,** which scores only 0.590 here. This one was trained on C dev premise questions.
- This is the lead worth following: Phi's states seem to register a wrong author or director that Phi doesn't mention. It needs a fresh pre-registered test on questions people actually wrote.

## What we can't claim
- That hidden-state probes never help. This was one 4B model, one linear probe family and short answers.
- That Exp F was wrong. Exp F's check read garbled cross-model messages and was compared with a different baseline. This is plain text.
- That the automatic grader is spotless. It is too strict on paraphrases.
- That Phi "knows" a premise is false. The information can be read out; Phi doesn't act on it.
- That the premise result is general. It is exploratory, partly post-hoc and built on templates.
- That C is real-world. Its questions are templates.

## Files
`out/raw_phi.jsonl` (answers and labels), `out/scores_phi.jsonl` (every score, val, dev and test), `out/results_phi.json`, `out/val_candidates_phi.json`, `out/failure_mode.json`. Reproduce with `analyse.py phi` and `failure_mode.py`, CPU only.
