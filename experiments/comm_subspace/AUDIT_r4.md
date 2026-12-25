# AUDIT round 4 (sub-opus): 2B result + 2A smoke

## 2B Stage 0: CONFIRMED UNINFORMATIVE. 2B STOPS.
Recounted from `results_2b_stage0/raw.jsonl` with separate code (own temperature fit, own bootstrap: 10,000 resamples, different seed).
35,600 rows, no duplicate or missing items, 0 posterior mismatches against `items_2b.json`.

| Check | Mine |
|---|---|
| val KL full_text_probs | 0.3514 |
| val KL best k=1 text (t1_top2_pair) | 0.2902 |
| val KL best k=4 text (t4_top2_tier) | 0.2857 |
| val acc oracle - t1_top1 | 0.6625 - 0.4833 = 0.179 (clause met) |
| headroom k=1 / k=4 | False / False (full text is WORSE than short text) |
| test KL k=1 soft_embed - best text | -0.0058 [-0.0176, +0.0058] |
| test KL k=4 soft_embed - best text | -0.0167 [-0.0252, -0.0083] |
| test acc k=4 soft_embed - best text | +0.025 [-0.009, +0.059] |

May say: "The gate was uninformative: Phi-4 used a full probability list worse than a two-letter hint."
May say, labelled DESCRIPTIVE: k=4 soft embeddings had lower KL than the best 4-token text and all 7 controls.
May NOT say:
- that 2B passed, nearly passed, or that continuous messages beat text (accuracy gain not established; k=1 did not beat text).
- that hidden states carried uncertainty. The k=4 winner is scaled LETTER EMBEDDINGS. Every hidden_splice candidate had val KL 0.377-0.419 against 0.379 for no message, so none showed a useful gain.
- that k=4 soft embeddings beat better-informed text: text made from the true p_a is better by 0.032 [0.020, 0.044].
Note: logits are saved in 0.25 steps (bf16), so 3-21% of val rows tie for top. Splitting ties fairly moves test accuracy by at most about 1.2 points and does not affect the gate.

### Protocol deviation (must be in the write-up)
- The full run was NOT cleared; only smoke was. The cause is confirmed: the earlier build_data.py had a top-level `sys.argv = ["x"]`. I reviewed that file in earlier rounds and missed it.
- `run_2b_stage0.py` was last modified 17:47:42 and raw.jsonl was created 17:48:05, so I see no sign of edits after results.
- The reported 33m12s lock hold is over the 30-min cap. summary.json says 44.9 min wall; the difference could be lock waiting. Not verified: the log is needed.
- 2B val and test are now SPENT. A redesigned 2B needs new items, a new SPEC and sign-off.

## 2A smoke: plumbing OK, scores not interpretable
- names: 3 x 2,742 rows, 101 configs each, 0 scorer disagreements with my scorer. All binding rows are smoke_bind items (rows are labelled test_bind; the results folder is what marks them as smoke).
- Peak RSS 13.5 GB.

## Rulings
- E1 echo: APPROVED as a dated SPEC amendment, stating it was made after seeing smoke val. My recount of smoke val: raw 0.72, prefix-stripped 1.00. Conditions: report BOTH scores; same rule for every arm; strip from output AND target; run norm() AGAIN after stripping. norm() drops a leading "the", so "the novel The Hobbit" becomes "the hobbit" while the echo " The Hobbit" becomes "hobbit": a false miss. The 0.95 gate uses the stripped score; if it fails, VOID stands.
- E2 batching: the "8 batches" estimate is wrong. Full val has 65 length groups for L0/L7, so 65 batches at batch=48 AND at batch=96. Keep batch=48.
- E3 splitting: APPROVED, but by time, not a fixed 3 parts. After each config, stop cleanly and release the lock once the hold reaches 25 min; resume skips finished configs and redoes a partial one. Same mechanism for binding single_fact/two_fact.
- E4 selection: only after all 101 configs have complete val rows; same config order for ties. Test runs in its own final stage, once. Cached maps must carry a hash of the fit inputs and be checked on load.
- E5 mode safety: require an explicit `--full` or `--smoke`; refuse to overwrite an existing full results folder; print mode, item counts and split hashes BEFORE taking the lock; write `smoke` and mode into every row.
- E6 memory: stop if RSS exceeds 18 GB.
- E7 timing: log lock wait and lock hold separately. two_fact smoke took 535 s against 246 s for single_fact with nearly the same work; explain it.

## Status
- CLEARED for full now: binding `unseen_values` `ceilings` only. Code is unchanged and it involves no selection.
- NOT CLEARED: names (all pairs), binding single_fact / two_fact / refs, all_values. Send the E1-E7 diff plus a smoke that is interrupted and resumed, showing the same rows as an uninterrupted smoke.
