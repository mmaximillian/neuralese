# Audit round 3 (sub-opus, 2026-12-23): SMOKE CLEARED. Full runs NOT yet cleared.

Checked by running the planning functions on CPU: C1 both corpora 62,505 token pairs, equal per relation, 0 misaligned, 0 first tokens (my earlier 62,501 was my own undercount: 12 texts have first tokens ending at different places); C3 layout is "Fact" ":" + Entity x k; C5 5,999/5,999 fits sit on the last name token in both models; token budgets hold with the text that follows; 2B and 2A hashes unchanged. C2, C4, C6-C10 read in code.

## Cleared now: smoke only, `--smoke` on every command
2B stage 0; names x3 layer pairs; binding ceilings, single_fact, two_fact, refs (unseen_values). Do not tune anything on smoke scores.

## Before full runs
D1. run_2b_stage0.py computes every continuous candidate on TEST before the winner is chosen. Nothing prints it, but delete it: test vectors only for the val winner.
D2. Log the English echo rows on VAL (they decide VOID) and assert all float16 states and all 8 log-probs are finite.
D3. No script computes the 2A-ii verdict across modes. Add a CPU-only merge that applies the SPEC rules in order (UNINFORMATIVE, NO_COLLAPSE, SUBSPACE, CORPUS_ONLY, else FAIL). I will recount separately from raw.
D4. Send smoke wall time, peak RSS (RSS may not count MLX GPU memory: log mx.get_peak_memory() too), and projected full time per lock hold.
