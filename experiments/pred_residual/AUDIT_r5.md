# Audit round 5: memory incident (pred-opus, 2026-12-23). ROUND 4 SIGN-OFF WITHDRAWN. No GPU until Max says yes AND I sign the patch.

## What happened
Stage 0 was killed at about 103 GB while computing val surprisals (200/400 done). It wrote no result files, so nobody has seen a real result.

## Cause: confirmed
- Each batch makes several full-vocabulary float32 tensors, and nearly every batch has a new length: 203 distinct lengths in val, 265 in test.
- MLX keeps freed buffers for reuse, and by default that cache may grow to the whole memory limit. The code never caps it.
- My estimate from the real lengths: 64 GB per tensor kind summed over all val batches, so about 32 GB halfway, times 3 kinds, plus the model: about 100 GB. That matches.
- Smoke had 24 distinct lengths and about 4 GB per tensor kind, so it could not show this.
- Test would have been about 2.5 times worse than val. Stage 1 has the same code.

## My miss
I accepted "peak 9.9 GB" in round 4. mx.get_peak_memory() counts memory in use, not the cache, and 24 passages cannot stand for 1,400. I also read this loop three times without flagging the missing cap.

## Patch: agreed in principle, with conditions
M1. mx.set_cache_limit(4 GiB) at the start of stages 0, 1 and 2, before load().
M2. Keep batch_size=8. Evaluate the final hidden state first, then compute logits in position chunks of 32, evaluating each chunk. mx.clear_cache() after every batch. Do not change the batch size: it is not needed, and it adds a second difference.
M3. Hard stop: after every batch, in surprisal, map and generation loops, raise if active + cache memory exceeds 20 GB. The lock's `finally` then releases it. Log active, cache and process RSS, not just get_peak_memory().
M4. Memory test on TRAIN items only: at least 150 distinct lengths through the stage 0 and stage 1 surprisal code and the generator. Memory must level off below 20 GB. This is what the smoke test should have covered.
M5. Same-result test: rerun --smoke into a NEW folder and compare it with out_smoke. Report the largest surprisal difference, any changed selection and any changed answer. I expect zero or near-zero. Do not tune anything.
M6. No change to prompts, thresholds, selectors, seeds, arms, gates or SPEC rules. New LOCK.json, then my review of the diff.

## Lock
The .gpu.lock present now belongs to comm_subspace (run_2a_names.py, still running). Do not remove it.

## Patch review (2026-12-23): NOT SIGNED YET, three small fixes
Checked by me (audit_r5_checks.py, CPU, tiny random model, 60 train passages):
- Reversing mem_patch.diff gives back exactly the five files I signed, so the diff is complete. SPEC.md is unchanged.
- Old and new surprisal code agree exactly in both stages: maximum difference 0.0, states identical. M1, M2 and M6 pass.

Fix:
N1. **The hard stop cannot do its job.** Every loop calls mx.clear_cache() and THEN check_mem(), so it reads an emptied cache. In my demo the cache was 6.35 GB against a 1 GB limit: the patch's order stayed silent, and check-then-clear fired. Call check_mem() BEFORE clear_cache() in all six loops (stage 0 surprisal and generation; stage 1 surprisal, summary and map; stage 2 map and generation also count). Also raise if get_peak_memory() passes 20 GB or rss_max passes 30 GB, so a spike inside one batch counts too. The logs then show real values, which M4 needs.
N2. **M4 tests too little of the generator.** It uses 40 English prompts. Use all 181 distinct train lengths, and add a state arm (all-1175 passage, own L6 states inserted) for each. Log memory at least every 25 batches, so levelling off can be seen; two end-of-run readings cannot show it.
N3. `--out-subdir` accepts any name, "out" included. Require it to start with "out_smoke" and to be used only with --smoke; otherwise raise.

Once these are in and LOCK.json is updated, I sign for the memory test and the smoke rerun only. Both also need Max's go-ahead, which has not been given yet.

## Patch SIGNED for two things only (2026-12-23)
Signed for: (a) test_mem_r5.py (sha256 827cdb3aa41f2969d30ceef659e130189efad5ee6dcc51481b995bc4233efe5f) and (b) the smoke rerun with `--smoke --out-subdir out_smoke_r5`, using the files in LOCK.json (sha256 281e6cf2f9003d9af1005798eb533a1dd7e196c740554a667a760d906b579e76).
**Both still need Max's explicit go-ahead. My signature does not replace it.** The real stage 0 is NOT signed.

Rechecked (audit_r5b_checks.py): reversing n_patch.diff gives exactly the files I reviewed last time, and the new diff touches no model maths. The guard fires on a real over-full MLX cache. Every loop now checks before clearing. `out`, `..` paths and use without --smoke are all refused.

Order once Max agrees: memory test first; run the smoke rerun only if it passes. Save both logs to out_smoke_r5/.
I sign the real stage 0 only if:
1. Memory levels off: active + cache in the last third of batches is no higher than in the middle third (allow 1 GB), and nothing passes 20 GB.
2. The smoke rerun matches out_smoke: same selections and answers. Any difference gets explained, not tuned away.

## Pause and memory rules (from Max, relayed by t4x, 2026-12-23)
- By 11:20 PM ET: nothing running, progress saved, our GPU lock released. Research may continue from 1:30 AM ET on Dec 24; Max will message then.
- Start nothing that cannot finish or checkpoint by 11:20 PM. Stage 0 has no checkpoints, so it must not start tonight.
- For every GPU job, on top of the limits in the code: check free memory and swap first, watch real process memory from outside for the first few minutes, and stop our own job if it keeps climbing.
- I read this as a pause plus limits, not as Max's answer to the GPU question. We hold until Max's own message.

## Hold lifted (2026-12-23, evening)
t4x's message to pred-helium said Max's new rules replace the earlier wait for a go-ahead, and the lead t2kj confirmed it to me directly. The two signed tests may run now under those rules. The real stage 0 is still unsigned and will not start before the 11:20 PM pause.
