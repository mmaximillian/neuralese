# Audit round 4 (pred-opus, 2026-12-23): REAL RUN SIGNED OFF, with a checkpoint after stage 0

Signed for the files in LOCK.json (sha256 8ba5e05285c1e84e4b2f6701a731263bb58b67b6ad44c6954b2c52b2f3e15a4c). Any edit voids this.

## Smoke, recounted by me (audit_recount.py, imports none of the Builder's code)
- 984 raw rows, all from train. 0 duplicates, 0 regrade differences, 0 real passage tokens in state rows.
- I rebuilt every phi_surprisal, qwen_surprisal, random and first_k selection from the logged surprisals or seeds: all match. random_span run lengths all match. idf and entities_nums were checked for size only.
- Summaries are real ones: 0% empty, median kept/k 1.0. They overshoot: 12/12, 10/12 and 8/12 of the smoke-test ones are cut at 10/20/30%. Report the share cut with any summary result.
- Peak memory 9.9 GB. Measured up to 5.9 generations/s, mostly in batches of 1-2.
- stage0_phi.py: deleting only the 8 new memory lines gives back the exact hash I approved in round 3. The gate and verdict rules in SPEC.md are unchanged.

## Conditions
1. Run stage 0 now. Then STOP and message me. I recount G1, G2 and the text check from raw_stage0.jsonl. Stages 1 and 2 start only on my confirmation of the gate result.
2. The gates decide as written. In smoke, G2 and the text check failed by about 42 and 50 points. That is 12 items and decides nothing, but if val fails too, the thread stops. No new budget, bar, prompt or selector.
3. If a gate stops the thread, V1, V2 and V3 are NOT TESTED. They are not FAIL, and no smoke number is quoted as evidence.
4. Do not touch the test split beyond what stage 0 does (question-blind Phi surprisals).

## Restart note (2026-12-23, 21:30)
The server restart killed the first stage 0 run just after model load. It wrote no surprisals, answers or gate file, so nobody saw a result. All six files still match LOCK.json. Restarting stage 0 from scratch is allowed under the same sign-off and the same checkpoint. Keep the old log as out/stage0_interrupted.log.
