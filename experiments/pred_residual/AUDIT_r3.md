# Audit round 3 (pred-opus, 2026-12-23): SMOKE SIGNED OFF. REAL RUN NOT SIGNED OFF.

Signed for: `--smoke` only, with the files recorded in LOCK.json (sha256 790d8eedbe62d57a64616af1caa08970a01cfeabb09c4d430130fb73627cf1b6).

## Rechecked by me (audit_r3_checks.py, CPU)
- LOCK.json matches the files on disk.
- Smoke data: 12 val + 12 test items, all from train; 0 held-out ids; no shared clusters.
- answer_in_selection with every token selected: train 299/300, val 400/400, test 999/1000. The test miss is expected from round 1 (one gold is only a substring).
- Selectors: 0 violations. Random masks now differ between items.
- The new stage 2 splicing equals my own reference 24/24, and the splice changes 24/24 outputs. The leak assert fires.
- R1, R2, R4, R5, R6, R7 confirmed by reading the code. R1's memory release and R2's summaries still need the smoke logs.

## Due before the real run (does not block smoke)
P1. stage0 releases the lock while its model is still in memory during the gate arithmetic. Free it inside the lock, as the other stages do.
P2. SPEC.md is stale: the status line says Rev 2, and section 4 says 250-item chunks (code: 500). Section 2 allows up to 300 map rows in smoke (code: 80). Section 8 names surprisals_smoke.jsonl, which the code does not write.
P3. Rewrite LOCK.json after any edit and tell me exactly what changed.

## What I will read in the smoke output
1. Every raw row: my own regrade, my own rebuild of each selected set from the logged surprisals, and n_real_passage_ids = 0 for all state rows.
2. Summaries: empty rate, median kept/k, and whether they read as real summaries.
3. Peak memory per stage, and generations per second scaled to the full run.
4. Full English on 12 items should look sane. Smoke scores decide nothing else: no threshold, prompt or arm may be tuned on them.
