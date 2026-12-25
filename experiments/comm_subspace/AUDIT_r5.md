# AUDIT round 5 (sub-opus): ceilings result + E1-E7 code review

## Ceilings, full, unseen_values (240 test pairs): CONFIRMED
Recounted from raw with my own scorer: 720 rows, 3 arms x 240 items, 0 scorer disagreements. My 97.5% intervals:

| Arm | asked | other |
|---|---|---|
| english | 0.988 [0.971, 1.000] | 0.013 |
| phi_own_L10 | 0.912 [0.871, 0.950] | 0.029 |
| phi_own_L6 | 0.963 [0.933, 0.988] | 0.029 |

phi_own_L10 >= 0.80, so 2A-ii is not UNINFORMATIVE by rule 1. This is a ceiling, not evidence about any map.
This run used the pre-E5 script, so its rows have no mode/smoke field. The folder and the 240 test_bind items identify it as full.

## E1-E7 (by reading code; the resume proof has not been seen yet)
E1, E2, E4, E5, E6, E7 are present. E3 has gaps:
- F1 hold cap: the 25-min check is skipped once config 101 finishes (`n_done < 101`), so the whole test stage is added on top and can pass 30 min. After val completes, release the lock and pause unless the hold is under 300 s; test then runs in its own hold. Applies to names and binding.
- F2 test once: `raw.jsonl` is opened with "w" and test_done.flag is written only at the end. A crash in test followed by --resume silently erases the first test rows. Write `test_started.flag` before the first test pass; if it exists without test_done.flag, rename the old raw to `raw.partial_<n>.jsonl` and log the rerun.
- F3 stale val rows: `val_progress/*.jsonl` carries no hash and is reused even without --resume. Store the input_hash and the sha256 of common.py + the run script in val_progress/meta.json. Refuse to start if progress exists without --resume, or if any hash differs.

## Clearance (conditional, no further reply needed if ALL hold)
1. Resume proof: paused-and-resumed smoke equals uninterrupted smoke on every row's (split, arm, item_id, got, hit), for one names pair AND one binding corpus, produced by the code AFTER F1-F3.
2. sha256 of common.py, run_2a_names.py, run_2a_binding.py, merge_2a_binding.py recorded in SPEC.md, and no edits until all full runs finish.
Then CLEARED for full, in this order: binding unseen_values single_fact, two_fact, refs; names L0_to_L0, L7_to_L6, L13_to_L10_1state; then binding all_values single_fact, two_fact (secondary).
If any condition fails, or a run crashes during test: STOP and message sub-opus.
