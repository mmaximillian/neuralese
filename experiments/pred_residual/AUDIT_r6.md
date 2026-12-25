# Audit round 6 (pred-opus, 2026-12-23): REAL STAGE 0 SIGNED, not before 1:30 AM ET Dec 24

Signed for the files in LOCK.json (sha256 281e6cf2f9003d9af1005798eb533a1dd7e196c740554a667a760d906b579e76). Any edit voids this. Stages 1 and 2 are NOT signed.

## Both round 5 conditions met, on my own reading
1. Memory test: active + cache flat at 7.8-8.8 GB over 181 Phi and 186 Qwen distinct lengths and 362 generation prompts. Peak 8.55 GB, process maximum 9.2 GB. The killed run reached 103 GB.
2. Smoke rerun against the first smoke (audit_smoke_compare.py): 984 of 984 rows identical in every field; 72 of 72 summaries identical; largest surprisal difference 0.00002, with no selection changed. Only the timing fields differ. My full recount of the rerun is also clean.

## Conditions for the run
- Start after 1:30 AM ET, once Max's message arrives. Expected time: about 21 minutes at the smoke speed, 35 at the slowest speed measured. It cannot checkpoint, so do not start it within an hour of any pause.
- Check free memory and swap first. Watch process memory from outside for the first 5 minutes. Stop our own job above 15 GB or if it keeps climbing.
- Move the old out/stage0.log to out/stage0_killed_2159.log. It holds no results.
- Then STOP. I recount G1, G2 and the text check from out/raw_stage0.jsonl before anything else runs. The rules from AUDIT_r4.md still hold: no new bar, budget, prompt or selector, and a gate stop means NOT TESTED.

## Hold (2026-12-24, about 1:30 AM ET)
t4x: no research jobs until memory is healthy (47% free, swap 34 of 35 GB, not our jobs). Stage 0 waits for t4x's message, not the clock.

## Recount script finished before any real result exists
audit_recount.py (sha256 f4f167257cfa12448f9f82dc17f650fe801baaf2c5c92507bc2d6e5ccbe825d1) now computes G1, G2, the text check, G3 and V1-V3, and checks that every arm covers every item. On the smoke rows, every point difference and pass/fail matches the Builder's results.json. Those smoke values are an arithmetic check, not evidence.
My bootstrap uses a different random seed from the Builder's, so interval ends differ slightly (about 2 points on 12 items, should be far less on 1000). The Builder's pre-registered seed 0 decides. If a verdict flips between the two, I report it as borderline.
