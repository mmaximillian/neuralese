# Thread 2 final audit (sub-opus), 2026-12-24 17:00 ET

**No test supports a gain from low-rank maps or continuous payloads.** All 2A and 2B verdicts were recounted from raw.jsonl with my own scorers and bootstraps. 0 scorer disagreements in 2A; 0 posterior mismatches in 2B. Brackets are 97.5% CIs.

| Test | Role | Verdict | Key number |
|---|---|---|---|
| 2A-i names L0->L0 | primary | **FAIL** | low - full -0.108 [-0.134, -0.083] |
| 2A-ii binding L13->L10, unseen_values | primary | **CORPUS_RESCUE_ONLY** | low - full -0.008 [-0.037, +0.017]; two-fact full 0.529 [0.454, 0.600] |
| 2A-i names L7->L6 | secondary | FAIL | low - full -0.026 [-0.040, -0.012] |
| 2A-i names L13->L10, 1 state | secondary | FAIL | low - full -0.012 [-0.033, +0.008] |
| 2A-ii binding, all_values | secondary | CORPUS_RESCUE_ONLY | low - full 0.000 [-0.029, +0.029]; two-fact full 0.575 [0.504, 0.646] |
| 2B Stage 0, k=1 and k=4 | primary | **UNINFORMATIVE** | headroom gate failed; no cross-model run |

`all_values`: single full 0.296 [0.229, 0.362], single low 0.292 [0.225, 0.358], two-fact low 0.575 [0.504, 0.646]; two-fact full - single full +0.279 [+0.208, +0.354]; two-fact full words 0.800, years 0.350. The fit text may contain test answers here, so it is not evidence of generalising to new values. The ceilings use no map and are shared with unseen_values.

## What can be claimed
- At L13->L10, fitting the linear map on two-fact text raised binding from 0.279 to 0.529 on unseen values, without any gain from low rank.
- In every test, the selected low-rank map gave no gain; the CIs exclude the pre-set +0.05.

## What cannot be claimed
1. "A low-dimensional communication subspace was found." Every low-rank winner is r=512, the largest rank tried. Ranks above 512 were not tested.
2. "Low rank equals full rank." There was no equivalence test. At L0->L0 and L7->L6 it is worse.
3. "Two-fact training solves binding." It is far below the 0.912 ceiling, mostly words (0.817) not years (0.242), and on the primary test the CI includes the 0.50 bar.
4. "Two-fact training is needed for binding." L7->L6 fitted on single facts scores 0.696 [0.629, 0.762].
5. "Subspaces do not exist or do not matter." These are closed-form linear maps for one model pair (Qwen3-4B -> Phi-4-mini).
6. Anything about mid layers from L0->L0, which is close to a token dictionary.
7. "Continuous payloads fail" or "win" from 2B. UNINFORMATIVE is neither.

## Deviations
- 2B ran in full by accident (a `--smoke` bug), without my clearance, and went over the 30-minute lock cap. Its val and test items are spent.
- The echo gate was changed to prefix-stripped scoring after seeing smoke val (0.976 stripped, 0.803 raw).
- The binding ceilings ran on an earlier version of the script.
- Memory: three extraction steps passed the 18 GB limit (18.45, 19.48, 19.38 GB, sub-helium's logs) before the check stopped them; they resumed from saved caches at about 13.4 GB. The limit is checked between steps and is not a hard wall. summary.json peaks do not show this.

## Files
Details: AUDIT_r4.md (2B), AUDIT_r8.md (binding), AUDIT_r9.md and AUDIT_r10.md (names).
Recount scripts: audit_bind.py, audit_names_2ai.py, audit_verdict_2aii.py, audit_verdict_2aii_all.py, audit_contrasts_2aii.py. Run from this folder.
