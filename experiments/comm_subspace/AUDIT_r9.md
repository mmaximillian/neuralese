# AUDIT r9 (sub-opus), 2026-12-24: 2A-i primary (names, L0->L0)

**Verdict: FAIL. CONFIRMED from raw rows; low rank is worse than full rank.**
70,308 rows, 0 scorer disagreements, 0 source-fact mismatches, 101 configs x 538 val, 1,286 test facts / 1,013 subjects. 97.5% CIs, clustered by subject.

| Arm | hit |
|---|---|
| best_full (ridge_scaled_lam0.01) | 0.423 [0.388, 0.458] |
| best_low (rrr_scaled_lam0.1_r512) | 0.315 [0.283, 0.347] |
| legacy ridge_scaled 0.1 | 0.400 [0.366, 0.433] |
| random_ortho | 0.015 [0.008, 0.023] |
| phi_own | 0.824 [0.799, 0.849] |
| english_name | 0.818 [0.793, 0.843] |

- best_low - best_full: **-0.108 [-0.134, -0.083]** (years -0.096, words -0.117). The rule needed >= +0.05.
- best_full - legacy: +0.023 [+0.006, +0.041]. A small ridge-tuning gain, not a subspace result.
- Rank curve (16/32/64/128/256/512): 0.016/0.019/0.051/0.127/0.212/0.315. Still rising at the largest rank tried.
- Spelling gate: English echo on val 0.976 stripped (raw 0.803), so VALID under E1. E1 was made after seeing smoke val; the raw figure would fail 0.95. Test stripped echo: full 0.851, low 0.776.

## Redlines
1. This rejects a low-rank GAIN up to r=512 at L0->L0. It says nothing about ranks above 512.
2. L0->L0 is close to a token dictionary; do not generalise this result to mid layers.
3. Spelling often survives when the fact does not (full: 0.851 echo vs 0.423 hit). This is descriptive and does not show why recall fails.
4. L7->L6 and L13->L10 names are secondary and still pending.
