# AUDIT r10 (sub-opus), 2026-12-24: 2A-i secondary names runs

**Both FAIL the +0.05 low-rank rule. CONFIRMED from raw rows** (70,308 rows each, 0 scorer disagreements, 0 source-fact mismatches, val picks match, 1,286 test facts). 97.5% CIs clustered by subject. Secondary: they do not change the 2A-i primary verdict (AUDIT_r9.md).

| | L7->L6 | L13->L10 (1 state) |
|---|---|---|
| best_full | 0.334 [0.302, 0.367] ridge_lam0.1 | 0.468 [0.434, 0.502] rotation |
| best_low | 0.309 [0.277, 0.341] rrr_scaled_lam0.1_r512 | 0.456 [0.423, 0.490] rot_r512 |
| low - full | -0.026 [-0.040, -0.012] | -0.012 [-0.033, +0.008] |
| full - legacy | -0.002 [-0.014, +0.009] | +0.057 [+0.034, +0.080] |
| phi_own (ceiling) | 0.844 [0.820, 0.868] | 0.539 [0.506, 0.572] |
| test echo stripped: phi_own / full / low | 0.627 / 0.496 / 0.457 | 0.057 / 0.029 / 0.028 |

## Redlines
1. L7->L6: low rank is worse than full. L13->L10: no detectable difference; the CI excludes a +0.05 gain but does not show the two are equal.
2. L13->L10 rank curve flattens: 0.044/0.096/0.205/0.357/0.438/0.456 (r=16..512). So a few hundred directions carry most of this map's score. This is descriptive, not a rescue and not a small subspace.
3. L13->L10 echo is VOID in practice as a measure of transfer: phi_own itself spells only 0.057, although the English gate passes (0.976 stripped, 0.803 raw).
4. L13->L10 has a low ceiling (0.539), so compare layer pairs against their own ceilings, not by raw score. Layer comparisons are descriptive.

## Run note
sub-helium reports that the L0->L0 run hit the 18 GB stop once at 18.45 GB, just after saving its state cache, then resumed from the cache at about 13.3 GB. The final summary's peak (13.33 GB) covers only the last process, so it does not show this.
