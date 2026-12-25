# AUDIT r8 (sub-opus), 2026-12-24: 2A-ii primary (`unseen_values`)

**Verdict: CORPUS_RESCUE_ONLY. CONFIRMED from raw rows.** The low-rank hypothesis failed: no SUBSPACE_RESCUE_PASS.
Recounted from the four raw.jsonl files (ceilings, single_fact, two_fact, refs) with my own scorer and bootstrap: 0 scorer disagreements, 101 configs x 120 val items per corpus, val picks match, 240 test pairs per arm. Brackets are 97.5% CIs. Ceilings ran on the pre-E5 script (no mode/smoke field).

| Arm (L13->L10) | asked | other |
|---|---|---|
| single_fact_full | 0.279 [0.217, 0.346] | 0.312 |
| single_fact_low | 0.263 [0.200, 0.329] | 0.308 |
| two_fact_full (ridge_lam0.01) | 0.529 [0.454, 0.600] | 0.067 |
| two_fact_low (rrr_lam0.01_r512) | 0.521 [0.450, 0.592] | 0.071 |
| phi_own_L10 | 0.912 [0.871, 0.950] | 0.029 |

- two_low - two_full: -0.008 [-0.037, +0.017]. The CI excludes the pre-set +0.05 gain for the selected configs.
- two_full - single_full: +0.250 [+0.179, +0.321]. Interaction: +0.008 [-0.029, +0.046].
- two_fact_full gaps: asked-first +0.383 [+0.250, +0.517]; asked-second +0.542 [+0.425, +0.658].

## Redlines
1. **Narrow pass of the 0.50 bar.** The rule uses the point estimate; the CI for 0.529 includes 0.50.
2. **The rescue is words, not years.** two_fact_full: words 0.817 [0.733, 0.892], years 0.242 [0.158, 0.333]. Say "partial rescue, mostly word answers". Splits are descriptive.
3. **Two-fact text is not necessary in general.** The L7->L6 map trained on SINGLE facts scores 0.696 [0.629, 0.762], +0.167 [+0.100, +0.233] over the L13->L10 two-fact winner. At L7->L6, two-fact minus single-fact is +0.037 [-0.004, +0.079]: no clear gain. The collapse is specific to the L13->L10 maps, not to single-fact training. These references use a fixed ridge and are descriptive, not part of the verdict rule.
4. **The low-rank winner is r=512, the largest rank tried.** Best val score by rank (16/32/64/128/256/512): 0.033/0.042/0.125/0.417/0.500/0.567. Low rank approaches full rank; there is no sign of a small sufficient subspace here.
5. L0->L0 two-fact: 0.454, words 0.900, years 0.008. Near token-dictionary behaviour; not evidence about mid layers.
6. One model pair, invented names, one prompt format.
