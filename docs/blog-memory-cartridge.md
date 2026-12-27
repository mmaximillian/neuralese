# Cracking 20-fact zero-gradient memory in one model, and the geometry blocking cross-model cartridges

We built Experiment 3 ([memory_cartridge/](../experiments/memory_cartridge/)) to test a concrete systems idea: can one 4B language model package 20 newly learned facts into a closed-form weight patch (a "memory cartridge") and hand it to a different vendor's 4B model with zero fine-tuning and zero prompt tokens?

Inside one model (`Phi-4-mini-instruct`), 20 simultaneous zero-gradient edits now hold `79.3%` bare-name recall (`68.1%` paraphrase recall) with `0.00%` in-stack confusion, `1.19%` held-out leakage, and `2.14` points of collateral damage on real facts. Across models (`Qwen3-4B-Instruct-2507` into `Phi-4-mini`), single-edit zero-gradient transfer beat our previous baseline on every metric (`35.7%` vs `27.1%` recall, `31.4%` vs `21.0%` paraphrase, `0.03` points collateral, `8.57%` vs `11.90%` leak). That cross-model transfer still failed name-specificity (`NAME_SPECIFIC = FALSE`) and collapsed under 20-edit stacking (`9.3%` recall, `8.71` points collateral, `STACKS = FALSE`).

An independent CPU audit recounted all `44,660` raw evaluation rows (`14,980` in Stage 0 and `29,680` in Stage 1) with zero grading discrepancies and surfaced two surprises that changed our engineering roadmap ([AUDIT_NEON_HIGH.md](../experiments/memory_cartridge/AUDIT_NEON_HIGH.md)). Inside one model, a simple joint Gram solve did almost all the stacking work. Across models, a clean single-edit ablation nearly tricked us into thinking cross-model keys were solved, until a residual-stream SNR reconstruction proved key error itself still breaks both specificity and stacking.

## Thread 3 baseline limits: cross-name leakage and stacking collapse

Our predecessor experiment (`experiments/fast_engram/`, Thread 3) showed that a single rank-1 MLP edit mapped from `Qwen3-4B` layer 11 into `Phi-4-mini` layer 8 could inject a brand-new entity fact with zero gradients (`43.7%` bare-name recall, `0.73` points collateral). Two failure modes made it unusable as a real memory mechanism:

1. Cross-name leakage: editing one invented person caused the model to blurt out that person's attribute for other invented names of the same relation `15.5%` of the time on transferred edits (`15.9%` even for `Phi-4-mini`'s own edits).
2. Stacking collapse: piling 20 transferred edits into one layer collapsed recall to `4.3%` and caused `19.43` points of collateral damage on real world facts (`15.0%` recall and `11.00` points damage with a joint solve).

Before touching `Qwen3-4B`, we gated Experiment 3 on a strict Stage 0 test inside `Phi-4-mini` alone (`s0`, 140 brand-new invented entities grouped into 7 stacks of 20). The plan combined three pieces: spreading edits across 4 to 6 consecutive MLP `down_proj` layers (MEMIT-style), solving all 20 edits simultaneously via damped dual Woodbury normal equations, and adding a fact-free contrastive background covariance (`C_bg`, built from 120 unseen synthetic names) to punish firing on generic unfamiliar names.

## Joint Gram solving drove 20-edit stacking inside one model

Stage 0 cleared every pre-registered gate on `s0`. Our locked 6-layer iterative MEMIT + `C_bg` configuration (`layers [6..11]`, `beta = 50`, `center = True`, `rho = 0.1`, `alpha = 1.5`) retained `99.1%` of single-edit recall at 20 stacked edits (`79.3%` vs `80.0%`), held held-out leak to `1.19%` (`+0.5` point rise over unmodified), hit `0.00%` in-stack leak (`0/140` entities), and kept collateral damage at `2.14` points (`p95 = 3.7`, worst group `4.0`). A simpler static 4-layer window (`[5..8]`) landed right beside it (`76.4%` recall, `68.6%` paraphrase, `1.19%` / `0.00%` leak, `1.43` points collateral).

The ablation table told a much more specific story than "multi-layer MEMIT fixed everything." When we compared our 6-layer MEMIT stack against a single-layer `L8` joint Gram solve with no `C_bg` (`single_layer_t3_stack20_joint`), the two arms were statistically tied on recall, paraphrase, and collateral:

- Single-layer `L8` summed edits collapsed to `12.1%` `q0` recall (`12.6%` paraphrase, `7.14%` in-stack leak).
- Switching that same single layer `L8` to a joint Gram solve jumped `q0` recall to `75.0%` (`100%` retention of single-edit `L8`), `70.5%` paraphrase recall, `0.71%` in-stack leak, and `3.00` points collateral.
- Adding 6-layer iterative spread plus `C_bg` moved `q0` by `+4.3` points (`95%` CI `[-2.1, +11.4]`, `p = 0.26`), moved paraphrase by `-2.4` points (`p = 0.30`), and moved collateral by `-0.86` points (`p = 0.30`).

The causal split is clean. Joint Gram solving (`(G + rho I)^(-1) Z`, a `20 x 20` solve) drove the stacking recall jump (`12.1% -> 75.0%` on one layer; `27.1% -> 79.3%` across 6 layers). Meanwhile, `C_bg` (`beta = 50`) drove held-out leak suppression: on our Stage 0 `dev` sweep, raising `beta` from `0` to `50` across all six layer windows cut held-out leak from `2.29%-5.14%` down to `0.57%` and crushed background dot-product alignment `max|mu_bg * K_eff|` from `0.155-0.196` down to `0.00003-0.00006`. Because we did not measure held-out leak on `single_layer_t3_stack20_joint` on `s0`, that `dev` sweep and Thread 3's `15.9%` Phi-own leak are the direct evidence for `C_bg`.

## Cross-model geometry forced a single-layer pivot

Moving from Stage 0 to Stage 1 (`Qwen3-4B` into `Phi-4-mini`) broke every piece of the Stage 0 recipe during `dev` tuning before we ever touched `s1`. Three geometric facts forced us to log Amendment 3 in [SPEC.md](../experiments/memory_cartridge/SPEC.md) and pivot:

1. Heavy `C_bg` (`beta = 50`, and even `beta = 0.5`) destroyed cross-model keys. When a mapped key has imperfect alignment (`cos < 1.0`), inverting `C_bg` amplifies the orthogonal mapping error and collapses whitened key cosine from `0.400` down to `0.086`.
2. Deeper Qwen layers rotated out of Phi's value space. `Qwen3-4B`'s own factual recall peaked past `L11` (reaching `79.2%` at `L17` and `L20`), yet projecting `q17-q20` values into `Phi-4-mini` layer `p8` lost `14` to `19` points compared to `q11 -> p8`.
3. A fact-free entity-residual key map (`bg_delta_r10`) outperformed prose maps. Instead of mapping raw activations on general text, we fitted a ridge map strictly on entity residuals (`mid_q - mu_bg_q -> mid_p - mu_bg_p`) across 96 unseen synthetic `bg` names.

Locked Stage 1 therefore abandoned multi-layer MEMIT (`M = 4..6`), `C_bg` (`beta = 50`), and Qwen layers past `L11`. It ran as a single-layer `q11 -> p8` transfer (`M = 1`, `beta = 0.0`, `center = True`, `lam = 0.01`, `rho = 0.1`, `alpha = 3.0`) pairing `bg_delta_r10` keys with Thread 3's `prose_only/rotation` value map (`M_out`).

On 140 strictly fresh `s1` entities, that single-layer pivot genuinely beat Thread 3's baseline head-to-head: whitened key cosine nearly tripled (`0.1073 -> 0.3092`), `q0` recall climbed from `27.1%` to `35.7%` (`+8.6` points, `p = 0.0098`), paraphrase recall climbed from `21.0%` to `31.4%` (`+10.5` points, `p = 0.0002`), held-out leak dropped from `11.90%` to `8.57%` (`p = 0.0062`), strict zero-leak hits doubled (`11.4% -> 23.6%`), and single-edit collateral averaged `0.03` points across `14,000` real-fact evaluations.

## The single-edit hybrid illusion

At first glance, our matched-`alpha = 3.0` hybrid ablation looked like a clean diagnosis. Keeping Qwen's mapped key and swapping in Phi's own value vector (`qwen_key_phi_value`) jumped bare-name recall from `35.7%` (`50/140`) to `72.1%` (`101/140`), just 2.2 points shy of `phi_own` (`74.3%`, `104/140`). That accounts for `51/54 = 94.4%` of the single-edit `q0` gap (`146/153 = 95.4%` on paraphrases), while `phi_key_qwen_value` only reached `39.3%`. And `M_out` really is weak: on `s1` value vectors, `cos(v_tr, v_own) = 0.4201` with centered `R^2 = -0.7288`.

It was tempting to conclude that the cross-model key wall was 97% solved and fixing `M_out` alone would solve the rest. The independent audit caught three reasons that conclusion fails:

1. Gain-matching luck at `alpha = 3.0`: `phi_own` fires at mean gain `g_q0 = 0.834` (injecting roughly `2.50x` Phi's delta, slightly over-driving the layer), whereas `qwen_key_phi_value` fires at `g_q0 = 0.401` (injecting roughly `1.20x`, right in Phi's optimal plateau). Because of that overshoot, `qwen_key_phi_value` beat `phi_own` on 11 items (`country` `91.7%` vs `85.4%`, `director` `100.0%` vs `91.7%`), hiding a `-50.0` point collapse on `place of birth` (`100.0% -> 50.0%`).
2. Missing leak and collateral checks: we never ran `leak.jsonl` or `collateral.jsonl` on `qwen_key_phi_value`. That hybrid uses the exact same `K1_tr` key that already leaks `8.57%` (`15.3%` conditional on `own = 1`) with Qwen's weaker value; pairing that leaky key with Phi's stronger value vector would likely leak more.
3. Key mismatch breaks stacking even with perfect values.

## The SNR autopsy of cross-model stacking

When we stacked 20 transferred edits into `Phi-4-mini` layer `L8`, recall collapsed to `9.3%` (`6.0%` paraphrase, `8.71` points collateral), barely beating naive unorthogonalized summing (`6.4%`, `p = 0.21`). The outputs were not gibberish (`139/140` were fluent wrong completions).

Reconstructing the exact 20-edit residual-stream norms from `s1_vecs.npz` on CPU revealed why stacking failed mathematically. The joint Gram solve orthogonalizes keys against the *mapped* Qwen keys `kc_tr`, whereas inference activates `Phi-4-mini`'s true keys `kc_own` plus the uncancelled background mean `mu_bg` (because `beta = 0.0`):

- Mapped Qwen keys are strongly collinear (`max |cos_G| = 0.786` vs `0.368` for Phi-own), pushing Gram condition numbers from `3.64` up to `17.28` (`4.7x` worse).
- Centered 19-edit cross-talk jumps `11.6x` (`0.291` vs `0.025`), collapsing centered SNR `33.5x` from `36.50` down to `1.089`.
- Adding the raw inference-time background mean (`beta = 0.0`, `max|mu_bg * K1_tr| = 0.2712`) produces an inference-time target signal norm of `34.8`, drowned out by `49.2` of 19-edit cross-talk and `53.4` of `mu_bg` leakage.

The resulting median inference-time SNR is `0.671`, compared to `4.613` for `phi_own_stack20` (`81.0` signal vs `17.1` cross-talk and `19.1` `mu_bg` leak). The same mechanism explains why single-edit `NAME_SPECIFIC` failed (`8.57%` leak, concentrated in `citizenship` at `15.2%` and `country` at `11.8%`, where leaked pairs fired at `0.196` mean gain vs `0.097` on non-leaked pairs). Even a perfect value map `M_out` cannot rescue a `0.671` SNR stack.

## Audit disclosures and what we would build next

Four practical disclosures keep these numbers honest:
- Disjointness and shared donors: all 472 invented names, 806 invented words, suffixes, syllables, and 200 real collateral facts have zero overlap with Thread 3 or any prior experiment, and filesystem timestamps prove zero peeking at `s0` or `s1`. Like Thread 3, the 176 target `(relation, object)` values reuse the same `deep_name` donor pool (`donors.jsonl`), freshly reshuffled with zero cross-split overlap.
- Dense `float32` parity: factored and dense `down_proj += Delta W` runs matched within `0.0-1.4` points in aggregate, though per-group mismatch counts exceeded our strict `<= 1` per-group spec in 2 of 7 Stage 0 groups (`7/560` total, `0` on `q0`) and 1 of 7 Stage 1 `stack20` groups (`6/560` total).
- Missing Stage 1 dev JSONs and hash fix: Stage 1 dev diagnostic JSONs (`diag_stage1_*.json`, `lock_sweep.json`) were not saved to disk (so `results_stage1/locked.json` carries manually transcribed `dev_*` fields, verified by timestamp to predate `s1`), and Stage 0 skipped its planned refinement sweep. The true 64-character SHA-256 of `results_stage0/leak.jsonl` is `d492d1707af994d89322978b254d57db23c56c09d81a5be17a1c1b8d74fdbee3` (fixing a 7-character truncation in `REPORT.md`).
- No latency claims: we never benchmarked wall-clock cartridge load, solve, or injection time, so we make zero speed claims against prompt-based context.

The next engineering step requires two parallel fixes. First, replace the linear `prose_only/rotation` value map (`R^2 = -0.73`) with a contrastive or non-linear delta map that achieves positive held-out `R^2` on relational value shifts. Second, raise cross-model key alignment (`wcos` from `0.31` toward `> 0.70`) and cancel `mu_bg` via explicit low-rank projection orthogonal to the relation mean instead of full `C_bg` whitening, cutting the `53.4` background leak norm without amplifying orthogonal mapping noise. Full mathematical formulations, 95% bootstrap confidence intervals, and complete Stage 0 and Stage 1 tables live in [whitepaper-memory-cartridge.md](whitepaper-memory-cartridge.md).
