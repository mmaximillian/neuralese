# Stage 1 details (adds to SPEC.md section 4; awaiting sign-off)

`SPEC.md` is unchanged, so its audited hash still holds. No threshold changes. This file fixes the choices section 4 left open.

**Stage 0 result this builds on:** passed, but not tied to the name; bare-name recall passed, not secure. See `STAGE0_RECOUNT_helium.md`.

## Order of work

Each phase of `stage1.py` is its own process, so one model is in memory at a time.

| Phase | Model | Does | Opens `s1`? |
|---|---|---|---|
| `qdev` | Qwen | Neutral states, dev writes, Qwen's own dev recall | no |
| `phin` | Phi | Neutral states | no |
| `fit` | none (CPU, no GPU lock) | Fits maps, saves them, writes `maps_sha256.json` | no |
| `pdev` | Phi | Picks settings on dev, writes `locked.json` with the map hashes | no |
| `qs1` | Qwen | Re-checks map hashes, then writes the `s1` edits | yes |
| `ps1` | Phi | Re-checks map hashes, tests once | yes |

## Choices fixed here

- **Qwen layers:** 7, 9, 11 of 36. Phi's locked layer 8 of 32 is a quarter of the way up, and so is Qwen's 9.
- **Qwen recipe:** Stage 0's locked `replace`, λ = 0.001, α = 2, with no tuning on Qwen. Qwen's own recall is reported on dev and `s1` and does not gate.
- **Neutral pairs:** at most 40,000 word-end positions, drawn with seed 1. Whole sentences holding about 2,000 pairs are kept out of the fit to report map quality.
- **Maps:** `ridge_scaled` (ridge 0.1 × mean variance, output rescaled to the target's total variance) and `rotation` (Procrustes with one scale). One map each for `out`, `mid` and `a`.
- **Dev grid:** 3 layers × 2 maps × 2 key routes × α {1, 2, 4, 8, 16} = 60 settings.
- **Selection:** same rule as Stage 0: best `min(q0/70, para/50)` with dev leak ≤ 10 and dev collateral ≤ 3, then the same fallbacks.
- **What crosses over:** the raw key and the value. The key is whitened again with Phi's own neutral second moment (section 4), so this moves the two factors of ΔW, not the finished matrix.
- **`random_rotated`:** one random rotation (Q from a QR) for all values and one for all whitened keys, so every norm and every angle between edits is kept.
- **Donors:** Qwen uses the same real donor facts as Stage 0. For the `transferred` arm Phi sees neither the donors nor the invented names while the edit is built. The ceiling and hybrid arms do use Phi's own write.
- **`transferred_real_weights`:** added. Repeats the primary arm with real float32 weight edits. Reported, with margins; not a verdict condition.
- **`NAME_SPECIFIC`:** same measure and 10-point threshold as Stage 0, on `s1`. A separate label. If it is false, the first line of the report says so.
- **Stacking:** `STACKS` needs a transfer pass, bare-name recall at 20 of at least 80% of the same names' recall alone, and collateral < 5. The joint closed-form solve is secondary.

## Expected weak points

- Phi's own edits already fall from 74.6% to 28.3% at 20 summed edits, so `STACKS` will probably fail.
- Birth years scored 12.5% in Stage 0. They stay in the test; results per relation are reported.
- The transfer margins are measured against controls, not against Phi's own edit. `phi_own` is the ceiling.

## Checks

`test_stage1.py` runs all six phases on tiny random models on the CPU, using dev names only. It checks that:

- the script contains no gradient call;
- a known rotation is recovered by the map fit;
- paired tokens end at the same character, at a word end;
- multi-position capture matches the single-position capture used for keys;
- the `mid` route with an identity map gives back Phi's own key;
- the smoke path never opens `s1`;
- a map changed after hashing is refused.

Run order after sign-off: a `--smoke` pass on 12 dev names, then the full run only if the smoke passes its assertions.
