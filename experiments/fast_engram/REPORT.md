# Thread 3 final report: moving a rank-1 edit from Qwen3-4B to Phi-4-mini

**Passed, but not tied to the name. Edits do not stack.** Both stages were recounted from raw answers by eng-helium with separate code, with 0 mismatches (`STAGE0_RECOUNT_helium.md`, `STAGE1_RECOUNT_helium.md`).

## Results

Brackets are 95% intervals, resampling target values.

| | Bare name | Paraphrase |
|---|---|---|
| **Stage 0: Phi's own edit** (138 names) | 74.6% [64.5, 84.1], needed 70 | 68.8% [59.7, 77.5], needed 50 |
| **Stage 1: Qwen's edit moved into Phi** (142 new names) | 43.7% [34.5, 52.8] | 32.9% [24.6, 41.5] |
| Stage 1 best control | 1.4% | 0.7% |
| Stage 1 lead over best control | 42.3 [33.1, 51.4], needed 30 | 32.2 [23.7, 40.6], needed 20 |
| Phi's own edit, same names | 82.4% | 76.3% |
| Fact stated in English | 97.9% | 95.8% |

Average real-fact damage was 0.29 points in Stage 0 and 0.73 in Stage 1 (limit 5). Stage 0's bare-name result is "passed, not secure": its interval crosses 70.

## Limits

- **Leak.** The moved edit gives its value to other invented names 15.5% of the time (1.2% unedited). Its own name beats other names by 28.2 points [20.2, 36.4]; this check was added after seeing the results. Only 25 of 142 edits were right on their own name and never leaked in 3 tries.
- **Stacking.** 20 summed edits: 4.3% / 2.9%, with 19.4 points of real-fact damage. Joint solve: 15.0% / 9.3%, with 11.0.
- **Relations.** Birth year (7.1% / 4.8%) and director (16.7% / 11.1%) mostly failed.
- **What crossed over.** The raw key and value. The key was then re-whitened with Phi's own neutral-text statistics, so the finished weight matrix was not copied.
- **Known values only.** This binds new names to values both models already know. It does not teach new concepts, and each value needed at least 2 real donor facts.
- **Grid edge.** The chosen Qwen layer, 11, was the highest tested. Testing higher layers needs new names, because `s1` has been used.
- **Half-transfer arms are not comparable.** `qwen_key_phi_value` used strength 2; `phi_key_qwen_value` and `transferred` used 4.

## Record

- Stage 0 was a second, identical pass over its test names: the first run was killed for low memory before saving answers. The locked settings were byte-identical.
- Stage 1 opened its test names once, after the maps were hashed and the settings locked.
- No gradient was used on Phi in Stage 1. Stage 0's gradient-based arms were references and could not count for the gate.
