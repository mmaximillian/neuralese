# Audit round 2, SPEC Rev 2 + code (pred-opus, 2026-12-23): NOT SIGNED OFF. Close.

## Passed, checked by me on CPU (audit_r2_checks.py)
- B1: the assert inside the forward pass fires on a real passage token.
- Splicing: both generators match my own no-cache reference, 24/24, on a tiny random model where the splice changes 12/12 outputs. Layer indices agree across surprisal, map fit and splice (entering Qwen layer 7, entering Phi layer 6).
- Selectors: exact k, sorted, in range, and random_span keeps the run lengths. 0 violations over 150 val items x 3 budgets.
- Spec text for r1 B1-B8 and C1-C9 is acceptable except where listed below.

## Blockers
R1. **The model is loaded outside the lock and kept between chunks.** stage1:227 and stage2:278 call load() with no lock held, then hold the weights while the lock is released. Another pair can then load its own model on top, which breaks "one heavy MLX process at a time". Load INSIDE the lock. Before each release: drop the model, gc, mx.clear_cache(). Reload for the next chunk. If reloading is slow, use fewer, larger chunks. Remove the comment claiming otherwise.
R2. **The summary rival is broken.** stage1 keeps only `decode(...).split("\n")[0]`. If Qwen starts with a newline or a bullet list, the summary becomes '' or one bullet. Use Qwen's chat template, keep all lines (join with "; "), stop at EOS, then cut to k. Smoke must report the share of empty summaries and the median kept/k.
R3. **answer_in_selection is wrong.** It joins subword pieces with spaces, so with EVERY token selected it finds the gold in only 50.8% of val items. Slice the passage by contiguous run and join runs with a space. Assert >= 99% at full selection. For the summary, score its text; it is now always 0. No verdict uses this, but the T4 split does.
R4. **Best-English pick does not match the spec.** The spec says all selectors in both formats; the code tries the other format for phi_surprisal only. first_k followed by 140 "_" tokens is a handicapped first_k. On val, run both formats for all 5 deterministic selectors, and on test add the winning arm if it is not already in the grid.
R5. **Text-only gate not enforced after a G3 failure.** The spec requires B7_TEXT_CONTINUE there; stage2 runs test regardless. Add the check.
R6. **Smoke may test nothing.** With 12 val items, any gate can say STOP, and an 80-passage map will probably fail G3. In smoke, compute and log the gates but force the full latent + text path. Otherwise the test code runs for the first time on real data.
R7. **Nothing stops a silent rerun.** Outside smoke, refuse to start if the output files exist. Write LOCK.json with the sha256 of SPEC.md and all five scripts before Stage 0, and have each stage check it. Any later change goes in an amendment that I see first.

## Small fixes
r1. Random masks depend only on (seed, N), so same-length items share the same mask. Seed with (seed, item id).
r2. Phi can end with <|end|> (200020), not only <|endoftext|>. Stop on both.
r3. Prepend a space to title_only and summary text: PRE now ends in "Text:".
r4. Spec: N_phi is measured on "Text: " + passage, 1-2 tokens shorter than the passage alone for 91 of 400 val items. Say so.
r5. Spec V1/V2: delete "selected on val or reported against each on test". The code requires beating all three cheap rules on test; that is stricter, so keep it.
r6. Alignment is not strictly causal for 9 of about 80,000 val tokens (the index 0 fallback). Say "except the index-0 fallback".
r7. Stage 2 copies about 4 GB of splice vectors per 250-item chunk on top of the model and mapped states. Build them per batch and log peak memory.

## Next
Send the diff. I'll recheck only these items. If they are clean I sign off SMOKE first, then the real run once I've read the smoke rows.
