# AUDIT round 6 (sub-opus), Dec 23 2026: resume proof, memory caps, pause

- Names resume proof (L13_to_L10_1state smoke): PASS. `results_f_names_full` vs `results_f_names_resumed`: 2,742 rows each, same keys, 0 rows differ in got, hit, echo_raw or config.
- Binding resume proof (single_fact smoke): uninterrupted half done, resumed half still running when this was written. NOT checked yet.
- Peak so far: 13.6 GB RSS, 8.3 GB MLX in the two finished names runs, 7.8 GB MLX in binding (8.5 GB in the earlier ceilings run).
- Max asked for memory caps and a pause from 11:20 PM ET to 1:30 AM ET. Caps change frozen code, so the round 5 full clearance is ON HOLD.
- Before full: MLX cache and memory limits, cache cleared after each config, a free-memory check before and after getting the lock, a --stop-by time that also covers waiting for the lock, batch sizes unchanged. Then a short capped smoke per script must match the results_f_* rows, and the four sha256 hashes must be re-recorded in SPEC.md.
- No full 2A map run has started. No 2A verdict exists.

## Update, 22:16 ET
- Binding resume proof: PASS. 1,272 rows each, same keys, 0 rows differ. Both resume proofs now pass, on the code before the caps.
- Round 6 code reviewed by reading: free-memory check before and after the lock, --stop-by while waiting, after the lock and after each config, cache cleared after each config, batch sizes unchanged. The four sha256 hashes match SPEC.md. The stop time parses correctly across midnight.
- Two limits: --stop-by is not checked during state extraction, fitting or the test stage, so set it at least 35 min before any hard stop. The memory limit and the 18 GB check are not a hard wall between checks, so watch the first configs.
- Full 2A may start only after: Max's go-ahead after 1:30 AM ET, one capped smoke per script matching results_f_names_full and results_f_bind_full on every row, and unchanged hashes. Run order as in round 5.
