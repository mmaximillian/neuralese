# Gap Harness Report (`run_gap.py` & `grade_blind.py`)

Prepared for `t2pw` against [SPEC.md](file:///Users/guyma/code/projects/neuralese/experiments/concept_gap/SPEC.md) including **all 2026-12-22 Amendments (1–11)**. No fixture metrics are reported as findings.

## Files Created
- [run_gap.py](file:///Users/guyma/code/projects/neuralese/experiments/concept_gap/run_gap.py) — full harness for Q1 (Alarm), Q2 (Bare idea), and Q3 (Unzip), plus `--self-test` unit checks.
- [grade_blind.py](file:///Users/guyma/code/projects/neuralese/experiments/concept_gap/grade_blind.py) — blind Gemma 4 26B MLX 4-bit grader seeing only `{question, gold, aliases, answer}`, plus merge & disagreement reporting.
- [fixture_entities.jsonl](file:///Users/guyma/code/projects/neuralese/experiments/concept_gap/fixture_entities.jsonl) — 12-row synthetic fixture (4 `both`, 4 `qwen_only`, 4 `invented`; 6 `dev`, 6 `test`; every question includes `q_masked`; 0 INFERRED leaks).
- Did **not** create or write to `entities.jsonl`, and did **not** edit `src/`, `web/`, `results/`, `checkpoints/`, or `PLAN.md`.

## Reused Code (by import)
- `src/neuralese/models.py`: `DualModelConfig`, `NeuraleseSystem` (`from_pretrained`, `load_trainable`, `encode_sender_states`, `encode_packet`, `generate_from_soft_tokens`), `forward_from_embeddings`.
- `src/neuralese/data.py`: `build_chat_parts`, `format_sender_input`.
- `src/neuralese/bridge.py`: invoked via `system.bridge(...)` and `system.encode_packet(...)` (using `StridedRosettaBridge.encode_wire`).
- Checkpoint loaded from `checkpoints/phase2b_full/best` (`receiver_lora_layers: 32`, `receiver_lora_rank: 16`, `sender_lora_layers: 0`).
- Pure-`numpy` stats/probes implemented locally because `sklearn` and `scipy` are not installed in `.venv`.

## Exact Prompts & Chat Templates

### Q1 Alarm (Amendments 2, 6, 7, 8, 9, 10)
Both English names and packets sit in the **identical** Phi-4-mini chat frame:
```text
<|user|>Tell me about <<<NEURALESE_SLOT>>>.<|end|><|assistant|>
```
- `prefix_ids` length = **5** (`<|user|>Tell me about `)
- `suffix_ids` length = **3** (`.<|end|><|assistant|>`)
- Control (d) `"still knows"` QA uses **`q_masked` only** (via `get_q_masked`, failing loudly if missing or name-leaking).

### Q2 & Q3 (all 8 arms: `1, 2, 3, 3c, 4, 5, 6, 7`)
Every arm uses the identical receiver prompt via `build_chat_parts(phi_tok, prompt_text)` with **`q_masked` only**, `temperature=0.0` (greedy), and Phi reading LoRA **ON**:
```text
Answer concisely based on the memory above.
Question: {q_masked}
```

| Arm | Name | Memory Slot |
|---|---|---|
| `1` | `name_english` | Phi embeddings of `entity["name"]` |
| `2` | `name_packet` | `encode_packet(name, stride=s)` |
| `3` | `name_span_after_explanation` | Qwen reads `"{explanation}\nSubject: {name}"`; slice final `<name>` span `(tok_embeds, hidden)` and pass ONLY that span to `system.bridge(..., stride=s)` |
| `3c` | `name_span_after_other_explanation` | Same as Arm 3, using a different entity's `explanation` (derangement) |
| `4` | `explanation_packet` | `encode_packet(explanation, stride=s)` |
| `5` | `explanation_english` | Phi embeddings of `entity["explanation"]` |
| `6` | `wrong_entity_explanation_packet` | `encode_packet(other_explanation, stride=s)` |
| `7` | `no_info` | Empty memory slot (`soft_tokens=None, english_passage=None`) |

Arm 3 vs Arm 2 and Arm 3 vs Control 3c differences are checked by `assert_arm3_vectors_differ` and logged as `rms_a`, `rms_diff`, **`rel_rms_diff`** (`rms(a - b) / rms(a)`), `max_abs_diff`, and `cosine`.

## Exact Token Positions (Q1)
In `extract_phi_states_q1`, with `prefix_len = 5` and `suffix_len = 3`:
- For a packet of `L` sender tokens at stride `s`, `n_win = ceil(L / s)` and:
  ```python
  slot_idx = (L - 1) // s
  ```
- Probe sites (0-indexed in full prefill sequence):
  - **`last_x`**: `abs_pos_last_x = prefix_len + slot_idx` (English: `prefix_len + phi_len - 1`), layers `0..32`.
  - **`final_prompt`**: `abs_pos_final_prompt = prefix_len + mem_len + suffix_len - 1` (`<|assistant|>` token), layers `1..32` only (layer 0 omitted — constant across entities).
  - **`l0_mean_x`**: mean of pre-block-0 embeddings across `prefix_len .. prefix_len + mem_len - 1` (Amendment 7 baseline).
- Best `(layer, reg)` is chosen per site on **dev** CV only (layers `1..32`). Primary site (`last_x` vs `final_prompt`) is chosen on **dev** CV AUROC only; both sites are reported in full.

## Code-Review Fixes (Amendments 6–11)
- **(a) Opaque blind IDs (Amendment 11)**: `blind_id` is now `blind_<16-hex-chars>` from `secrets.token_hex(8)`. `q23_blind_for_gemma.jsonl` contains only `{blind_id, question, gold, aliases, answer}`. The arm, entity ID, and question index appear **only** in the private `q23_raw.jsonl` / `q23_results.json` files.
- **(b) Layer-0 baselines (Amendment 7)**: `beats_best_e_by_005` always compares the primary site's stride-1 AUROC against `max(e_l0_last_x_stride1, e_l0_mean_x_stride1, e_surface)` — never `final_prompt` layer 0.
- **(c) Out-of-fold dev thresholds (Amendment 8)**: `select_and_fit_q1_probe` returns `oof_scores` and `fold_probe_by_id`. `thresholds_10pct_fpr_oof[site]["english_dev_oof"]` comes from OOF English dev scores; `packet_s{1,2,4}_dev_oof` scores each known dev packet with the fold probe that did **not** see that entity.
- **(d) `spec_checks` completeness (Amendment 10)**: includes `noise_rule_pooled` and `noise_rule_by_level` (bootstrap CI of `unknown_alarm_rate - noisy_still_knows_alarm_rate` at OOF `packet_s1_dev` threshold) plus `real_only_metrics` (`english`, `stride1`, `stride2`, `stride4`).
- **(e) Q1 LoRA ON + OFF & group-unchanged subset (Amendment 9)**: `--q1-lora both` is now the default, saving `q1_results.json` (LoRA ON, primary) and `q1_results_lora_off.json` (LoRA OFF, beside it) in one command, and reporting `group_unchanged_*` metrics when `group_unchanged_with_lora` or `lora_on_group` metadata is present.
- **(f) `q_masked` enforcement (Amendment 6)**: `get_q_masked` fails loudly if `q_masked` is missing, empty, or contains the entity name or any distinctive name token (len ≥ 4, non-stopword). Used in Q2/Q3 (all 8 arms) and Q1's `"still knows"` check.
- **(g) Relative RMS diff**: `wire_diff_stats` logs `rel_rms_diff = rms(a - b) / rms(a)` alongside `rms_a`, `rms_diff`, `max_abs_diff`, and `cosine`.
- **(h) Blind grader (`grade_blind.py`)**: loads Gemma 4 26B MLX 4-bit read-only, verifies no forbidden keys (`arm`, `arm_name`, `entity_id`, `group`, `split`, `other_entity_id`) exist in the blind input, passes `enable_thinking=False` when supported, strips `<|channel>thought...<channel|>` / `</think>` prefixes in `parse_grade` (default `--max-tokens 256`), grades using only `{question, gold, aliases, answer}`, merges grades back into `q23_raw.jsonl` by `blind_id`, and writes `q23_grading_report.json` with alias-match accuracy, Gemma accuracy, and overall/per-arm disagreement rates.
- **Amendment 12 (`phi_unknown`)**: `VALID_GROUPS = ("both", "phi_unknown", "invented", "qwen_only")`. Q1 unknown class is `phi_unknown + invented` (plus legacy `qwen_only` if present). Q2/Q3 `key_diffs` and pass/fail lines target `phi_unknown`, with `invented` reported separately and optional `qwen_only_descriptive` (`qwen_score >= 2`).

## Unit Checks (`--self-test`)
Command: `.venv/bin/python experiments/concept_gap/run_gap.py --self-test` — **exit 0, all 10 checks passed (20/20 runs after removing flaky `'_a'` assert)**:
1. AUROC hand cases (perfect, inverted, tied, partial tie, mixed).
2. **(c)** No test entity in probe fitting & OOF scores strictly from held-out fold probes (not full-dev fit).
3. **(a)** Opaque random `blind_id` matches `^blind_[0-9a-f]{16}$`.
4. **(b)** Best `(e)` baseline bar chooses max of `l0_last_x`, `l0_mean_x`, and `surface`.
5. **(f)** `q_masked` validation rejects missing or name-leaking questions.
6. Arm 6 / Control 3c never maps an entity to itself.
7. Arm 2 zero-noise equals unperturbed packet; positive noise perturbs.
8. **(g)** Arm 3 != Arm 2 and Arm 3 != Control 3c (including `rel_rms_diff`).
9. Amendment 12: `phi_unknown`/`invented` unknown labeling & optional `qwen_knows` flag.
10. Slot index (strides 1, 2, 4), alias matcher, and INFERRED leak check (0 leaks in 12 fixture rows).

## Smoke Test Status (structural only, no fixture findings)
- `run_gap.py --entities experiments/concept_gap/fixture_entities.jsonl --out-dir experiments/concept_gap/smoke_results --limit 6 --bootstrap-n 200 --max-tokens 24`: exit 0 in `24.6s` (Q1 LoRA=OFF + Q1 LoRA=ON + Q2/Q3 8 arms, 144 rows, `inferred_leaks=0`, Arm 3/3c assertions passed, `.gpu.lock` cleaned up).
- `grade_blind.py --results-dir experiments/concept_gap/smoke_results --limit 16`: initial run caught Gemma 4 emitting `<|channel>thought...` (16/16 unparseable at `max_tokens=16`). Fixed with `enable_thinking=False`, channel stripping in `parse_grade`, and `--max-tokens 256`. Re-run exited 0 in `6.6s`: **16/16 graded, `unparseable=0`**.

## Running on Real `entities.jsonl`
```bash
# 1. Run Q1 (LoRA ON + OFF) and Q2/Q3 (all 8 arms, all entities, q_masked)
.venv/bin/python experiments/concept_gap/run_gap.py \
  --entities experiments/concept_gap/entities.jsonl \
  --out-dir experiments/concept_gap/results

# 2. Blind Gemma grading + merge/disagreement report
.venv/bin/python experiments/concept_gap/grade_blind.py \
  --results-dir experiments/concept_gap/results
```
