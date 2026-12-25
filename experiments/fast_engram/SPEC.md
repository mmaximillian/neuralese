# Thread 3: Fast-Weight Engram Transfer (`fast_engram`)

Status: **DRAFT v3, awaiting sign-off. v2 was signed off for Stage 0. Changes since then come from the 12-name `dev` smoke run and are listed in section 9. `s0` has not been opened.**
Builder: eng-opus. Auditor: eng-helium. Lead: t2kj.

**Question.** Can Qwen3-4B write "invented name → known value" as one rank-1 MLP weight change, and can that matrix, pushed through maps fitted only on neutral text, make Phi-4-mini answer questions about a name it has never read about?

**Order.** Stage 0 uses Phi-4-mini alone. If its gate fails, we stop, report, and load no Qwen model.

## 1. Data (frozen, built on CPU by `build_data.py`)

| Set | Rows | Distinct target values | sha256 |
|---|---|---|---|
| `dev` (all tuning) | 72 | 36 | `75507329d6a244f28ad4a1d78ba52071050e91a267a39d7a27da22dc31ead489` |
| `s0` (Stage 0 test) | 138 | 69 | `aef06c3810e82e5b2cf16e29637a48777900fd40b6040c1da509e21f2981e523` |
| `s1` (Stage 1 test) | 142 | 71 | `9ee0be498ee9c34a8a9cb86966e0cef14f5a07286b2b7bb4a9ca1ae5e5c21b7b` |
| Real facts, `test` | 100 | n/a | `4187737051298aa81d4b6a6b8be510a7ab738c3b725cd63d70ba7fe382c53a6c` |
| Real facts, `dev` | 100 | n/a | `59ac5b0895ec6d8fcf037593cf7790d550f4f30bbcb2e6720abfb13122e8871a` |
| Donors | 1,100 | n/a | `691d067c1a3f4531bc3c956e06d870ad17f0c52a368851c25053992b5deb7b0b` |

Hashes cover sorted, newline-joined `id|name|object` (entities), `id|subject|object` (real facts) and `fact_id|subject|object` (donors).

- Six relations: author, director, country, citizenship, place of birth, birth year. Each target value has two invented names.
- (relation, value) pairs are disjoint across the three sets. The same country can appear as `country` in one set and `citizenship` in another: 5 for dev/s0, 3 for dev/s1, 7 for s0/s1.
- Within a relation, no two values share an accepted answer. New York, Manhattan, Brooklyn and Queens were dropped because they shared answers with New York City.
- Every invented word is used once across all 352 names, so no two names share any word. None appears in the calibration text or in the JSONL files of `deep_name`, `full_loop`, `concept_gap`, `subtext` or `subtext_v2`. Names are built from 30 shared endings, so two names can still share their last *sub-word token*. The leak test in section 3 measures what that costs.
- `load_data()` checks the hashes, returns one split at a time, and refuses `s1` unless Stage 0 has written `GATE: true`.
- **Donors:** 1,100 real train-split facts that both models recall. Every target value has at least 2 donors.
- **Real facts for collateral damage:** 100 test-split facts (16 relations) that Phi answers correctly, with subjects that are never donors. A separate 100 from the validation split are used for tuning. Phi is re-scored unedited in our prompt format (`REAL` in `common.py` freezes all 16 templates), and the drop is measured from that score.

## 2. Queries and grading (`common.py`, frozen)

- **Bare name (`q0`):** `Fact: {X} was written by`. Only the name and relation, with no information about the answer.
- **Paraphrases (`p1`–`p3`):** a reworded statement, a question (`Question: … Answer:`), and an encyclopedia carrier. In all three the text *before* the name differs from every context used to write the key, so the key must generalise too. Paraphrase recall is the mean of the three per entity; each is also reported alone.
- **Grading:** greedy, 12 new tokens, first line only. A hit means the value or an alias appears as an unbroken word sequence. Dropped aliases: under 4 letters, demonyms, anything inside the fact's own subject, and, for people, single words or names sharing no word with the value. Broad place aliases such as `Washington` and `Britain` stay.
- **Why "appears in" and not "starts with":** question prompts often draw "The novel X was written by Y". This could credit "not France", so the "answer starts with the value" score is reported beside every arm. If the gate passes on one score and fails on the other, the report says so in its first line.
- **Real facts use "starts with"**, since many answers are very short (`14`, `Cm`).
- **Intervals:** 95% bootstrap over target values (10,000 draws), because two names share each value.

## 3. The write (Stage 0, Phi-4-mini)

The edit adds `ΔW = δ k̃ᵀ` to `down_proj` at one layer `ℓ`, where `k̃ = (C + λI)⁻¹k / kᵀ(C + λI)⁻¹k`.

- **Key `k`:** the input to `down_proj` at the last name token, averaged over the 6 `WRITE_CTX` contexts. No query wording is used except `Fact: {X}`, which is the prefix of `q0` in every relation. Works and towns are capitalised there (`The novel …`) and lower-case in most other contexts and in the paraphrases (`the novel …`).
- **`C`:** second moment of the same activations on 5,000 neutral calibration sentences, minus any sentence that mentions a target value.
- **Value `δ`:** one of two gradient-free recipes, chosen on `dev`:
  1. `attr`: mean state after layer `ℓ` at the last subject token (`Fact: {subject}`) over donors with this value, minus the mean over all donors of the relation, times `α`.
  2. `replace`: the donor mean for this value minus the invented name's own state, times `α`.

**Tuning, on `dev` only:** `ℓ ∈ {4, 6, 8, 10, 12, 14}`, `α ∈ {1, 2, 4, 8}`, `λ ∈ {0.001, 0.01, 0.1} × mean diag(C)`. Pick the highest `min(q0/70, paraphrase/50)` among settings with dev leak ≤ 10 points and dev collateral drop ≤ 3 points. If none qualifies, drop the leak condition; if still none, pick the lowest collateral. One setting is written to `results_stage0/locked.json`, then `s0` is run once.

**References, which cannot pass the gate:** `onestep` (one gradient of the `q0` loss) and `iterative_reference` (20 Adam steps on that loss, as in ROME), both in the same slot. They separate "one rank-1 slot is not enough" from "our gradient-free value is not good enough".

### Stage 0 arms

| Arm | Purpose |
|---|---|
| `unmodified` | Floor |
| `phi_own_ΔW` | **The gate** |
| `phi_own_real_weights` | The same edit added to the real weight matrix, one entity at a time |
| `wrong_entity_ΔW` | Another invented name's edit, same relation, different value |
| `random_value_true_key` | Same key, random `δ` of equal norm: does any strong push raise the score? |
| `true_key_wrong_value` | Same key, the other entity's `δ`: Phi should now give the *other* value |
| `english_explanation` | The fact stated in the prompt, worded unlike any query |
| `onestep_reference`, `iterative_reference` | See above |

### Stage 0 gate (all must hold on `s0`)

1. `q0` recall **≥ 70%**.
2. Paraphrase recall **≥ 50%**.
3. Accuracy drop on the 100 real facts **< 5 points**, averaged over all 138 edits (13,800 graded answers), **and** the 95th-percentile single edit drops **< 10 points**.
4. `q0` and paraphrase recall each beat `max(unmodified, wrong_entity, random_value)` with a CI above 0. This stops a high floor from passing the gate.

Conditions 1 and 2 must hold for both `phi_own_ΔW` and `phi_own_real_weights`.

**Separate label, `NAME_SPECIFIC`:** each edit is tested on `q0` of up to 3 other invented names (same relation, different value). The edit's value may appear at most **10 points** more often than without the edit. A gate pass without this label is reported in the first line as "passed, but not tied to the name".

Conditions 1, 2 and the mean in 3 are the lead's thresholds, applied to point estimates. The 95th-percentile cap and condition 4 are additions. CIs are shown, and a pass whose CI crosses its threshold is reported as "passed, not secure".

**If any condition fails: stop.** No retuning on `s0`, and no Stage 1.

Reported but not gating: worst single edit, share of right answers turned wrong (so lucky fixes cannot hide damage), collateral split by the 10 other relations, the 6 edited relations, and facts whose answer is no target value, change in loss on neutral sentences (5 per edit), the key gain `k̃·a` per query, and stacking of 1, 5 and 20 edits.

## 4. Cross-model transfer (Stage 1, only after a Stage 0 pass)

**Write in Qwen.** The same recipe on Qwen3-4B gives `k_q` and `δ_q`. We first check that Qwen's edit works in Qwen (`qwen_own_ΔW`).

**Neutral maps.** Fitted once by least squares (`ridge_scaled` or `rotation`) on paired word-end states from the filtered calibration sentences (4,475 of 5,000 remain after removing every accepted answer of all three sets). A pair is a character position where a token ends in both tokenizers *and* a word ends; the first token of each sentence is skipped. They see no invented name, no donor prompt, no question and no target value. They are saved and hashed before `s1` is loaded.

- `δ_phi = M_out(δ_q)`, linear part only, since `δ` is a difference.
- `k_phi`, one of two routes picked on `dev`: (a) map the state entering Qwen's MLP into Phi's space, then pass it through Phi's own frozen MLP input weights; (b) map `down_proj` inputs directly.
- `C` comes from Phi on neutral text. **There is no gradient step on Phi**, and Phi never sees the invented name when the edit is built.

**Tuning on `dev`:** 3 Qwen layers around the matching depth, map type, key route, and `α`. Phi's `ℓ` and `λ` stay as locked in Stage 0.

### Stage 1 arms

| Arm | Purpose |
|---|---|
| `unmodified_phi` | Floor |
| **`transferred_ΔW`** | **Primary** |
| `random_rotated_ΔW` | Both sides of the transferred matrix randomly rotated, norms kept |
| `random_value_true_key` | Transferred key, random value. Harder than the row above, whose key will rarely fire |
| `wrong_entity_ΔW` | Transferred edit of another invented name, same relation |
| `true_key_wrong_value` | Transferred key, other value: does the answer follow the value? |
| `phi_own_ΔW` | Ceiling |
| `qwen_key + phi_value`, `phi_key + qwen_value` | Which half of the transfer fails |
| `english_explanation` | Practical bar |

### Stage 1 verdict (all must hold on `s1`)

1. `q0`: `transferred` beats the best of `unmodified`, `random_rotated`, `random_value_true_key`, `wrong_entity` by **≥ 30 points**, CI above 0.
2. Paraphrases: beats the same maximum by **≥ 20 points**, CI above 0.
3. Collateral drop on the 100 real facts **< 5 points** on average and **< 10 points** at the 95th percentile.

The best control is re-picked inside each bootstrap draw.

**Stacking (separate verdict).** `s1` is split at random (seed 5) into groups of 1, 5 and 20 transferred edits, summed without joint re-solving. `STACKS` holds if recall at 20 is at least 80% of recall at 1 and collateral stays < 5 points. A joint closed-form solve is reported as secondary.

## 5. Implementation checks

- Edits run as a per-row term `δ(k̃·a)` added to the MLP output, so one batch holds many different edits. On 10 `dev` entities we also add `ΔW` to the real weight matrix and allow at most 1 of 40 *grades* to differ. Texts are not required to match, because Phi's bfloat16 results depend on batching (section 9).
- An edit with `δ = 0` must reproduce the unedited answers exactly.
- A sha256 over all Phi weights is taken before and after each stage and must match. The Stage 1 script contains no gradient call on Phi.
- Smoke runs touch `dev` only.
- One model in memory at a time. The GPU lock is `mkdir experiments/concept_gap/.gpu.lock` with a retry loop. It is removed in `finally`, and only by the process that acquired it.

## 6. Raw logs for the recount

`results_stage*/raw.jsonl`, one row per answer: `arm, id, name, relation, cluster, query, prompt, want, golds, other_value, got, gain`. Collateral rows are in `collateral.jsonl`: `arm, edit_id, real_id, prompt, golds, got_unedited, got_edited, hit_unedited, hit_edited, max_gain`. No verdict depends on a number missing from these files.

## 7. What a pass would not show

- **Not new concepts.** Every value is something Phi already knows. A pass means "bind a new name to a known value".
- **Not one-example learning.** Both recipes need at least 2 real donors that share the value.
- **Not a full memory.** One relation per name, short answers, six relations.
- **Not better than English**, unless it beats `english_explanation`.
- Values unknown to either model were excluded, which favours the method.

## 8. Auditor rulings adopted

- `onestep` may not count for the gate.
- Mean collateral gates together with a 95th-percentile cap; the worst edit is only reported.
- `q0` may share `Fact: {X}` with one write context, because the paraphrases gate separately.
- About 70 value clusters is enough for the margins, but thin near the 70% and 50% lines (roughly ±9 to ±11 points), hence the "passed, not secure" label.
- `dev` has only 3 director values and 2 birthplace values, so per-relation tuning is not attempted.

## 9. Changes after the smoke run (v3)

The smoke run used 12 `dev` names, tuned and scored on the same names, so its recall (91.7% on `q0` and on paraphrases) is not evidence for the gate.

1. **Exact-match check replaced.** 13 of 40 texts differed between row edits and real weight edits, which failed the v2 check. A follow-up (`check_weight_edit.py`) found 0 of 40 grades differing across four ways of applying the edit. Changing only the batching, with the same row edit, already changed 10 of 40 texts. The new real-weights arm repeats the main result without the shortcut.
2. **Leak to other names now has a threshold.** In the smoke run, 7 of 23 edits also gave their value to a different invented name. v2 only reported this. v3 adds the `NAME_SPECIFIC` label, uses leak in tuning, and adds a smaller `λ` (sharper keys).
3. No threshold from the lead changed.
