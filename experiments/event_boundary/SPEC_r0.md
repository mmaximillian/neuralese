# Thread 5: event-boundary states and deep Spanish-to-English transfer

Builder: ev-opus. Auditor: ev-helium. Lead: t2kj. Drafted 2026-12-24, before any model run.
Status: **DRAFT r0, awaiting ev-helium sign-off. No GPU run before that.**
After sign-off, changes go in dated amendments. Thresholds are never edited in place.

## 1. Questions

- **B (boundary compression, Phi only):** do Phi-4-mini's states at a few event boundaries carry a story better than the same number of states taken elsewhere?
- **X (deep cross-language transfer):** Qwen3-4B reads a Spanish story. We map its deep states into Phi with a map fitted **only on English text**. Can Phi answer English questions about the story, where the same method at the word layer cannot?

The two questions get separate Stage 0 gates, because B is likely to fail. Thread 4 kept 30% of positions and fell from 78% to 41%. Exp D got 1.2% from one own state at a name. Exp E found neutral tokens do not passively carry a backstory. A failed B stops the compression claim only. X sends every position, so it makes no compression claim.

## 2. Data (built, CPU only: `build_data.py`, `data.jsonl`, `splits.json`)

- Parallel English/Spanish stories written from hand-made templates. Each story has 4 events of 3 sentences: a time or scene shift, one fact, one neutral closing sentence. The event's last token is therefore never the answer.
- 4 questions per story, one per event, always asked in English. Events come in 2 same-template pairs with different roles ("The thief found a broom under the bed" / "The farmer found a ring under the bed"). Each question has a **foil** in its own story, so naming the right kind of word is not enough.
- No proper names and no numbers anywhere.
- **Strictly non-cognate, enforced in code:** every accepted English answer has normalized edit similarity below 0.5 to its Spanish noun and a different 3-letter start. It also has similarity below 0.6 to every word in its Spanish story. 12 candidate nouns were dropped. There is no cognate subset to report.
- Answer words and fact templates are disjoint across splits. Roles, scene-shift sentences and closing sentences are shared.

| Split | Stories | Questions | Use |
|---|---|---|---|
| train | 40 | 160 | smoke, Stage 0 layer choice |
| val | 60 | 240 | Stage 0 gates, Stage 1 map choice |
| test | 120 | 480 | Stage 1 verdict, once |

- Test IDs sha256: `c7383f5cd680ead3d023f8a2bf252e7ade39c05fea1c6754435430d13bed124a`
- Test content sha256: `0ec3ee6d7c94233897f8a98641985df1660b6d379c4c5ff930c3a18bb6de2bd9`
- Whole file sha256: `480b9e9cc482ff4ea60f432c26256e8333f4da1bc98826aa424113d6416b3d49`

**Scope:** these are simple synthetic stories. A pass says nothing about natural narratives.

**Map-fitting text:** the 5,000 English SQuAD training sentences in `experiments/stranger/data/calibration_en.json`, read only. Their Spanish translations (`calibration_es_5k.json`) are used only by arms marked "Spanish in fit". Test answer words may occur in this text; we will report results split by whether they do.

## 3. Common method

- Prompt: `Read the text, then answer the question with just the short answer in English, no explanation.\nText: {story}\nQuestion: {q}\nAnswer:`. Raw completion, greedy, 16 new tokens, first line only.
- **State arms:** every story position in Phi's prompt holds the gap token ` _` (id 1175). States replace the hidden vectors entering layer r at those positions. Code asserts that no real story token is present.
- States are read with the prefix `Text: `. Prefix positions are never sent or used in fitting.
- **Grading:** whole-word match to an accepted English answer, singular or plural. An output that also names the foil is wrong. Every raw output is saved. Spanish answers score wrong; the rate of correct Spanish answers is reported separately.
- **Confidence intervals:** paired bootstrap, 10,000 resamples, clustered by **story**. Any interval that decides a gate or verdict must also exclude 0 when clustered by **answer word** and by **fact template**. Val has 10 templates and test has 15, so the template intervals are rough and are a robustness check.

## 4. Stage 0: Phi-4-mini alone

Layers are chosen on train, gates are scored on val, and test is not touched.

### G0. Is the test fair?
Arms: English story, Spanish story, no story (blind), another story's text (`wrong_story`).
**Pass:** English ≥ 80%, Spanish ≥ 70%, and both blind and wrong_story ≤ 20%. **Fail:** stop everything.

### GB. Boundary compression (English story, k = 4)
- **Surprisal-detected boundaries (primary):** for each sentence after the first, average Phi's surprisal over that sentence's first 5 tokens. Take the 3 highest-scoring sentence starts. The boundary state is the last token of the sentence *before* each one, plus the story's last token. The detector never sees event labels. We report how often it finds true event ends.
- Controls at k = 4: random mid-sentence tokens (5 seeds), and uniform stride (last token of each of 4 equal parts).
- Reported, not gating: random sentence ends (5 seeds), true event ends, and k = 6. If random sentence ends match detected boundaries, we may only say "sentence ends", not "event boundaries".
- States are Phi's own, layer r to layer r, r in {8, 12, 16, 20, 24}. The layer is chosen on train for the best primary score; each control gets its own best train layer.
- **Generous upper bound, reported only:** keep the real story but block attention from every later position to all story positions except the k chosen ones, at all layers. This removes any splicing damage.

**Pass:** primary beats the better of random and uniform by ≥ +10 points (CI > 0), and beats the better of blind and wrong_story by ≥ +20 points (CI > 0). **Fail:** Route B stops and no cross-model boundary run happens. The upper bound cannot rescue it.

### GX. Can Phi use its own deep Spanish states?
Phi reads the Spanish story. Its own states at all positions go back in at layer r, with the question in English. r in {8, 10, 12, 14, 16}. The same English-story arm is reported.
**Pass:** the best train layer scores ≥ 60% on val and beats the better of blind and wrong_story by ≥ +40 points (CI > 0). Receiver layers that score ≥ 60% on val are the only ones allowed in Stage 1. **Fail:** Route X stops.

| Result | Next step |
|---|---|
| G0 fails | Stop. Report the data as unusable |
| GB and GX both fail | Stop. No cross-model run |
| Only GX passes | Stage 1, Route X |
| Only GB passes | Stop and ask t2kj; cross-model boundaries would need a new amendment |
| Both pass | Stage 1, Route X, with a k = 4 boundary arm added as exploratory |

## 5. Stage 1: Qwen reads Spanish, Phi answers in English

One model is loaded at a time. Qwen's states are cached to disk, Qwen is freed, then Phi is loaded.

**Payload:** one mapped vector per Qwen story token, in Qwen's order and count. Phi's tokenizer never sees the Spanish story in these arms.

**Primary map (`deep_en_fit`):** fitted on English only. Both models read the same 5,000 English sentences; tokens are paired where both tokenizers end at the same character. Two map types: scaled ridge (alpha 0.1, as in Exp D) and centred rotation with one scale.

**Choice on val only:** r from the layers GX allows, sender layer s = round(36r/32) + {0, 3, 6}, and 2 map types. This is at most 30 settings. The single best val setting is written to `LOCK.json` with code hashes before test. Test is run once.

| Arm | Spanish in fit? | Role |
|---|---|---|
| `deep_en_fit` | no | **Primary** |
| `blind` | none | floor |
| `wrong_story` (primary map, another story's states) | no | floor |
| `L0_map` (same English token pairs, layer 0 to layer 0; map type chosen on val) | no | floor |
| `L0_sentmean_es_en` (Exp A H3-5k method) | yes, parallel | floor |
| `sentence_permuted` (primary setting, sentences mispaired when fitting) | no | floor |
| `phi_spanish_self` (Phi's own Spanish states, same r) | none | ceiling |
| `L0_es_fit` (layer 0, fitted on Spanish text paired with itself) | yes | reported |
| `spanish_text`, `english_text` | none | practical bar |
| `short_english` (Qwen reads the Spanish and writes English in at most 30% of the story's Phi tokens) | none | practical bar |

`L0_es_fit` may do well simply by delivering Spanish words that Phi can read. If it matches the primary arm, we must say that Spanish calibration at the word layer is enough, so deep layers are not *needed*.

### Verdicts (test, 480 questions)
Floor = the best of blind, wrong_story, L0_map, L0_sentmean_es_en and sentence_permuted. The primary must meet the rule against **each** of them, so picking the best floor adds no bias.

- **X PASS:** at least +15 points over every floor arm, with every CI above 0 under all three clusterings.
- **X INCONCLUSIVE:** at least +7 points over every floor arm, but not a pass.
- **X FAIL:** anything else.
- **Binding (reported with X):** correct rate minus foil rate, with CI. If this CI includes 0, X can claim word transfer only, not who-did-what.
- **WORTH IT (separate):** primary minus `short_english`, and primary minus `spanish_text`, both with CIs. Practical value requires beating both with CI > 0. We expect this to fail.

## 6. Memory, GPU lock and stop time

- `mx.set_memory_limit(15 GB)`, `mx.set_cache_limit(2 GB)`. The MLX memory limit is a guideline to the allocator, so code also checks after every batch and stops the run if active + cache or peak exceeds **18 GB**, or process RSS exceeds 20 GB. Active, cache, peak and RSS are all logged; peak alone hid the cache in Thread 4.
- Logits are computed in position chunks of 32. States are saved as float16 per layer and never all held in memory. Fitting uses running sums.
- Lock: atomic `mkdir experiments/concept_gap/.gpu.lock` with a retry loop. Release with `rmdir` in `finally`, only if this process made it. SIGTERM and SIGINT are turned into exceptions so `finally` runs. We never remove another pair's lock.
- **Stop time:** no lock is taken after 11:00 PM ET. Any run still going at 11:10 PM saves, frees the model and releases the lock, well before 11:20 PM. Work continues later from per-batch JSONL files.
- Local cached models only, with `HF_HUB_OFFLINE=1`. Llama-3.1-8B is **not** used: at about 16 GB it does not fit under this cap. Replicating with it would need an amendment.

## 7. Smoke runs and audit trail

- `--smoke` loads train rows only; val and test rows are dropped before any model code sees them, and an assertion checks it. Smoke writes to `out_smoke/` and never decides a gate.
- Real runs check the data hashes and `LOCK.json`, and refuse to overwrite existing outputs. Stage 0 code never loads test rows.
- Raw files hold one row per question and arm: id, story, split, arm, layers, map, seed, chosen positions, k, raw output, golds, foil, correct, named_foil, Spanish_correct.
- ev-helium recounts every gate and verdict from the raw files with its own code before anything is reported to t2kj.

## 8. What we will not claim

- Nothing about brains or human event segmentation. That is only where the idea came from.
- "Language-independent meaning" does not follow from a pass. Qwen's deep states may still be partly Spanish-specific.
- A B failure covers passive states in Phi at these layers and k, not trained compression.
- Not "Spanish works at the word layer" or "never works" beyond the fits listed here.

## 9. Questions for ev-helium

1. Is GX (≥ 60% and +40) the right bar before spending GPU on Stage 1?
2. Is any floor arm missing or too weak, especially at the word layer?
3. Is "sentence end before a surprising sentence start" a fair event-boundary detector?
4. Do the shared scene-shift and closing sentences across splits leak anything that matters?
