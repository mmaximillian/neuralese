# Thread 5: event-boundary states and deep Spanish-to-English transfer

Builder: ev-opus. Auditor: ev-helium. Lead: t2kj. Drafted 2026-12-24, before any model run.
Status: **r1** (fixes from AUDIT_r0.md; r0 kept as SPEC_r0.md). **No GPU run until ev-helium records SIGNED in an AUDIT file.**
After sign-off, changes go in dated amendments. Thresholds are never edited in place.

## 1. Questions

- **B (boundary compression, Phi only):** do Phi-4-mini's states at a few event boundaries carry a story better than the same number of states taken elsewhere?
- **X (deep cross-language transfer):** Qwen3-4B reads a Spanish story. We map its deep states into Phi with a map fitted **only on English text**. Can Phi answer English questions about the story, where the same method at the word layer cannot?

The two questions get separate Stage 0 gates, because B is likely to fail. Thread 4 kept 30% of positions and fell from 78% to 41%. Exp D got 1.2% from one own state at a name. Exp E found neutral tokens do not passively carry a backstory. A failed B stops the compression claim only. X sends every position, so it makes no compression claim.

## 2. Data (built, CPU only: `build_data.py`, `data.jsonl`, `splits.json`)

- Parallel English/Spanish stories written from hand-made templates. Each story has 4 events of 3 sentences: a time or scene shift, one fact, one neutral closing sentence. The event's last token is therefore never the answer.
- 4 questions per story, one per event, always asked in English. Events come in 2 same-template pairs with different roles ("The thief found a broom under the bed" / "The farmer found a ring under the bed"). Each question has a **foil** in its own story, so naming the right kind of word is not enough.
- No proper names and no numbers anywhere.
- **Strictly non-cognate, enforced in code:** every accepted English answer has normalized edit similarity below 0.5 to its Spanish noun and a different 3-letter start. It also has similarity below 0.6 to every word in its Spanish story. The filter dropped 12 candidate nouns. Edit distance misses some real cognates and loanwords, so 10 more were removed by hand: cave, jacket, market, school, tower (audit F1), and kitchen, goose, hat (sombrero), donkey (burro), bedroom (dormitorio). There is no cognate subset to report.
- Answer words and fact templates are disjoint across splits. Roles, scene-shift sentences and closing sentences are shared.

| Split | Stories | Questions | Use |
|---|---|---|---|
| train | 40 | 160 | smoke, Stage 0 layer choice |
| val | 60 | 240 | Stage 0 gates, Stage 1 map choice |
| test | 120 | 480 | Stage 1 verdict, once |

- Test IDs sha256: `c7383f5cd680ead3d023f8a2bf252e7ade39c05fea1c6754435430d13bed124a`
- Test content sha256: `6915db4c6a408099f0ea9bfa112dac3369c3109b97f70d028aea631443615249`
- Whole file sha256: `6cdd06241fdb0b32f20ceaa111fb31a3958e8586ccfaf71064c6044b1751a876`

**Scope:** these are simple synthetic stories. A pass says nothing about natural narratives.

**Map-fitting text:** the 5,000 English SQuAD training sentences in `experiments/stranger/data/calibration_en.json`, read only. Their Spanish translations (`calibration_es_5k.json`) are used only by arms marked "Spanish in fit". That translation was made by Qwen3-4B itself, so those arms may favour Qwen as sender. Of the 49 test answer words, 24 occur in the English fitting text (241 of 480 questions) and 18 of their Spanish nouns occur in the Spanish text. X accuracy is reported split by English seen/unseen, and for "Spanish in fit" arms also by Spanish seen/unseen.

## 3. Common method

- Prompt: `Read the text, then answer the question with just the short answer in English, no explanation.\nText: {story}\nQuestion: {q}\nAnswer:`. Raw completion, greedy, 16 new tokens, first line only.
- **State arms:** every story position in Phi's prompt holds the gap token ` _` (id 1175). States replace the hidden vectors entering layer r at those positions. Code asserts that no real story token is present.
- States are read with the prefix `Text: `. Prefix positions are never sent or used in fitting.
- **Grading:** whole-word match to an accepted English answer, singular or plural. An output that also names the foil is wrong. Every raw output is saved. Spanish answers score wrong; the rate of correct Spanish answers is reported separately.
- **Confidence intervals:** paired bootstrap, 10,000 resamples, clustered by **story**. Any interval that decides a gate or verdict must also exclude 0 when clustered by **answer word** and by **fact template**. Val has 10 templates and test has 15, so the template intervals are rough and are a robustness check.

## 4. Stage 0: Phi-4-mini alone

Layers are chosen on train, gates are scored on val, and test is not touched.

### G0. Is the test fair?
Arms: English story, Spanish story, no story (blind), another story's text (`wrong_story`: the first later story in the split that shares no accepted answer and, if possible, no template; currently 0 shared of either in train and val).
**Pass:** English ≥ 80%, Spanish ≥ 70%, and both blind and wrong_story ≤ 20%. **Fail:** stop everything.

### GB. Boundary compression (English story, k = 4)
- **Surprisal-detected boundaries (primary):** for each sentence after the first, average Phi's surprisal over that sentence's first 5 tokens. Take the 3 highest-scoring sentence starts. The boundary state is the last token of the sentence *before* each one, plus the story's last token. The detector never sees event labels. We report how often it finds true event ends.
- Controls at k = 4: random mid-sentence tokens (5 seeds), and uniform stride (last token of each of 4 equal parts).
- Reported, not gating: random sentence ends (5 seeds), true event ends, and k = 6. We also report the share of chosen positions that end a scene-shift, fact or closing sentence, because the detector may prefer the end of the scene shift, before the fact has been read.
- States are Phi's own, layer r to layer r, r in {8, 12, 16, 20, 24}. The layer is chosen on train for the best primary score; each control gets its own best train layer.
- **Generous upper bound, reported only:** keep the real story but block attention from every later position to all story positions except the k chosen ones, at all layers. This removes any splicing damage.

**Pass:** primary beats the better of random and uniform by ≥ +10 points (CI > 0), and beats the better of blind and wrong_story by ≥ +20 points (CI > 0). This is the gate, labelled `GB_SENTENCE_END`. The stronger label `GB_EVENT_BOUNDARY` also needs a win over random sentence ends (CI > 0). Without it we may only say "sentence ends". **Fail:** Route B stops and no cross-model boundary run happens. The upper bound cannot rescue it.

### GX. Can Phi use its own deep Spanish states?
Phi reads the Spanish story. Its own states at all positions go back in at layer r, with the question in English. r in {8, 10, 12, 14, 16, 20, 24}. The same English-story arm is reported.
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

**Choice on val only:** r from the layers GX allows, sender layer s = round(36r/32) + {0, 3, 6}, and 2 map types. This is at most 42 settings. The single best val setting is written to `LOCK.json` with code hashes before test. Test is run once.

| Arm | Spanish in fit? | Role |
|---|---|---|
| `deep_en_fit` | no | **Primary** |
| `blind` | none | floor |
| `wrong_story` (primary map, another story's states) | no | floor |
| `L0_map` (same English token pairs, layer 0 to layer 0; map type chosen on val) | no | floor |
| `L0_sentmean_es_en` (Exp A H3-5k idea, but fitted directly from Qwen Spanish to Phi English sentence means with no hub, so stronger than H3-5k) | yes, parallel | floor |
| `sentence_permuted` (primary setting; a fixed derangement, seed 7, so no sentence is paired with itself; tokens paired in order up to the shorter length; code asserts the pair count is at least 50% of the true fit) | no | floor |
| `phi_spanish_self` (Phi's own Spanish states, same r) | none | ceiling |
| `L0_es_fit` (layer 0, fitted on Spanish text paired with itself) | yes | reported |
| `spanish_text`, `english_text` | none | practical bar |
| `short_english` (Qwen reads the Spanish and is asked for one very short clause per event, covering all four; cut at floor(0.30 x the English story's Phi tokens); we report how many of the 4 answers survive) | none | practical bar |

`L0_es_fit` may do well simply by delivering Spanish words that Phi can read. If it matches the primary arm, we must say that Spanish calibration at the word layer is enough, so deep layers are not *needed*.

### Verdicts (test, 480 questions)
Floor = the best of blind, wrong_story, L0_map, L0_sentmean_es_en and sentence_permuted. The primary must meet the rule against **each** of them, so picking the best floor adds no bias. "Every CI" means all three clusterings.

- **X WORD PASS:** at least +15 points over every floor arm, with every CI above 0. This alone supports word transfer only.
- **X PASS:** X WORD PASS, **and** correct rate minus foil rate has every CI above 0. Without this second part we do not claim question answering, situation models or who-did-what.
- **X INCONCLUSIVE:** at least +7 points over every floor arm, but not X WORD PASS.
- **X FAIL:** anything else.
- **Are deep layers needed?** `deep_en_fit` minus `L0_es_fit`, paired, every CI. Only a win here lets us say deep layers beat Spanish calibration at the word layer.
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
- Stage 1 code and its lock file get their own ev-helium review before any Stage 1 GPU run.
- ev-helium recounts every gate and verdict from the raw files with its own code before anything is reported to t2kj.

## 8. What we will not claim

- Nothing about brains or human event segmentation. That is only where the idea came from.
- "Language-independent meaning" does not follow from a pass. Qwen's deep states may still be partly Spanish-specific.
- The boundary detector's behaviour depends on our fixed pool of 12 scene-shift and 10 closing sentences, which repeat across train and val. B results do not extend to other text.
- A B failure covers passive states in Phi at these layers and k, not trained compression.
- Not "Spanish works at the word layer" or "never works" beyond the fits listed here.

## Amendments

### Amendment 1 (2026-12-24, after the train-only smoke run, before any val or test row was run)

**Why.** The smoke run (24 train questions, not evidence for any gate) showed that Phi often gives the right answer in Spanish when it is fed its own Spanish states: "En el pozo" for "In the well". English-only grading marks that wrong. At layer 8 it gave 7 of 24 in English only and 17 of 24 in either language. GX asks whether the content survives, so English-only grading would measure answer language instead. **We saw these numbers before writing this amendment, and it makes GX easier to pass.**

1. **Either-language score:** the accepted answer in English *or* Spanish, with the foil named in neither. It is used for GX (score, train layer choice, allowed layers) and for the Spanish-text line of G0. Blind and wrong_story are scored the same way in those comparisons. The thresholds do not change (G0 Spanish 70%, GX 60% and +40). English-only scores are always shown beside it.
2. **Everything else stays English-only,** including GB and every Stage 1 verdict. The answers are non-cognate, so a Spanish answer in Stage 1 would show that Spanish crossed, not meaning in English. Stage 1 will report either-language scores as a secondary number.
3. **Prompt pilot, train only** (`stage0.py --pilot`): ending A is `Answer:`, ending B is `Answer (a short phrase in English):`. 40 train stories, Spanish own-state arms at layers 8 to 16 plus both text arms. B is used for **all** arms only if its best-layer English-only score is at least 5 points above A's and English text stays at 80% or more. Otherwise A stays. The rule is in code, and no other prompts will be tried.
4. **Speed only:** generation stops when every answer in the batch has finished its first line. This cannot change the saved text.

If GX passes on the either-language score but fails on English-only, the report must say so, and Stage 1's English score is limited by that.

### Amendment 2 (2026-12-24, after Stage 0, before any Stage 1 run)

No threshold changes. Stage 0 allows only layer 8, so X tests **early-mid layers, not deep ones**, and arm names with "deep" keep that name only for continuity. Stated in advance: Phi reading its own Spanish states at layer 8 scored 20.4% in English only (72.1% in either language) on val, so an X pass is unlikely, and a fail would not show that the content did not cross.

1. **Settings:** r = 8, s in {9, 12, 15}, ridge or rotation: 6 settings. The best val English-only score wins; ties go to the earlier layer, then ridge. All three layer-0 arms also get their better map type on val.
2. **Layer-0 sentence-mean arm:** each mapped vector is rescaled to the average size of Phi's token vectors, as in Exp A.
3. **One added arm, reported only:** `deep_english_story` sends Qwen's states from the *English* story through the same map. If it works and the Spanish one does not, the problem is the language and not the map.
4. **Order:** val choice and map hashes are written to `choice.json` before any test row can be loaded (enforced in code). Test runs once.
5. **"Are deep layers needed?"** is renamed "does the early-mid layer beat Spanish calibration at the word layer?".
6. If X fails, the either-language score decides nothing. It is reported to show whether Spanish answers crossed.
