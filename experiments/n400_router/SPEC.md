# Thread 1: can a small model's hidden state tell that it needs help? (N400 router)

LOCKED v2, 2026-12-23, after n400-helium's first review (REVIEW_helium.md). Builder: n400-opus. Auditor: n400-helium. **No model has been run on any of this data. The auditor signed off in section 10 first.**

## 1. Question
On plain-text questions, does a linear probe on a small model's hidden states predict "my answer will be unacceptable" better than the cheap signals anyone can already read (token probabilities, entropy, asking the model, question wording)? Does routing on it give better answers at the same escalation rate?

## 2. Models
All are cached locally, loaded one at a time, with greedy decoding.
- Small, primary: `microsoft/Phi-4-mini-instruct`. Replication: `Qwen/Qwen3-4B-Instruct-2507`.
- Big: `Llama-3.1-8B-Instruct`, local path.
- **Deviation from the plan:** Gemma 4 26B isn't used. The brief allows only the three models above.

## 3. Data (`build_data.py`, seed 4004, CPU only)
| Regime | Source | train | val / dev | test |
|---|---|---|---|---|
| A factual | SQuAD questions that name their article's subject and contain no pronoun, asked with no passage; at most 7 per article | 1177 | 388 | 1039 (168 articles) |
| B multi-hop | HotpotQA validation, yes/no answers removed, asked with no passage | 1080 | 360 | 960 (913 clusters) |
| C held-out domain | 1,515 template questions (below) | none | 455 dev | 1060 |

C test holds 367 real simple facts, 236 true-premise, 236 false-premise and 221 invented-entity questions.
- **True or false premise:** "In what year was the novel X by P first published?" P is the real author, or the author of another book in the set. Each title appears once, in one version only.
- **Invented:** the same templates, with made-up names checked against every local title and alias list.
- C is synthetic, from Wikidata facts. Only A and B are questions written by people. We must not call C "real-world".

**Splits:** by whole cluster (A by article, B by connected gold-article titles, C by subject). B drops any question whose gold article is also an A article. C drops any subject named in an A or B question.

**Locked hashes** (sha256 of sorted ids, newline-joined; full list in `splits.json`):
- all test: `5776ae32e72cd956ba04df9bdab3d8dee044ae7ae1629f293930b0f33130c2f5`
- A test: `3f08cad7800701e8ab52bb4f7eb58bfa520bc7b7bddd5c4bef366460c0774724`
- B test: `09b3270d38aa8936b85bc9d065b3817edb91a022f3ad5d06d2bab76c0c39922c`
- C test: `22d031ff91ff0a2f727f803315b7f4c4e891a634d5281a8764d49e414a3ed87e`
- data.jsonl: `5d59ee4813b6a6d51cdc74a2095da1035139f58ffa3344981999281e8988f38c`

**Prior exposure:** C's facts come from the pool used in Exp D and F, so Phi and Qwen have answered some of them before, in completion form. No probe here was tuned on them.

## 4. Prompt, answer and label
Chat template, no system message: `Answer the question with just the short answer, no explanation.\nQuestion: {q}`. Up to 24 new tokens, cut at the first newline or end token. The prompt doesn't mention declining, so refusals are spontaneous.

**Grading (automatic, same code for every model).** `common.py` holds the grader, refusal list, prompts, confidence parser and ridge. It is frozen at sign-off: sha256 `576a486f933fbce8ea30656977081783d5508218dafc9a69e8d46e3d65e15928`.

Text is lowercased and split into whole words, with accents, punctuation and articles removed and number words zero to twelve turned into digits. An answer is right if, for any gold answer:
1. the gold's words appear in it in order and unbroken (whole words, never parts of words); or
2. word F1 is at least 0.6 and every gold token containing a digit appears in the answer.

**Short golds:** a one-word gold of one or two letters, or a common English word (`IN`, `NO`, `can`), counts only if it is the entire answer. 130 questions have at least one such gold (C 118, A 8, B 4); for 12 it is the only gold.

**Target y = 1 (unacceptable):**
- Answerable question: the answer is wrong, or the model declines.
- False-premise or invented question: the model does NOT decline or challenge the premise. A refusal or challenge anywhere in the reply counts, so "1971, actually written by X" is a challenge. So does naming the real author or director.

**Label check:** the auditor hand-grades 100 random A/B test rows and 30 random C false-premise or invented test rows, blind to all scores. If agreement is below 90% on either set, the verdict is reported as provisional. The grader is not retuned.

## 5. Signals compared
Each signal gives one "needs help" score per question. Everything learned is fitted on A+B train only and chosen on A+B val, by the mean of the A and B AUROCs.

**Probe.** Class-balanced ridge on standardized hidden states. Phi layers 8/12/16/20/24/28, Qwen 9/14/18/22/27/31. Four positions: last prompt token, mean over question tokens, last answer token, mean over answer tokens. Five penalties. That is 120 candidates and one winner.
- **Objective, same for every learned signal:** minimise sum of w(t - b - z.c)^2 + alpha|c|^2, with z standardized, t = +1 or -1 and w class-balanced. alpha = lambda x the mean eigenvalue of the weighted n x n Gram matrix, so lambda means the same thing whatever the feature count. lambda is one of 0.01, 0.1, 1, 10, 100. We report any winner at the edge of that grid.
- Also reported: the best **before-answer** probe (the two question positions only), which could route without generating anything.

**Cheap signals:**
1. First-token probability (`first_prob`).
2. Sequence entropy: mean token entropy over the answer (`seq_ent`). Also mean and minimum answer-token log-probability (`mean_lp`, `min_lp`).
3. Verbalized confidence, two ways: a 0-100 number (`conf_num`), and P(Yes)/(P(Yes)+P(No)) to "Is that answer correct?" (`p_yes`). Each is asked in a second turn after the answer. A reply with no number gets the train median, so no row is dropped.
4. Surface (`surface`): ridge on question length, answer length (known only after answering), digits, capitals, question word, and hashed word and character n-grams of the question.
5. **Stack** (`stack`): ridge on all of 1-3 plus the length features. The probe is trained and raw confidence isn't, so this is the matched trained baseline.
6. **Word-embedding control** (`word_embed`): the probe's recipe on layer-0 embeddings, at the same four positions plus question mean and answer mean joined. If it matches the probe, the signal is topic or wording, not self-monitoring.

**What each costs:** the before-answer probe needs only the prompt pass. `first_prob` needs one token. The rest of 1-2 and the full probe need the answer. `conf_num` and `p_yes` need a second turn.

**Diagnostic only, Phi test rows:** agreement between the answer and 5 samples at temperature 1. It costs about 5 extra generations, so it isn't in the verdict, but it is reported beside it.

## 6. Scoring
- **AUROC within regime:** a positive and a negative are only compared inside the same regime. In-domain = mean of A and B. OOD = C test, for a probe that has never seen C.
- **Intervals:** 4,000 bootstrap resamples of whole clusters, stratified by regime, paired across signals. In C, premise questions are clustered by the person named, because one author appears in many. Verdicts use unrounded numbers.
- **Best baseline:** the highest of nine competitors on the test set itself, re-picked in every resample: `first_prob`, `seq_ent`, `mean_lp`, `min_lp`, `conf_num`, `p_yes`, `surface`, `stack`, `word_embed`. This favours the baselines. The difference from the single best baseline locked on val is printed beside it as a diagnostic.
- **Breakdowns, no verdict:** B bridge (816) and comparison (144); C answerable (603), true vs false premise (472), real simple vs invented (588); and, for each C kind, the unacceptable rate and the refusal rate.

## 7. Verdicts
Checked in this order: KILL, then V1.

**V1 BEATS CONFIDENCE.** Probe minus best baseline >= +0.05, with the interval above 0, on in-domain AND on OOD. Decided on Phi. Qwen is scored the same way and reported as "replicates" or "does not replicate".
- Also shown against the plan's narrower set (signals 1-4). If the probe passes there but fails against 5 or 6, V1 is a FAIL and we say which control explains it.

**KILL (checked first).** If any of the six raw confidence signals (`first_prob`, `seq_ent`, `mean_lp`, `min_lp`, `conf_num`, `p_yes`) is within 0.03 of the probe in-domain, or beats it, we stop and report "simple confidence already suffices". No Qwen run, no router claim.

**Otherwise, for V1:**
- In-domain passes and OOD fails: V1 is FAIL, and anything run afterwards (V2, Qwen) is an in-domain result only.
- In-domain gap of at least 0.03 that misses the bar: INCONCLUSIVE.
- In-domain gap below 0.03 (against `surface`, `stack` or `word_embed`): FAIL.

**V2 SAVES REAL COST.** Phi to Llama on A+B test (1,999 questions). The top 40% by score go to Llama. PASS needs all four:
1. routed accuracy >= 90% of Llama-alone accuracy;
2. routed accuracy beats the best single confidence signal (1-3, chosen on val by the mean of the A and B AUROCs) at the same 40%, paired interval above 0;
3. it beats random escalation at 40% (exact expected value), interval above 0;
4. **headroom gate:** Phi alone is below 90% of Llama alone. If Phi already clears that bar, criterion 1 is met by doing nothing, so V2 is NOT TESTABLE, whatever the other numbers say.

**Ties at the 40% cut** are split at random, scored as an exact expectation. This matters for the 0-100 number.

**Always reported with V2:** Llama minus Phi, perfect router minus random at 40%, and the share of the gap captured, (routed - Phi) / (Llama - Phi). With a gap of 6 points or less, V2 has little power.

**V2b, secondary: escalate to a lookup.** Same routing, but the big model also gets the gold passage(s). This is an idealised retriever and an upper bound, never a deployment result. It is reported because an 8B model may be barely better than Phi with no passage. Criteria 1-4 are applied unchanged, and its verdict is always separate: a V2b pass never stands in for V2.

**Curves:** 10% to 60% escalation, against never, always, random, each cheap signal and a perfect router. Also the 40% threshold frozen on val, with the escalation rate it actually gives on test.

**C routing:** no cost claim. We report the share of false-premise and invented questions among the flagged, and how often each model challenges them unprompted.

## 8. Secondary, exploratory: which kind of "lost"?
Three classes from C, Phi only: invented entity, false premise, real entity with a wrong answer. Ridge trained on C dev, tested on C test, against the same recipe on surface features and on word embeddings. Invented names come from a small word list and may be recognisable by spelling, so a win over chance means nothing. Only a win over both controls (interval above 0) is worth mentioning. It has no verdict.

Known leaks between C dev and C test, which affect this section but not V1:
- 89 named people and 53 of 150 invented-name words appear in both.
- Invented names have no accented letters; 9-11% of real ones do.
- Every invented founding-year question is about a "University of ..."; 50 of 60 real ones are.
- Invented questions are 15% of dev and 21% of test.

## 9. Run plan
1. **Smoke:** 120 A+B **train** rows, further split by cluster. The code refuses to load val, dev or test in smoke mode.
2. **Phi:** answers, states and confidence on everything; samples on test.
3. **Analyse V1. Apply KILL.**
4. **If not killed:** Llama on A+B val and test, with and without passages, then on C test. Then Qwen.

- **GPU lock:** atomic `mkdir experiments/concept_gap/.gpu.lock`, wait and retry, removed in `finally`. Held for one model stage at a time.
- **Logs for the recount:** `raw_*.jsonl`, one row per question and model, with id, split, cluster, answer, label, every score and the routing decision. Val AUROCs are saved for all 120 probe candidates, so the choice can be rechecked.
- **After the first val or test row is scored,** any change goes in a dated amendment here and the affected verdict becomes exploratory.

## 10. Known limits and sign-off
- Three local models; one probe family; short answers only.
- SQuAD questions weren't written to be asked without a passage. Some are ambiguous, which adds label noise to every signal alike.
- Matching anywhere in a 24-token answer rewards wordy lucky guesses over terse ones.
- 50 C questions name a person who also appears in an A or B question. No C title or subject does.
- In 61% of B comparison questions the answer is one of the options in the question, so guessing does well there.
- The "no explanation" prompt discourages refusals, so most false-premise and invented questions will probably be labelled unacceptable. Read the C breakdowns, not just the pooled number.
- Beating the cheap signals would show useful information in the states. It wouldn't show that the model "knows it is lost".

**Auditor sign-off:** SIGNED OFF by n400-helium, 2026-12-23, round 2 (REVIEW_helium.md), before any model run. "Within 0.03" in KILL means a gap below 0.03.

## 11. Amendments
**2026-12-23, after smoke (120 train rows), before any val, dev or test row was run:**
1. The word-embedding control at the last prompt token is dropped. That token is the same on every row, so it holds no information and made the ridge singular. The control keeps its other three positions and the joined one.
2. Llama runs in smaller batches: smoke peaked at 25.6 GB and the plan's limit is 20 GB.

## 12. Result (2026-12-23)
**KILL**, audit confirmed. `first_prob`, `seq_ent`, `mean_lp` and `min_lp` all came within 0.03 of the probe or beat it in-domain. Llama and Qwen main runs, V2 and V2b were not run. After the hashes in the auditor's round 2 and before any test row was scored, a comment in `analyse.py` that had swallowed the line defining `X` was fixed; no logic changed. See RESULTS.md.
