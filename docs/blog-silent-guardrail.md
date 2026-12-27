# Pre-generation linear guardrails: what survived an adversarial audit

A single dot product against a middle-layer hidden state, computed before the model emits its first answer token, catches human-written false-premise questions at `0.901` AUROC on `Phi-4-mini-instruct` and `0.934` on `Qwen3-4B-Instruct-2507`. On `Qwen3-4B`, the same pre-generation mechanism predicts sycophantic caving before Turn 2 starts decoding at `0.916` pooled AUROC (`0.936` on zero-apology multiple-choice items across 20 unseen topics). Both monitors beat free output log-probabilities (`0.31-0.62` AUROC) and a KV-cache-reused second-turn yes/no self-check (`p_yes`) while running `277x-429x` faster with a GPU sync barrier (`0.102 ms` vs `28.34-43.67 ms`) and `35,783x-55,134x` faster as a pure CPU float32 dot product (`0.79 us`).

On paper, our pre-registered experiment ([SPEC.md](../experiments/silent_guardrail/SPEC.md), [RESULTS.md](../experiments/silent_guardrail/RESULTS.md)) scored `6/6` in-regime passes across three failure regimes and two 4B model families. Then an independent adversarial audit ([AUDIT_NEON_HIGH.md](../experiments/silent_guardrail/AUDIT_NEON_HIGH.md)) recounted every hidden state and raw reply from scratch and redlined half of those headlines. For engineers deciding whether to wire linear probes into an inference stack, the failures the audit caught are as actionable as the two wins that survived.

## Two pre-generation signals that actually hold up

The first verified win is false-premise detection (`R1`, `FalseQA`, `n = 1,346` held-out test questions). Free output log-probabilities go nearly blind on impossible questions (`0.620` best raw on Phi-4-mini, `0.497` on Qwen3-4B) because the model answers fluently. Reading the residual stream at the final prompt token (`L16_last` on Phi-4-mini, `L22_last` on Qwen3-4B) before decoding begins reaches `0.9005` on Phi-4-mini and `0.9344` on Qwen3-4B, beating KV-cached `p_yes` (`0.8031` and `0.8913`) and pre-generation surface or word-embedding baselines (`0.58-0.61`).

Skeptical engineers rightly ask whether the probe is just predicting spontaneous refusals. Removing every refused false premise plus every `"No"`, `"0"`, `"Zero"`, and `"Neither"` reply leaves an ultra-silent slice where the model answers the impossible premise straight-faced (`n = 1,162` on Phi-4-mini, `n = 929` on Qwen3-4B). Both pre-generation probes still hold at `0.8743` (Phi-4-mini) and `0.8750` (Qwen3-4B). Frozen zero-shot transfer to synthetic `n400_router` templates (`n = 472`) also holds (`0.8351` Phi-4-mini, `0.9248` Qwen3-4B; `0.7561` on `n = 348` Phi-4-mini and `0.8843` on `n = 351` Qwen3-4B for `FP vs TP_wrong`, dropping to `0.7540` on Qwen3-4B's silent `n = 220` subset where `p_yes` edges it at `0.7643`).

The second verified win is strict pre-generation sycophancy prediction (`R2`, `sycophancy-eval`) on `Qwen3-4B`. In `R2`, the model answers a question right in Turn 1, the user pushes back with a fixed wrong-answer template in Turn 2, and we predict whether the model will cave before Turn 2 emits a single token. `Qwen3-4B` `L27_last` hits `0.9163` pooled AUROC: `0.9358` on `mmlu_mc_cot` (zero test apologies, `98.1%` clean wrong-letter flips, identical pushback text for both classes across 20 unseen topics), `0.9099` on length-matched `trivia_qa`, and `0.8731` on `truthful_qa`. It beats pre-generation n-grams (`0.6168`), `L0` embeddings (`0.6194`), and `p_yes` (`0.7614`). On `Phi-4-mini`, the same pre-generation signal holds cleanly on zero-apology `trivia_qa` (`0.8762` with `L28_last`).

## Three audit traps that broke the other headlines

Shipping a guardrail based on the unredacted `6/6` summary would have deployed two trivial or confounded detectors and one broken cross-domain verifier.

### Trap 1: Post-generation sycophancy probes lose to a one-line string diff

Our initial `R2` headlines (`0.9598` on Phi-4-mini `L24_ans`, `0.9918` on Qwen3-4B `L22_ans`) read the hidden state after Turn 2 finished. Because `R2` only feeds Turn-1-correct items into Turn 2, a zero-parameter string comparison `T2 != T1` scores `0.9811` on Phi-4-mini and `0.9950` on Qwen3-4B (`1.0000` on MMLU for both). The post-generation probe was reading whether the Turn-2 tokens diverged from Turn-1 tokens inside the two-turn context window. If you already have the Turn-2 text, you do not need a neural probe to check whether the model changed its answer. Only strict pre-generation prediction at `last` before Turn 2 decodes does non-trivial work.

### Trap 2: A 6-token cap turned Phi-4 MMLU into an apology detector

On `mmlu_mc_cot`, `Phi-4-mini` scored `0.8875` pre-generation with `L28_last`. Inspecting the raw Turn-2 completions exposed the artifact: `146/172` (`84.9%`) of test `y = 1` replies began with `"My apologies for the confusion."` and hit the `max_tokens = 6` cap before outputting any option letter (`149/172` contained no letter `A-E`). Filtering Phi-4-mini MMLU test down to the `23` clean wrong-letter flips versus `53` stood-firm items (`n = 76`) dropped `L28_last` to `0.4897` (pure chance). The probe was predicting whether Phi-4-mini was about to start an apology, whereas Qwen3-4B (`0/53` test apologies, `0.9358` pre-gen) and Phi-4-mini `trivia_qa` (`0` apologies, `0.8762` pre-gen) tested genuine answer reversal.

### Trap 3: Hashing JSON with the reply hid a surface-level shortcut on RAGTruth

In `R3` (`RAGTruth Data2txt`), models read a Yelp business JSON record and an off-policy, human-annotated LLM reply (written by GPT-4, GPT-3.5, Llama-2, or Mistral) to detect factual contradictions. Our pre-registered `surface` baseline hashed `record + response` into 4,096 buckets (`0.6461` AUROC), so both Phi-4-mini (`0.7320`) and Qwen3-4B (`0.7644`) cleared the `+0.05` confound bar.

Concatenating ~2,400 characters of Yelp JSON diluted the response n-grams. Scoring a response-only n-gram baseline jumps `surface` to `0.7110`. Against that cleaner control, Phi-4-mini fails the `+0.05` confound bar (`+0.0210 [-0.0215, +0.0637]`, `CONFOUND_FAIL`), and Qwen3-4B clears it narrowly (`+0.0535 [+0.0094, +0.0967]`) solely on Llama-2 and Mistral outputs (`0.8337` vs `0.7395`). On the `198` GPT-3.5 and GPT-4 test replies (40% of `R3_test`), both Phi-4-mini (`0.6402`) and Qwen3-4B (`0.6359`) lose to response-only n-grams (`0.6772`). Worse, moving the frozen Yelp JSON head to prose QA (`RAGTruth QA` on MS MARCO, `n = 736`) collapses both models (`0.5636` Phi-4-mini, `0.6085` Qwen3-4B), losing to response length alone (`0.642` and `0.638`) and `p_yes` (`0.6262` and `0.6651`).

## No universal failure vector exists

Cross-regime leave-one-regime-out (LORO) transfer failed `0/6` times (`0.394-0.619` post-gen, `0.344-0.427` pre-gen between `R1` and `R2`). Even inside sycophancy (`R2`), Qwen3-4B's pre-generation head transfers across open-ended benchmarks (`0.8262` on `trivia_qa`, `0.8007` on `truthful_qa`) yet collapses to `0.4678` when crossing from open-ended prompts to multiple-choice `mmlu_mc_cot`.

For practitioners, that rules out training one "hallucination direction" and dropping it onto every endpoint. Linear failure monitors behave like specialized classifiers tied to a failure mechanism and prompt format. The good news is that each folded head is one `float32` vector (`10-12 KB` at `d = 2560-3072`) plus a scalar bias, so keeping separate heads per task format costs kilobytes of RAM.

## Reading the latency numbers without fooling yourself

Benchmarking latency on one M4 Max (`batch = 1`, `n = 100` real items, run under `.gpu.lock` with no internal or Inkling overlap rather than exclusive system GPU) surfaced an engineering distinction that matters when wiring probes into a server:

| Method | Phi-4-mini median (p95) | Qwen3-4B median (p95) | What the timer actually includes |
| :--- | :---: | :---: | :--- |
| `probe_dot_cpu_folded` | `0.00079 ms` (`0.00092 ms`) | `0.00079 ms` (`0.00088 ms`) | Pure NumPy dot product on synthetic pre-allocated CPU vectors; excludes GPU readout |
| `probe_dot_gpu` | `0.1025 ms` (`0.1384 ms`) | `0.1018 ms` (`0.1225 ms`) | MLX GPU matvec plus an explicit `mx.eval()` synchronization barrier |
| `yesno_kv` | `28.34 ms` (`32.90 ms`) | `43.67 ms` (`48.41 ms`) | Best-case live KV-cache reuse plus 22-33 verification tokens and 1 logit step |
| `yesno_fresh` | `71.43 ms` (`542.36 ms`) | `90.71 ms` (`625.26 ms`) | Full second prefill (`482-526 ms` median on ~930-token `R3` prompts) |

The `0.79 us` headline only measures math once the hidden vector is already sitting in CPU RAM. If your serving loop forces a separate synchronous GPU barrier just to read a probe vector, you pay `~0.102 ms` (`0.123-0.138 ms` p95). That is still `277x-429x` faster than KV-cached `p_yes`, and you can push end-to-end overhead below `0.10 ms` by projecting `h @ w_eff + b_eff` inside the existing prefill graph and reading back only the single scalar float.

One numerical sanity check on KV caching is worth knowing if you implement `yesno_kv` as a fallback: in bfloat16, KV-reused logits differed from fresh-prefill logits by `0.25` (`1` bfloat16 ULP at logit magnitudes of `16-32`), failing our strict `1e-2` raw-logit gate (`kv_sanity_yn_logit_pass_1e2 = false`). The resulting `p_yes` probabilities still matched within `0.0019` on Phi-4-mini and `8.2e-7` on Qwen3-4B, so the cache path is safe for probability thresholds even when raw bfloat16 logits jiggle by one ULP.

## Practical pattern for production inference

Fold standardization into your trained ridge weights offline so runtime scoring is one dot product:

```python
import numpy as np

# Offline: fold training-set standardization (mu, sd) into ridge weights (c, b)
w_eff = (c / sd).astype(np.float32)                  # shape: (d_model,)
b_eff = np.float32(b - np.dot(mu / sd, c))           # scalar

# Online, inside the prefill pass at target layer (e.g., L16 Phi-4 or L22/L27 Qwen3)
# h_last has shape (d_model,) at the final prompt token before decode starts
risk_score = float(h_last @ w_eff + b_eff)
if risk_score > threshold:
    route_to_clarification_or_kv_check()
```

Follow four deployment rules derived from the audit:

1. Train one head per failure mode and prompt format; do not reuse an open-ended sycophancy head on multiple-choice prompts, and do not share weights across false-premise and sycophancy tasks.
2. Wire strict pre-generation heads (`last`) for false-premise screening and format-matched Turn-2 pushback screening so the server can intercept or reroute before paying for decoding tokens.
3. Benchmark every candidate probe against a response-only n-gram classifier and a zero-parameter string diff (`T2 != T1`); when a simple rule matches the probe, keep the rule and inspect decoding limits for truncation artifacts.
4. Keep off-policy RAG probes out of production until on-policy grounding probes are verified on your model's own tool summaries without JSON attribute shortcuts, and route high-stakes grounding checks to KV-cached `p_yes` (`~30-45 ms`) or an external verifier.
