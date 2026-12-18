---
name: model-accuracy-triage
description: Use when a model running on Tenstorrent hardware (ttnn / tt-metal) scores below its GPU or CPU reference, when you must decide which layers, ops or weights deserve more precision, or when you need a gate that catches accuracy regressions from a numerics-changing change (new dtype, rounding, fidelity, program config, fusion). Generalized from the gpt-oss-20b QuietBox 2 accuracy work.
---

# Model accuracy triage

This skill finds **where** a TT model loses accuracy and **where to spend precision** to get it back.
It turns "the eval score is low" into a ranked list of components, each with a measured cost and benefit.

The worked example is gpt-oss-20b on a QuietBox 2 (QB2, P300X2).
Its code is in tt-metal `models/demos/gpt_oss/`.
The numbers below come from that work; your model will have its own.

## Terms

- **Reference:** the Hugging Face (HF) model on CPU, in bf16 or FP32. It is the "truth" for every metric here.
- **Teacher forcing:** feed the same real tokens to both models at every position. Each position then scores one next-token prediction, and errors do not compound. Free-running generation diverges after the first different token, so it cannot localize anything.
- **PCC:** Pearson correlation of two tensors. Good for one op's output. Weak for logits: it barely moves when the top of the distribution changes.
- **KL(ref || dev):** `sum_v p_ref(v) * (log p_ref(v) - log p_dev(v))` per position, averaged. The main distribution metric. 0 means identical next-token distributions.
- **Top-1 agreement:** fraction of positions where the device argmax equals the reference argmax.
- **Top-5 hit:** fraction of positions where the reference argmax is in the device top-5.
- **Log-prob gap:** mean over positions of `log p_ref(x_next) - log p_dev(x_next)`, where `x_next` is the real next token of the text. It asks "how much less likely does the device find the real text". Positive means the device is worse. Unlike KL, it uses the real data, not the reference's belief.
- **Effective temperature (T_eff):** the temperature at which the reference's logits best match the device's distribution: fit T to minimize mean `KL(p_dev || softmax(z_ref / T))`. Uncorrelated noise on the logits flattens the distribution, so T_eff > 1. gpt-oss bfp4 round-to-nearest experts gave T_eff 1.103; GPTQ-rounded experts gave 1.008. It turns a KL number into something a sampling user understands ("decodes as if at temperature 1.10"). The exact formula behind the gpt-oss numbers is not in published code; see `references/unpublished-helpers.md`.

## Workflow

### 1. Build the CPU reference and a teacher-forced gate

1. Pick several **independent real-text prompts** (not one long stream: its prefixes are correlated).
   gpt-oss gate v4 uses 8 prose Markdown docs x 1,024 tokens, no shared 8-gram between windows, plus the last 1,024 positions of one 8K prompt: 9 cases, 9,216 scored positions.
   Freeze the token ids in a file, so later edits to the source text never change the gate.
2. Run the HF model on CPU once per prompt and store **full-vocab logits at every position** (fp16 is enough).
   Use `attn_implementation="eager"` and `use_cache=False`. Example: `models/demos/gpt_oss/tests/perf/prefill_hf_ref.py --v4`.
3. Run the device model on the same tokens and capture logits at **every** position, not only the last one.
   gpt-oss wraps `ttnn_prefill_forward` with `get_last_token=-1` and keeps all LM-head rows (see `test_prefill_gate_v4` in `prefill_gate.py`). Restore the wrappers in a `finally` block.
4. Score each position: top-1 agreement, top-5 hit, KL(ref || dev). Compute in FP32, in chunks of ~256 positions (`_score_positions` in `prefill_gate.py`). Also fail on any NaN or Inf.
5. Add the log-prob gap and T_eff from the same logits (sketches in `references/unpublished-helpers.md`).
6. Pass/fail **against a reference run of the current tree**, not an absolute number.
   gpt-oss v4 passes iff pooled top-1 >= ref - 0.01, pooled KL <= 1.05 x ref KL, and every case's KL <= 1.25 x that case's ref KL.
   Save per-position KL vectors, so two runs can be compared paired (mean difference and z-score).
7. **Prove the gate bites.** Plant a known error (for example scale the SDPA output by 1.1) and check that it fails.

Why all positions: gpt-oss's first gate scored only the last token by PCC. Scaling one layer's MoE output by 0.97 swung that PCC from 0.97 to 0.91, so it could not judge real changes. A 96-position gate (v2) then passed an SDPA x1.1 plant. A one-prompt all-position gate (v3) moved KL from 0.175 to 0.265 under a rounding-only change. Each failure led to the next version. Start at v4's design.

For decode, teacher-force too: prefill a prompt, then call decode with the reference token at each step and record the device argmax (`tests/accuracy/test_model.py`; it asserts top-1 >= 0.83, top-5 >= 0.96 over 30 tokens). That test is small; for decision-making, extend it to store full decode logits over many positions and score them like step 4.

### 2. Localize the loss

Work from coarse to fine. Change **one** thing per run.

1. **Per-op / per-module PCC against the HF module** on real activations.
   gpt-oss: `tests/unit/test_modules.py::test_decoder` checks attention, rms_norm, router, experts, mlp and decoder against floors in `models/demos/gpt_oss/unit_test_thresholds.json` (e.g. 20b decode experts 0.92, prefill decoder 0.87).
   A module far below its neighbours is a candidate. PCC alone does not rank them: a 0.99 op feeding every token can cost more than a 0.93 op on a rare path.
2. **Per-layer:** hook each layer's output in HF and device, report relative error (`||dev - ref|| / ||ref||`) per layer. Look for a jump, not a slow drift: drift is normal accumulation, a jump is a bug or a bad dtype.
3. **Swap one component to higher precision and re-run the gate from step 1.** The gate delta is that component's cost. Typical swaps:
   - experts bfp4 -> bfp8 (gpt-oss: top-1 vs FP32 90.0% -> 96.5%, but decode 22% slower);
   - norms to FP32 accumulation (`GPT_OSS_PREFILL_NORM_FP32`);
   - residual stream to bf16 (`GPT_OSS_PREFILL_RESIDUAL_BF16`);
   - matmul fidelity LoFi -> HiFi2 -> HiFi3 / HiFi4;
   - one layer's weights from the HF checkpoint (unrounded).
   Turn each switch off one at a time from the "all fixes" state as well: some fixes only show once the larger error is gone.
4. **Check for silent fidelity drops.** ttnn drops a matmul to LoFi when you pass a program config without an explicit compute kernel config. In gpt-oss batch-32 prefill this took logits PCC to 0.994 and KL 0.100 -> 0.123. See `ttnn-precision-checklist`.
5. **Measure weight-rounding error directly**, without hardware: relative output error over calibration inputs, `sqrt(tr(D H D^T) / tr(W H W^T))` with `D = W_rounded - W` and `H = X^T X` (`tools/dense_gptq.py`). gpt-oss experts: bfp4 round-to-nearest 11.2% / 9.5% (gate|up / down), GPTQ 6.1% / 5.8%.

### 3. Rank where precision matters

Precision costs bandwidth, L1 or time. Spend it where a unit of error hurts the output most.

1. **Routing share (MoE).** The top-1 expert carries the largest weight in the mix. In gpt-oss (top-4 routing) the top-1 expert's weight is about 35% of the mix on average. Making only the top-1 expert exact removes about a third of the expert error for a quarter of the extra bytes. Measure the share on your model before you design around it (sketch: `references/unpublished-helpers.md`).
2. **Per-layer sensitivity.** For each layer alone, make it exact (or higher precision) and measure the log-prob gap on held-out text. Rank layers by gap reduction per byte or per microsecond.
3. **What gpt-oss actually did, and why it is weak evidence:**
   - the exact top-1 expert layer set was a **small hand-picked shortlist**, compared on **one 1,208-token trace**;
   - the chosen set (15, 17, 19, 20, 22, 23) gave log-prob gap 0.0317 vs 0.0330 with no exact layers: a 4% relative difference on one trace, with no error bar;
   - layers 0 and 1 were added later (main uses 0, 1, 15, 17, 19, 20, 22, 23) and their decode effect was never measured on its own.
4. **Do it properly:**
   - sweep **every** layer (one at a time, then greedy add);
   - score on **several held-out traces** (different domains, none from the calibration set), report mean and spread;
   - accept a layer only if its gain exceeds the trace-to-trace spread;
   - confirm the final set with a held-out benchmark (GPQA), not with the calibration domain.
5. **Rank by cost too.** gpt-oss options for experts, cheapest first: GPTQ rounding on the same bfp4 grid (no speed cost), exponent groups along K via transposed tiles (no speed cost; normal pack re-rounds 23.2% of values, transposed pack 0), exact top-1 expert on a few layers (bfp4 + bfp2, 6 bits per value), full bfp8 (22-23% slower decode). See `bfp-gptq-rounding` and `mxfp4-exact-on-blackhole`.

### 4. Gates that catch regressions

Keep these in CI or run them before every numerics-changing merge.

1. **Distribution gate** from step 1, against a stored reference run.
2. **Batched vs single, bit-exact.** Batch-B output for user u must match user u's batch-1 output. gpt-oss `prefill_gate_b32.py` checks 4 users at 128 / 1K / 8K: logits top-1 equal and PCC >= 0.99, KV pages read through the true page table PCC >= 0.999 and non-zero, and reports bit-exactness per pair. It ships two **plants** (swap page-table rows, swap output rows) that must make it fail. Write the plant first.
3. **Prefill vs decode on the same weights.** If prefill and decode load weights through different paths (different dtype, tile layout, rounding file), they silently diverge. Check that both read the same values: prefill a prompt of length N+1 and compare its last-position logits with prefill(N) + one decode step. gpt-oss reads the same GPTQ weights in prefill and decode on purpose (`settings.py` docstring); decode-only switches such as `GPT_OSS_DECODE_SPLIT_RANKS` are documented as decode-only.
4. **Run-to-run determinism.** Measure call-to-call variation of the clean tree first. gpt-oss: every length >= 512 is bit-exact run to run; L=128 is not (PCC 0.986-0.989), so it got its own floor. A gate threshold tighter than the clean tree's noise flakes; a looser one hides bugs.
5. **Never loosen a threshold to make a change pass.** Thresholds come from measured clean-tree noise and measured plants.

### 5. Confirm with real evals

The gate says the logits moved; only an eval says users notice. Use `accuracy-evals-release-gate` for AIME / GPQA / MMLU runs, pass lines and repeats.

1. **Check calibration-eval overlap.** gpt-oss GPTQ was calibrated on 180K tokens, mostly the model's own AIME 2025 reasoning traces. AIME is therefore not held out. GPQA and MMLU are. Lead with the held-out eval.
2. **Repeat runs.** One AIME run on 30 problems moves by several points. Report mean and spread over >= 3 runs, and the same number of runs for every column you compare.
3. **Change one thing per eval step.** If grader, token limit and numerics change together, the delta cannot be attributed. gpt-oss example:
   - the "before fixes" AIME 70.0% was one run with a **64K token limit**;
   - the same weights with the **128K** limit scored 83.3 / 76.7 / 76.7 (mean 78.9%);
   - the next step changed the grader, norms, residual, RoPE and GPTQ at once and was a mean of 8 runs, while other columns were 1 run each.
   So of the apparent 70.0 -> 84.6 (+14.6 points), 8.9 came from the token limit alone, and the rest mixes grader, run count and numerics.
4. **Record the exact tree and settings** of every eval (commit, env flags, hardware). gpt-oss "shipped" numbers first came from a release branch, not `main`; main + #67199 later measured AIME 26/30 = 86.7%, GPQA 141/198 = 71.2% (one run each, QB2 emulated on a Galaxy ring).

## Helpers that were never published

The gpt-oss work used three scripts that are not in tt-metal:
- the layer-set log-prob gap script;
- the routing-share script;
- the "doc" log-prob script (log-prob gap over documents).

`references/unpublished-helpers.md` has short **sketches** of each, plus an effective-temperature fit. They are starting points to adapt, not tested code.

## Checklist

- [ ] CPU HF reference logits stored for several independent, frozen prompts, all positions.
- [ ] Device logits captured at all positions; KL, top-1, top-5, NaN; log-prob gap; T_eff.
- [ ] Gate compared against a clean-tree reference run; a planted error fails it.
- [ ] Per-module PCC and per-layer error located the loss; one precision swap per run.
- [ ] Layer/component ranking from a full sweep on several held-out traces, with spread.
- [ ] Batched-vs-single and prefill-vs-decode gates pass; plants fail them.
- [ ] Eval confirms on a held-out benchmark, repeated, with one variable changed.

## Related skills

- `bfp-gptq-rounding`: GPTQ-round weights onto the bfp8 / bfp4 grid.
- `mxfp4-exact-on-blackhole`: exact MXFP4 as bfp4 + bfp2.
- `ttnn-precision-checklist`: known ttnn numerics traps (LoFi fallback, FP32 accumulation, residual dtype).
- `accuracy-evals-release-gate`: AIME / GPQA / MMLU through tt-inference-server with pass lines and repeats.

## Source files (tt-metal `models/demos/gpt_oss/`)

- `tests/perf/prefill_gate.py` (`--mode v4`), `tests/perf/prefill_hf_ref.py`, `tests/perf/prefill_gate_b32.py`
- `tests/accuracy/test_model.py`, `tests/unit/test_modules.py`, `unit_test_thresholds.json`
- `tools/gptq_experts.py`, `tools/expert_gptq.py`, `tools/dense_gptq.py`, `settings.py`
