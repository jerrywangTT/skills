# gpt-oss-20b: what went wrong in the accuracy slides

These are real mistakes from the gpt-oss-20b accuracy work on QuietBox 2
(P300X2). Each one has a rule. Check your slides against this list before you
present.

| # | What the slide said | What was wrong | Rule |
|---|---|---|---|
| 1 | "Before fixes: AIME 70.0%" | One run at a 64K token limit. The same weights at 128K scored 83.3, 76.7, 76.7 (mean 78.9) over 3 runs. At 64K, 8 of 30 answers ran out of tokens. | State the token limit. Use the reference's limit (131072). |
| 2 | "GPTQ fixes: 84.6%" | Mean of 8 runs. The other columns were 1 run each. | Same run count in every column, or show the count. |
| 3 | Same step as 2 | The step also changed the AIME grader (to GPU-style), the norms, the residual and RoPE, not only GPTQ rounding. | One change per step, or list every change. Same grader in every column. |
| 4 | "All fixes (shipped): 86.7% / 70.2%" | From the release branch (`6ca1567b`, Nov 3 CI run), not `main`. | Say the branch and commit. "Shipped" means what is on main now. |
| 5 | (better "shipped" numbers) | main + #67199, Dec 14-15: AIME 26/30 = 86.7%, GPQA 141/198 = 71.2%. One run each, on QB2 **emulated on a Galaxy ring**, not a real QB2. | Label the machine: real or emulated. |
| 6 | "Done on 6 of the 24 layers" | main uses 8 (layers 0 and 1 added in #67199). The decode effect of the 2 extra layers was never measured alone. | Describe what main does now. Mark unmeasured parts. |
| 7 | "MMLU passed at every step" | MMLU ran at 4 of the 7 steps, and not for the bfp8 column. | Write "not run" in empty cells. |
| 8 | AIME as the headline | AIME is not held out: GPTQ calibration (180K tokens) was mostly the model's own AIME 2025 reasoning traces. | Mark held-out status. Lead with a held-out eval (GPQA). |
| 9 | "AIME >= 24/30 (77.5%)" | The numbers are consistent, but 24/30 is 80%, so it reads as wrong. | "Line 77.5%, so >= 24/30." |

## Numbers for reference

- GPU reference: AIME 88.8, GPQA 72.8 (tt-inference-server issue #1323).
  Published (model card): AIME 91.7, GPQA 71.5, MMLU 80.4.
- tt-inference-server #5591 result on tt-metal main `d82f8e33`, P300X2, one run
  each: AIME 24/30 = 80.0 (0.90 of reference, PASS by the noise rule),
  GPQA 141/198 = 71.2 (0.98, PASS by the ratio rule).
- Pass lines: AIME 88.8 - 11.3 = 77.5, so >= 24/30. GPQA 72.8 - 6.2 = 66.6,
  so >= 132/198. The 11.3 and 6.2 are 1.96 * SE from
  `workflow_module/eval_noise.py`. See [pass-line.md](pass-line.md).

## Other traps seen in the same work

- The pinned lm-eval `aime25` grader reads only `\boxed{}`. gpt-oss often writes
  the final integer in display math. Use `aime25_openai`.
- The lm-eval `aime25` stop string `Question:` cut a reasoning trace. The
  P300X2 override sends `"stop": []`.
- `run_vllm_api_server.py` defaults the device op timeout to 5 s (since
  2026-12-01). Long prefills need `TT_METAL_OPERATION_TIMEOUT_SECONDS: "300.0"`
  in the model spec, or requests fail. A failed request scores as wrong; the
  report marks the task incomplete.
- `max_gen_toks` is clamped to `max_context - 1024`. A server started with a
  smaller context gives a lower token limit without an error.
