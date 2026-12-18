---
name: accuracy-evals-release-gate
description: Use when you run, read or present release accuracy evals (AIME 2025, GPQA Diamond, MMLU, and similar) for an LLM served through tt-inference-server, when you decide if a model passes its accuracy gate, or when you compare accuracy between two configs, commits or precision settings. Covers the run.py eval commands, the settings that must match the reference (reasoning effort, temperature, token limit), repeats, grader choice, the pass-line math, held-out checks, provenance and a reporting table.
---

# Accuracy evals for a release gate

An accuracy number is only useful when the reader knows how it was made. Most
wrong conclusions from gpt-oss-20b came from numbers that were correct but not
comparable: a different token limit, a different grader, 1 run against 8 runs,
or a different branch. This skill makes every number comparable and traceable.

Code pointers below are from tenstorrent/tt-inference-server `main` at
`024254b3ab` (2026-12-18). Check them again if your checkout is much newer.

## Terms

- **Reference score**: the `gpu_reference_score` in the task config. It is the
  score of the same model on a GPU with the same harness. The gate uses it.
- **Published score**: the number from the model card. The report shows the
  ratio to it, but the gate does not use it when a reference score exists.
- **k/n**: k correct answers out of n problems, for example 24/30.
- **SE (standard error)**: the expected size of random variation of a score.
  For a pass/fail metric, SE = 100 * sqrt(p * (1 - p) / n) points, p = score/100.
- **Pass line**: the lowest score that passes the gate.

## Workflow

### 1. Find the task config before you run anything

All eval tasks, settings and reference scores are in
`reference_config/evals/eval_config.py`. Search for the model's HF repo id:

```bash
grep -n 'hf_model_repo="openai/gpt-oss-20b"' reference_config/evals/eval_config.py
```

For each `EvalTask`, write down:

- `task_name` (for example `aime25_openai`, `gpqa_diamond_cot_zeroshot`, `mmlu_generative`).
- `gen_kwargs`: `reasoning_effort`, `temperature`, `do_sample`, `max_gen_toks`.
- `device_overrides` for your device. These replace `gen_kwargs` for that
  device. For gpt-oss-20b on `P300X2`, `max_gen_toks` is 128K and `stop` is
  empty. Other devices use 64K.
- `score`: `gpu_reference_score`, `tolerance` (default 0.05), `result_keys`.
- `seed` (default 42) and `propagate_seed_to_gen_kwargs` (default true).

Check that the reference score is real. For gpt-oss-20b, the MMLU
`gpu_reference_score` is 80.4 with `gpu_reference_score_ref="DUMMY VALUE"`: it
is copied from the model card, not measured. Say so when you report MMLU.

### 2. Make the settings match the reference

The settings must be the same as the ones used for the reference score. If one
is different, the score is a different measurement.

| Setting | gpt-oss-20b value (AIME, GPQA) | Why it matters |
|---|---|---|
| Reasoning effort | `high` (MMLU: `low`) | Lower effort gives shorter reasoning and lower scores. |
| Temperature | 1.0, `do_sample: true` | Same as the reference. Scores vary from run to run, so you need repeats (step 4). |
| Output token limit (`max_gen_toks`) | **131072 (128K)** on P300X2 | The GPU reference used 131072. At 64K, 8 of 30 AIME and 33 of 198 GPQA answers stopped mid-reasoning and scored 0. |
| Stop strings | none (`"stop": []`) | The lm-eval stop string `Question:` cut one AIME answer inside its reasoning. |
| Server context (`max_context`) | at least prompt + 128K | `llm_module/eval_command.py` clamps `max_gen_toks` to `max_context - 1024`. A small context silently lowers the token limit. |
| Client timeout | `model_kwargs.timeout` 7200 s | A 128K answer is slow. A timeout counts as a wrong answer. |

State the token limit in every result. "AIME 70%" at 64K and "AIME 78.9%" at
128K are the same weights.

To confirm the limit that was really sent, read the effective `max_gen_toks` in
the run log under `workflow_logs/run_logs/`. Also count truncated answers in the
samples file (`workflow_logs/evals_output/.../samples_*.jsonl`): answers that
end without a final answer, or that are near the token limit. If more than one
or two answers are truncated, the limit is too low.

### 3. Launch the evals

The entry point is `run.py` at the repo root. The `evals` workflow sends the
task prompts to the server and grades the answers. The `release` workflow runs
`evals`, `benchmarks` and `spec_tests` in sequence.

```bash
# Full eval set, server started on this host from a built tt-metal.
# gpt-oss-20b on P300X2 is in the dev spec, so --dev-mode is necessary.
python3 run.py --model openai/gpt-oss-20b --tt-device p300x2 \
  --workflow evals --dev-mode --local-server --tt-metal-home "$TT_METAL_HOME"

# Same, in the release Docker image.
python3 run.py --model openai/gpt-oss-20b --tt-device p300x2 \
  --workflow evals --dev-mode --docker-server

# Only some tasks, with all samples of each.
python3 run.py ... --workflow evals --eval-tasks aime25_openai,gpqa_diamond_cot_zeroshot

# N repeats. Each run's report goes to run_NN/.
python3 run.py ... --workflow evals --eval-tasks aime25_openai --repeat-evals 8

# Full release (evals + benchmarks + spec tests).
python3 run.py --model openai/gpt-oss-20b --tt-device p300x2 --workflow release --dev-mode --local-server
```

Other flags:

- `--limit-samples-mode smoke-test|ci-nightly|ci-long|ci-commit`: a subset.
  Use it to check that the pipeline works. A subset result has status
  `PARTIAL` and cannot pass the gate.
- `--eval-shard i/N`: run shard i of N. Only
  `python -m report_module.merge_eval_shards` over all N shards gives a verdict.
- `--eval-samples '{"aime25_openai": [0, 5, 7]}'`: run specified doc ids (for
  debugging one problem).
- `--server-url`: run the client against a server that is already running.

Do not run evals on a host or chips that another person uses.

### 4. Run enough repeats and report all of them

At temperature 1.0, one run of 30 AIME problems has an SE of about 5.8 points
(p = 0.888). Two single runs of the same model can differ by 10 points or more.
One problem is 3.3 points.

- Run at least 3 repeats for AIME. Use 8 when you compare two configs.
  GPQA (198 problems, SE about 3.2) and MMLU (about 14K problems) need fewer.
- Report every run as k/n, then the mean and the spread (min to max, or SD).
  Example: "83.3, 76.7, 76.7 (25, 23, 23 of 30); mean 78.9, range 76.7 to 83.3".
- Do not compare a mean of 8 runs with a single run. Use the same number of
  runs in every column, or show the run count in every cell.
- Check that the repeats are different. The task seed (42) goes into every
  request. If the server honors the seed, all repeats return the same answers
  and the repeats are not independent. If all run_NN scores are identical
  and the answers in the samples files are identical, the seed is fixed.
- `--repeat-evals` writes `run_NN/` reports. The aggregated `summary/` in
  `workflow_module/summary_report.py` aggregates benchmark metrics only.
  Compute the eval mean and spread yourself from the run_NN reports.

### 5. Use the grader that the reference used

The grader changes the score without any change to the model.

- `aime25_openai` (added in tt-inference-server #5591) grades like OpenAI's
  `gpt_oss.evals`, the harness of the gpt-oss GPU reference: the last
  `\boxed{}` or `\framebox{}` answer, else the last integer in the answer.
  Code: `reference_config/evals/lm_eval_tasks/gpt_oss/utils.py`.
- The pinned lm-eval `aime25` counts only a `\boxed{}` answer. A correct
  answer written as `\[ 504 \]` scores 0.
- Never compare an `aime25` score with an `aime25_openai` score. When the
  grader changes between two columns, re-grade the old samples with the new
  grader, or say in the table that the grader changed.

For a new model, find which harness produced its reference score
(`gpu_reference_score_ref`) and use a grader that does the same thing.

### 6. Compute the pass line and the minimum passing count

The code is in `test_module/llm_tests/llm_eval_tests.py` (`_grade_one`),
`reference_config/evals/eval_config.py` (`accept_eval_score`) and
`workflow_module/eval_noise.py` (`noise_aware_check`). A full-set task passes
when one of the two rules passes:

1. **Ratio rule**: score / reference >= 1 - tolerance (tolerance 0.05 by default).
2. **Noise rule**: reference - score <= 1.96 * SE, with SE computed at the
   reference: SE = 100 * sqrt(p * (1 - p) / n), p = reference / 100.
   This rule applies only to pass/fail metrics (`exact_match`, `acc`,
   `pass@1`, and others in `BINOMIAL_METRICS`) when n is known.

So the pass line is `min(reference * (1 - tolerance), reference - 1.96 * SE)`.
The minimum passing count is the smallest k with 100 * k / n at or above the line.

| Task | Reference | n | SE | Ratio line | Noise line | Pass line | Minimum count |
|---|---|---|---|---|---|---|---|
| `aime25_openai` | 88.8 | 30 | 5.76 | 84.4 | 88.8 - 11.3 = 77.5 | 77.5 | **24/30** (80.0); 23/30 = 76.7 fails |
| `gpqa_diamond_cot_zeroshot` | 72.8 | 198 | 3.16 | 69.2 | 72.8 - 6.2 = 66.6 | 66.6 | **132/198** (66.7); 131/198 = 66.2 fails |

Write it as "line 77.5%, so >= 24/30". Do not write "24/30 (77.5%)": 24/30 is 80%.

The report shows which rule passed in `accuracy_rule` (`ratio`,
`within_noise` or `fail`), with `noise_se` and `noise_n`. A PASS by
`within_noise` means the score is lower than the reference but the difference
can be random. It does not mean the model matches the GPU.

Subset runs (`--limit-samples-mode`) use a different rule: `mode_reference_scores`
with an integer floor. See [references/pass-line.md](references/pass-line.md).

### 7. Compare configs fairly

To find the effect of one change (a precision setting, a fix, a commit):

- Change one thing per comparison. Keep the grader, token limit, stop strings,
  reasoning effort, temperature, seed policy, task set and run count the same.
- Use the same branch base. A number from a release branch and a number from
  `main` differ in more than the change you study.
- Use the same machine type. QuietBox 2 emulated on a Galaxy ring is not the
  same as a real QuietBox 2. Label it.
- Compare per problem when you can (paired comparison): for each problem, the
  fraction of runs that got it correct, before and after. This removes the
  problem-difficulty part of the variation.
- If the difference is smaller than about 2 SE of the difference, call it "no
  measurable change". For single AIME runs that is about 16 points.

### 8. Check that the eval is held out

An eval is held out when no data from it was used to make or tune the model
or its quantization. If calibration data, tuning prompts or threshold choices
came from an eval, that eval's score is optimistic.

- Read the calibration code and its docstrings for the data source.
- For gpt-oss-20b, the GPTQ calibration (180K tokens) was mostly the model's own
  AIME 2025 reasoning traces (`expert_gptq.py` docstring). AIME is not held out.
  GPQA and MMLU are. Lead with GPQA.
- Mark each eval "held out" or "not held out" in the report table.

### 9. Record provenance

Every number needs these fields. Without them, nobody can reproduce or compare it.

- tt-metal commit and branch (for example `main` at `d82f8e33`, or release
  branch `6ca1567b`), plus any PRs applied on top.
- tt-inference-server commit and branch; vLLM and vllm-tt-plugin versions.
- Model weights (HF repo and revision, or `--custom-weights` label) and the
  accuracy settings in effect (for gpt-oss: tt-metal `RELEASE_DEFAULTS_20B`,
  or the `GPT_OSS_*` variables you set).
- Machine: device type, host name, and real or emulated.
- Date (UTC) of each run.
- Eval settings: task name (grader), token limit, reasoning effort,
  temperature, seed policy, number of runs.
- Report file paths: `workflow_logs/reports_output/evals/...` (Markdown and
  `data/*.json`), and the samples files under `workflow_logs/evals_output/`.
  Keep the samples: re-grading needs them.

### 10. Report with the template

Use the table in [references/report-template.md](references/report-template.md).
One row per eval per config. Every cell has k/n per run, mean, spread, pass
line, verdict and provenance.

Before you present, check the slide list in
[references/gpt-oss-20b-pitfalls.md](references/gpt-oss-20b-pitfalls.md).

## Related skills

- `bfp-gptq-rounding`
- `mxfp4-exact-on-blackhole`
- `model-accuracy-triage`
- `ttnn-precision-checklist`
