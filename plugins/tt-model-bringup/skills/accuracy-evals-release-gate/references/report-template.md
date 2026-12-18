# Reporting template

Copy this. Fill every cell. Write "not run" instead of leaving a cell empty.

## Provenance block (one per config)

| Field | Value |
|---|---|
| Config label | e.g. `main + #67199` |
| tt-metal | branch, commit (8+ chars), PRs on top |
| tt-inference-server | branch, commit |
| vLLM / vllm-tt-plugin | versions or commits |
| Weights | HF repo + revision, or custom-weights label |
| Accuracy settings | e.g. `RELEASE_DEFAULTS_20B` from tt-metal `models/demos/gpt_oss/settings.py`, or the env vars set |
| Machine | device type (e.g. P300X2), host, **real or emulated** (e.g. "QB2 emulated on a Galaxy TP4 ring") |
| Launch | full `run.py` command line |
| Dates (UTC) | one per run |
| Report files | `workflow_logs/reports_output/evals/...md`, `.../data/*.json`, samples `workflow_logs/evals_output/...` |

## Eval settings block

| Eval | Task name (grader) | Token limit | Stop strings | Reasoning effort | Temperature | Seed policy | Held out? |
|---|---|---|---|---|---|---|---|
| AIME 2025 | `aime25_openai` (last `\boxed{}`, else last integer) | 131072 | none | high | 1.0 | task seed 42 sent / not sent | no (GPTQ calibration used AIME traces) |
| GPQA Diamond | `gpqa_diamond_cot_zeroshot` | 131072 | none | high | 1.0 | ... | yes |
| MMLU | `mmlu_generative` | 65536 | `</s>` | low | 1.0 | ... | yes |

## Results table

| Eval | Config | Runs (k/n each) | Mean | Spread (min to max) | Reference | Pass line (min count) | Verdict (rule) |
|---|---|---|---|---|---|---|---|
| AIME 2025 | main + #67199 | 26/30 | 86.7 | 1 run | 88.8 GPU | 77.5 (>= 24/30) | PASS (ratio 0.98) |
| GPQA Diamond | main + #67199 | 141/198 | 71.2 | 1 run | 72.8 GPU | 66.6 (>= 132/198) | PASS (ratio 0.98) |
| MMLU | main + #67199 | not run | | | 80.4 (not measured) | | |

Rules for the table:

- Every column uses the same number of runs, or the "Runs" cell shows the count.
- If the grader, token limit or branch differs between rows, add a column for
  it, or split the table. Do not put such rows side by side without a label.
- Put the held-out eval first (for gpt-oss-20b: GPQA).
- Give the verdict with the rule from the report's `accuracy_rule` field:
  `ratio` or `within_noise`.

## Change table (for "before / after" slides)

| Step | What changed (one thing) | Grader | Token limit | Runs | AIME mean (range) | GPQA | MMLU | Branch | Machine |
|---|---|---|---|---|---|---|---|---|---|

If a step changed more than one thing, list all of them in "What changed".
