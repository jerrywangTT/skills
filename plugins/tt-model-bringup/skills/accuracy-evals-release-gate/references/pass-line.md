# Pass line: the formula in the code, and how to compute it

Source: tenstorrent/tt-inference-server `main` at `024254b3ab` (2026-12-18).

## Where the verdict is made

| Step | File | Function |
|---|---|---|
| Pick the reference (full set or subset) | `reference_config/evals/eval_config.py` | `resolve_eval_reference` |
| Ratio rule (full set), integer floor rule (subset) | `reference_config/evals/eval_config.py` | `accept_eval_score` |
| Noise rule on top of the ratio rule | `workflow_module/eval_noise.py` | `noise_aware_check`, `binomial_noise_n` |
| Writes the eval block of the report | `test_module/llm_tests/llm_eval_tests.py` | `_grade_one` |
| Turns blocks into the release verdict | `report_module/acceptance_criteria.py` | `_check_evals` |

## Full-set run (no `--limit-samples-mode`)

```
ratio_pass  = score / reference >= 1 - tolerance            # tolerance default 0.05
SE          = 100 * sqrt(p * (1 - p) / n),  p = reference / 100
noise_pass  = reference - score <= 1.96 * SE                # only for pass/fail metrics with known n
PASS        = ratio_pass or noise_pass
```

- `reference` is `gpu_reference_score`. If it is missing, the ratio rule uses
  `published_score`. If both are missing, the check is NA.
- 1.96 (`NOISE_Z`) is fixed. It is not fitted to scores.
- The SE uses the reference's sampling error only, not the run's. That makes the
  bar stricter than a two-sample test.
- The noise rule applies only when the unit is percent and every result key is
  in `BINOMIAL_METRICS` (`acc`, `acc_norm`, `exact_match`,
  `prompt_level_strict_acc`, `prompt_level_loose_acc`, `pass_at_1`, `pass@1`).
  `exact_match,flexible-extract` counts, because only the part before the comma
  is checked.

Pass line = `min(reference * (1 - tolerance), reference - 1.96 * SE)`.

## Subset run (`--limit-samples-mode`, `--ci-mode`)

- If the task has a `mode_reference_scores` entry for that mode, the check is
  `round(score/100 * n) >= max(floor(n * ref/100 * (1 - tol)), min_correct)`.
- A subset run gets status `PARTIAL`. `_check_evals` never passes a PARTIAL
  block. Subsets check the pipeline; they do not give a release verdict.

## Compute it

```python
import math

def pass_line(reference, n, tolerance=0.05, z=1.96):
    p = reference / 100
    se = 100 * math.sqrt(p * (1 - p) / n)
    line = min(reference * (1 - tolerance), reference - z * se)
    # smallest k that passes (use the same tests as the code, not the rounded line)
    k = next(k for k in range(n + 1)
             if (100 * k / n) / reference >= 1 - tolerance
             or reference - 100 * k / n <= z * se)
    return se, line, k

print(pass_line(88.8, 30))   # (5.76, 77.5, 24)  AIME 2025, gpt-oss-20b
print(pass_line(72.8, 198))  # (3.16, 66.6, 132) GPQA Diamond, gpt-oss-20b
```

## Worked values for gpt-oss-20b

| Task | Reference | n | SE | 1.96 * SE | Ratio line | Noise line | Min pass | Highest fail |
|---|---|---|---|---|---|---|---|---|
| aime25_openai | 88.8 | 30 | 5.76 | 11.3 | 84.4 (26/30) | 77.5 | 24/30 = 80.0 | 23/30 = 76.7 |
| gpqa_diamond_cot_zeroshot | 72.8 | 198 | 3.16 | 6.2 | 69.2 (137/198) | 66.6 | 132/198 = 66.7 | 131/198 = 66.2 |

For AIME and GPQA the noise rule sets the line, because 1.96 * SE is larger
than 5% of the reference. For MMLU (about 14K questions) the ratio rule sets it.

## How to say it

- Good: "Pass line 77.5% (88.8 - 1.96 * 5.76), so >= 24/30."
- Bad: "AIME >= 24/30 (77.5%)". 24/30 is 80%, so the reader thinks the math is wrong.
- Say which rule passed. "PASS (within noise)" and "PASS (ratio 0.98)" tell
  different stories.

## Variation of a mean of runs

At temperature 1.0 the same problems give different answers per run. The SE of
a mean of R runs is at most SE_single / sqrt(R) for this sampling part. The
problem set itself is fixed, so this does not make AIME represent all math
problems better. It only makes the comparison between two configs on these 30
problems more precise.
