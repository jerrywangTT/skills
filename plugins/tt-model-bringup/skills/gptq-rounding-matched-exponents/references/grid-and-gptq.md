# The bfp grid and GPTQ, with code pointers

All code paths are on tt-metal `main` under `models/demos/gpt_oss/tools/`.

## 1. The grid

A bfp block is 16 values with one shared exponent.

| dtype | magnitude bits | largest magnitude (steps) | RTN step | finer step |
|---|---|---|---|---|
| bfloat4_b | 3 | 7 | `2^(e-2)` | `2^(e-3)` |
| bfloat8_b | 7 | 127 | `2^(e-6)` | `2^(e-7)` |

`e = floor(log2(max |v| over the block))`. Each value is `sign * k * step`, `0 <= k <= MAG`.

RTN onto the grid (what the ttnn conversion does, round half to even per the tool docstrings):
- N-grouped bf4: `gptq_experts.py bfp4_rne` (blocks along the last axis).
- N-grouped bf8: `dense_gptq.py bfp8_rne`.
- K-grouped bf4: `expert_gptq.py k_grouped_rne` (blocks of 16 rows along K).

Finer-step choice per block:
- `gptq_experts.py bfp4_best`, `dense_gptq.py bfp8_best`: compare the squared error of both steps, keep the smaller.
- `expert_gptq.py _block_steps`: the same, along K, returning one step per column per block.

Why the device accepts the finer step: with step `2^(e-3)` the largest stored value is at most `7 * 2^(e-3) < 2^e`. Its exponent is `e-1`, so the device's own rule (`2^((e-1)-2)`) gives the same step.

An all-zero block stays zero. The functions guard it with `torch.where(m > 0, ...)`.

### Generalizing the functions

The bf4 and bf8 functions differ only in `MAG` (7 / 127) and the exponent offset (2 / 6). A K-grouped bf8 variant is `k_grouped_rne` with `MAG = 127` and offset 6. That variant is not on main and was not run here. Test it with the host round trip in SKILL.md (trick 1, step 5) before you use it.

## 2. Which layout groups which axis

The device holds a linear weight as `[K, N]` in 32x32 tiles. Each tile has four 16x16 faces.
- Normal tile: one exponent per 16 consecutive values of a face row = 16 output columns of one input row.
- Transposed tile (`ttnn.Tile((32, 32), transpose_tile=True)`): the tile is stored transposed, so a block = 16 consecutive input rows of one output column. `ttnn.matmul` and the gpt-oss expert ops transpose it back as they unpack (`tt/experts/weights.py` `DenseDecodeExpertWeights`, `tt/experts/prefill_routed.py` comment above `PREFILL_GPTQ_ENV`).

## 3. GPTQ in brief

Goal: choose grid values Q for W (`[K, N]`) that minimize `||X Q - X W||^2` over real inputs X.

1. `H = X^T X` (`[K, K]`). Add `damp * mean(diag H) * I` (`damp = 0.01`).
2. Inputs with `diag(H) = 0` never fire: set their rows of W to 0 and their diagonal to 1.
3. `Hinv` = upper Cholesky factor of `H^-1` (computed in float64).
4. Walk the input rows `i` in order:
   - round row i onto the grid: `q = round(W[i])`;
   - `err = (W[i] - q) / Hinv[i, i]`;
   - update the rows not yet rounded: `W[j] -= Hinv[i, j] * err` for `j > i`.
5. Do step 4 in lazy batches of 128 rows: update inside the batch row by row, then the rest of W once per batch with a matmul.

Columns are independent given H. `dense_gptq.py gptq_n` processes N in chunks of 16384 to bound memory (the gpt-oss LM head is 2880 x 201088). Chunks must be multiples of 16 for N-grouped blocks.

### Row order

- **N-grouped:** a block lies inside one row. Any row order is valid. Use act order (sort rows by `diag(H)` descending, round, then scatter back). See `gptq_experts.py gptq`, `dense_gptq.py gptq_n`.
- **K-grouped:** a block spans rows `k .. k+15` of one column, and all 16 share a step. Walk in natural order. At each block's first row, fix the step from the block's current, error-updated values (`_block_steps`), then round each of the 16 rows with that step. See `expert_gptq.py gptq_input_groups`. Act order would put rows of different blocks next to each other.

### MoE experts

Per expert e:
- `H_gate_up = X_e^T X_e`, `X_e` = MoE inputs of tokens routed to e (any of the top-k slots).
- `H_down = A_e^T A_e`, `A_e = act(X_e @ W_gate_up[e] + b[e])` with the checkpoint weights.
- No routed tokens: identity Hessians (RTN). Otherwise step 2 above would zero the expert.

See `expert_gptq.py expert_hessians` and `round_layer`.

## 4. Checks inside the tools

- On the target grid after rounding: `round_layer` / `round_all` raise if `rtn(q) != q`.
- Exact in bfloat16 (the storage format): raise if `q.bfloat16().float() != q`.
- Output error vs reference:
  - experts: `expert_gptq.py check` runs the expert MLP on calibration inputs (pass a held-out file) for GPTQ and RTN.
  - dense: `dense_gptq.py _output_error(q, w, H) = sqrt(tr(D H D^T) / tr(W H W^T))`, D = q - w. It avoids forming `[N, N]`.

## 5. Calibration size (gpt-oss-20b, from the tool docstrings)

| Tokens | Per expert (32 experts, top-4) | Result |
|---|---|---|
| ~4K (derived) | ~500 | overfits: worse than RTN on held-out tokens |
| 82K | ~10K | generalizes |
| 180,224 | ~22K (derived) | the published weights |

"Derived" = computed here from tokens x 4 / 32; the docstrings state only the per-expert or total figure.

Collection: ~70 s per 4096-token chunk on CPU (HF reference, bf16). Different calibration text gives different, equally valid bytes.
