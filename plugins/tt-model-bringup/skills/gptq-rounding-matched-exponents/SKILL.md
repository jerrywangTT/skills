---
name: gptq-rounding-matched-exponents
description: "Get accuracy for free (same bytes, same speed) when a model's weights are stored in Tenstorrent block-float formats (bfloat8_b / bfloat4_b): (1) make the device's shared-exponent groups run along the same axis as the checkpoint's own quantization groups, using transposed tiles, so no weight is re-rounded; (2) GPTQ-round the weights offline onto the exact grid the device will hold, so rounding errors cancel in each layer's output instead of adding up. Use when a TT model loses accuracy from bfp4 / bfp8 weight conversion, when bringing up a pre-quantized checkpoint (MXFP4, per-channel or per-group int4/fp4), or when bfp8 is too slow and bfp4 too inaccurate."
---

# Free accuracy: matched exponent groups + GPTQ rounding

Both tricks keep the weight dtype, the byte count and the kernel the same.
Only the stored values change, so decode speed does not change.
Example, gpt-oss-20b on QuietBox 2 (a 4-chip Tenstorrent Blackhole workstation):
- GPTQ alone, with the older output-grouped tool, took the bfloat4_b experts from 90.0% to 94.1% **top-1 agreement** with the FP32 model (the share of positions where both pick the same most-likely token). bfloat8_b experts reach 96.5% but decode 22–23% slower.
- Matching the exponent groups took the expert matmul **PCC** (Pearson correlation of the device output with the torch output; 1.0 = identical) from 0.9909 to 0.99978.
- The released version combines both. No end-to-end top-1 number was recorded for that combination.

Do trick 1 first. It is cheap, and trick 2 must round onto the grid that trick 1 picks.

## Background you need

**Block float (bfp).** `bfloat8_b` and `bfloat4_b` store 16 values with one shared 8-bit exponent.
Each value keeps a sign and an integer magnitude: 7 bits in bfp8, 3 bits in bfp4.
So every value in a group is a multiple of the same step, and the step is set by the largest value in the group.

Example, bfp4: a group whose largest value is 6.0 has exponent `e = floor(log2 6) = 2` and step `2^(e-2) = 1.0`.
Its values can only be 0, 1, 2, ... 7 (times the sign).
A value of 0.5 in that group becomes 0; 1.5 becomes 2.

**K and N.** A linear layer computes `y = x W`, with W stored on device as `[K, N]` = `[input, output]`.

**Which 16 values share an exponent** depends on the tile layout:

| Tile layout | One exponent group is | ttnn call |
|---|---|---|
| Normal tile (default) | 16 consecutive **output columns** (N) of one input row | `ttnn.as_tensor(w, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT)` |
| Transposed tile | 16 consecutive **input rows** (K) of one output column | add `tile=ttnn.Tile((32, 32), transpose_tile=True)` |

`ttnn.matmul` accepts transposed-tile weights and transposes them back while unpacking. Custom kernels may not: check each kernel that reads the weight.

## Trick 1: match the exponent groups to the checkpoint's groups

### Why it matters

Most low-bit checkpoints already share a scale across a group of weights, and that group usually runs along K (the input dimension).
- **MXFP4** (gpt-oss): one power-of-2 scale per 32 consecutive K values of one output column.
- **Per-group int4 / fp4** (GPTQ-int4, AWQ-style): one scale per 32–128 K values of one output column.

If the device groups along N instead (normal tiles), one exponent group mixes 16 columns with 16 different checkpoint scales.
The exponent follows the largest column, so the small-scale columns lose their low bits.

If the device groups along K (transposed tiles), each 16-value group sits inside one checkpoint group and has one scale.
The values keep the spacing they had in the checkpoint, so far fewer of them round.

This does not make MXFP4 exact in bfp4. MXFP4 values are a 4-bit code (sign plus magnitudes {0, 0.5, 1, 1.5, 2, 3, 4, 6}) times the block scale. When a 16-value group holds a 4 or a 6, the bfp4 step is 1, so codes 0.5 and 1.5 still round. Trick 2 makes that rounding cheap. For exact MXFP4, see the selective-precision-moe skill (bfp4 + bfp2 split).

**gpt-oss-20b measurement:** bfp4 expert values rounded onto the K-grouped grid were re-rounded **23.2%** of the time when packed with normal tiles, and **0%** with transposed tiles. Expert matmul PCC went from 0.9909 to 0.99978. (From the gpt-oss work notes; the 0% vs more-than-5% property is asserted in a test on main.)

### How to do it

1. **Find the checkpoint's group axis and size.** Read the quantization config or the tensor shapes.
   - MXFP4 in HF gpt-oss: `*_blocks` (packed 4-bit codes) and `*_scales` (one byte per 32 values along the input dim).
   - Per-group int: `group_size` in the quant config; scales of shape `[N, K / group_size]` mean groups along K.
2. **Check the device grouping can fit inside it.** The device group is 16 values. It must not straddle a checkpoint group boundary:
   - checkpoint group size must be a multiple of 16 (32, 64, 128 all work);
   - every tensor-parallel shard along K must start at a multiple of 16 (32 is safer);
   - padding along K must be zeros.
3. **Store the weight with transposed tiles.** First get the weight as an FP32 `[K, N]` tensor `w_kn`. For MXFP4: decode each 4-bit code to its magnitude and sign, multiply by `2^scale` of its 32-value block, and transpose HF's `[N, K]` storage if needed. FP32 holds every MXFP4 value exactly.
   ```python
   w_tt = ttnn.as_tensor(w_kn, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT,
                         tile=ttnn.Tile((32, 32), transpose_tile=True), device=mesh)
   ```
4. **Check every op that reads it.** Run the real matmul / kernel with the real program config against torch on the same values. Expect PCC above 0.999 for bfp4 experts. A custom kernel that does not support transposed tiles gives garbage, not a small error. To check a custom kernel, look for transpose handling in its unpack path: gpt-oss had to add a `W_TRANSPOSED` compile define to its stream kernels. If you are unsure, run this test: it fails loudly.
5. **Prove the values survive the pack** (host only, no device needed):
   ```python
   rt = ttnn.to_torch(ttnn.from_torch(w_kn, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT,
                                      tile=ttnn.Tile((32, 32), transpose_tile=True)))
   changed = (rt != w_kn).float().mean()
   ```
   For values already on the K-grouped grid (after trick 2), `changed` must be 0. As a negative control, the normal-tile pack of the same tensor should change many values (gpt-oss test asserts more than 5%).

gpt-oss code: `tests/unit/test_dense_moe_transposed_tiles_device.py` does steps 4 and 5; `tt/experts/weights.py` passes the transposed tile when loading experts.

If the checkpoint is bf16 with no groups (a plain fine-tune), there is no checkpoint grouping to match. Pick the axis that gives the lower GPTQ output error in trick 2 (try both).

## Trick 2: GPTQ-round onto the device grid

### Why it matters

Plain conversion (`ttnn.from_torch`) rounds each weight to its nearest grid point, one weight at a time ("round to nearest", RTN).
The errors are independent, so they add up in the layer output.

GPTQ rounds the weights one input row at a time. After each row it nudges the rows not yet rounded to cancel the error just made, using how the real inputs correlate.
The result is still on the same grid, so the device stores it unchanged. Only which grid point each weight lands on is different.

**gpt-oss-20b measurement (bfp4 experts, 180K calibration tokens):** expert output error 11.2% → 6.1% (gate/up) and 9.5% → 5.8% (down); top-1 agreement with FP32 90.0% → 94.1%.

### The algorithm

For one weight `W` (`[K, N]`) and its real inputs `X` (`[tokens, K]`):

1. `H = Xᵀ X` (`[K, K]`). Add damping: `H += 0.01 * mean(diag H) * I`.
2. Inputs that never fire (`diag H == 0`): set their rows of `W` to 0, set their `H` diagonal to 1.
3. `Hinv = cholesky(H⁻¹, upper=True)`, in float64.
4. For each input row `i` in order:
   - `q = round_onto_grid(W[i])`
   - `err = (W[i] - q) / Hinv[i, i]`
   - for every later row `j > i`: `W[j] -= Hinv[i, j] * err`
5. Do step 4 in batches of 128 rows: inside a batch update row by row, then update all later rows once with a matmul. For K-grouped rounding the batch size must be a multiple of 16, so a group never straddles two batches.

**The grouping from trick 1 changes the loop.** It must round onto the grid the device will hold:
- **N-grouped (normal tiles):** a 16-value group lies inside one row, so rows can go in any order. Use "act order": sort rows by `diag(H)` descending, round, then scatter back. Round each row in groups of 16 columns.
- **K-grouped (transposed tiles):** a group spans rows `k .. k+15` of one column and all 16 share one step. Walk rows in natural order. At each group's first row (`k % 16 == 0`), fix each column's step from the group's current, already error-corrected values. Then round the next 16 rows with that step. Do not use act order: it would mix rows of different groups.

"Act order" is the GPTQ term for processing rows in order of decreasing input energy `diag(H)`, so the most important rows are rounded first, while many later rows remain to absorb their error.

**Choosing the step per group.** Compute the normal step from the group max (`2^(e-2)` for bfp4, `2^(e-6)` for bfp8). Also try the next finer step (`2^(e-3)` / `2^(e-7)`), which clips the max to 7 (or 127) steps. Keep the step with the smaller squared error. The device accepts the finer step: the clipped max has exponent `e-1`, so the device derives that same step itself.

### How to do it

1. **Write down the exact `[K, N]` layout the device sees** for each weight: column permutations (gpt-oss permutes the q/k head dimension from HF order into Meta's rotary order on load, so it rounds q/k in that order), columns the device splits apart (gpt-oss gate/up are interleaved in the checkpoint but stored as two ranges), padding and shard edges. GPTQ must form the same 16-value groups as the device, or the device re-rounds and the gain is lost.
2. **Collect calibration inputs.** Run the original model (HF, CPU, bf16) on real text and hook each target layer's input with `register_forward_pre_hook`. Accumulate `Xᵀ X` per input (weights that read the same input share one `H`; q/k/v do).
   - **MoE experts:** keep each layer's MoE inputs and routed expert ids. Per expert, `H_gate_up` uses only the tokens routed to it. `H_down` uses `act(X_e W_gate_up + b)` computed with the original weights. An expert with no routed tokens gets `H = I` (plain rounding), otherwise step 2 of the algorithm zeroes it.
   - **Size:** count tokens **per expert**: per-expert tokens ≈ total tokens × experts per token / number of experts (gpt-oss: × 4 / 32). gpt-oss-20b: ~500 per expert overfit (worse than RTN on held-out text); ~10K per expert generalized; the release used 180,224 tokens total.
   - **Keep a held-out set,** and do not calibrate on a benchmark you will report.
3. **Round** with the loop matching your grouping. Store results in bfloat16.
4. **Check offline, every weight:**
   - on the device grid: `rtn_onto_grid(q) == q` exactly, on the right axis;
   - exact in bfloat16: `q.bfloat16().float() == q`;
   - output error on **held-out** inputs, GPTQ vs RTN: `sqrt(tr(Dᵀ H D) / tr(Wᵀ H W))` with `D = q - w` (`[K, N]`), using the held-out `H`. GPTQ must win. If not, add calibration tokens.
5. **Load the rounded values** in place of the checkpoint before `ttnn.as_tensor`, with the same tile layout as trick 1. Then run trick 1's step 5 on them: 0 values may change.
6. **Name caches by weight source.** Put a hash of the rounded-weight source in every ttnn cache file name, or a stale cache keeps serving the old values.
7. **Measure.** Accuracy gate (KL and top-1 vs the CPU reference on held-out text, then real evals) and the same perf test as before. Speed must not change; if it does, the dtype or layout changed.

### gpt-oss tools to copy

All under tt-metal `models/demos/gpt_oss/tools/`:
- `expert_gptq.py`: K-grouped bfp4 expert GPTQ (`gptq_input_groups`, `_block_steps`, `expert_hessians`, `check`). This built the released experts.
- `dense_gptq.py`: N-grouped bfp8 dense GPTQ (`gptq_n`, act order) for q/k/v/o, router and LM head.
- `gptq_experts.py`: calibration `collect` (MoE inputs + routed ids) and the older N-grouped bfp4 expert tool.

Replace the gpt-oss-specific parts: the HF model id, the MXFP4 decode, gpt-oss's clamped SwiGLU activation constants (`ALPHA = 1.702`, `LIMIT = 7.0`; use your model's own activation for the down-projection inputs), the hook names, and the output file layout. Keep the grid functions, the GPTQ loops and the checks.
Run with 8 threads: at 16 the per-row ops mostly synchronize. gpt-oss experts take about 2.5 min per layer.

## Pitfalls

- **Rounding on one axis, packing on the other.** The device re-rounds everything; the gain vanishes. Trick 1 step 5 catches it.
- **Too few tokens per expert.** GPTQ overfits and loses to plain rounding on held-out text.
- **Calibrating on the eval.** gpt-oss-20b was calibrated mostly on its own AIME 2025 traces, so AIME is not a held-out eval for it; GPQA and MMLU are.
- **bfp8 gains are small.** gpt-oss bfp8 dense GPTQ moved top-1 86.39% → 86.74% but made one KL metric slightly worse. Measure before shipping.

More detail: `references/grid-and-gptq.md` (grid math and code pointers), `references/gpt-oss-example.md` (what gpt-oss rounds, how it loads, all measurements).
