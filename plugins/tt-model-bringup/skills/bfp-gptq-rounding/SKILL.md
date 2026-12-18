---
name: bfp-gptq-rounding
description: GPTQ-round a model's linear layers or MoE expert weights onto the Tenstorrent block-float grids (bfloat8_b / bfloat4_b) offline, so the device holds the same bytes at the same speed but the layer outputs are closer to the reference. Covers the bfp grid, the exponent-group axis (normal vs transposed tiles), calibration, the on-grid check, loading, pinned publishing and cache naming. Use when a TT model loses accuracy from bfloat4_b / bfloat8_b weight conversion, when bfp8 is too slow and bfp4 too inaccurate, when porting MXFP4 or other low-bit checkpoints, or when adapting the gpt-oss-20b GPTQ tools to a new model.
---

# GPTQ rounding onto bfp grids

The device already stores weights in a block-float format (bfp).
Converting a checkpoint rounds every value to the nearest grid point, one value at a time.
GPTQ picks other grid points so that the rounding errors cancel in the layer's output.
The result is still on the same grid. The device conversion keeps it unchanged.
So the model runs the same bytes at the same speed, with better accuracy.

This skill generalizes the gpt-oss-20b work on tt-metal `main`.
Paths below are relative to the tt-metal root.

| File | Role |
|---|---|
| `models/demos/gpt_oss/tools/gptq_experts.py` | Calibration `collect` (MoE inputs + routed experts). Output-grouped bf4 expert rounding (reference only, not in the release). |
| `models/demos/gpt_oss/tools/expert_gptq.py` | K-grouped bf4 expert rounding (`round`) and `check`. Builds the released experts. |
| `models/demos/gpt_oss/tools/dense_gptq.py` | bf8 dense rounding (q/k/v/o, router, LM head): `collect`, `round`, `check`. Act order, Meta-order q/k. |
| `models/demos/gpt_oss/tt/weight_source.py` | Pinned `hf://owner/repo@<40-hex>/path` weights, SHA256SUMS check, `dense_rounded_tag()` cache tag. |
| `models/demos/gpt_oss/settings.py` | Release switches: `GPT_OSS_DENSE_ROUNDED_DECODE`, `GPT_OSS_DECODE_SPLIT_ROUND_DIR`, `GPT_OSS_PREFILL_GPTQ`. |

Read `references/grid-and-gptq.md` for the math and code pointers.
Read `references/gpt-oss-example.md` for how gpt-oss loads the weights and what it gained.

## Terms

- **bfp (block float):** `bfloat8_b` / `bfloat4_b`. 16 values share one 8-bit exponent. Each value keeps a sign and a magnitude (7 bits for bf8, 3 bits for bf4).
- **Block / exponent group:** the 16 values that share one exponent.
- **K / N:** the input and output dimensions of a linear layer. The device holds weights as `[K, N]` (`[in, out]`).
- **RTN:** round-to-nearest. What a plain `ttnn.from_torch` / `ttnn.as_tensor` conversion does.
- **Hessian H:** `X^T X` over the layer's real inputs X (`[tokens, K]`). It tells GPTQ which input rows matter and how they correlate.
- **Act order:** walk the input rows from the largest `diag(H)` (input energy) down.
- **Transposed tile:** `ttnn.Tile((32, 32), transpose_tile=True)`. Each 32x32 tile is stored transposed within itself, so a block runs along K instead of N.

## The grid in one paragraph

Take one block of 16 values. Let `e = floor(log2(max |v|))`.
- bf4: step `2^(e-2)`, magnitudes 0..7 steps.
- bf8: step `2^(e-6)`, magnitudes 0..127 steps.

The largest value can clip (7 steps reach only 1.75 x 2^e).
**Finer-step option:** a block may instead use the next finer step (`2^(e-3)` for bf4, `2^(e-7)` for bf8). The max then clips to 7 (or 127) steps. That stored max has exponent `e-1`, so the device derives the finer step itself. The tools take the finer step when it gives a smaller squared error over the block (`bfp4_best`, `bfp8_best`, `_block_steps`).

## Why the group axis matters

- **Normal tiles** group 16 consecutive **output columns** of one input row.
- **Transposed tiles** group 16 consecutive **input rows** of one output column.
- **MXFP4** checkpoints have one scale per 32 input values of each output column. A K-grouped bf4 block (16 rows, k a multiple of 16) sits inside one MXFP4 block. An N-grouped block mixes 16 columns with 16 different MXFP4 scales.
- You must round onto the grid the device will actually hold. Values that are on the K-grouped grid are **not** on the N-grouped grid. A normal (non-transposed) pack re-rounds them. In the gpt-oss-20b expert weights this re-rounded 23.2% of the values; a transposed pack changed 0 (measured in the gpt-oss work; the property is asserted in `models/demos/gpt_oss/tests/unit/test_dense_moe_transposed_tiles_device.py`).
- The axis also sets the GPTQ row order (see workflow step 5).

## Workflow for a new model

1. **Confirm it is free.** Find the dtype and tile layout each target weight already uses on device.
   GPTQ is free only if both stay the same.
   Switching to transposed tiles is free only if every op that reads the weight accepts them.
   `ttnn.matmul` does; gpt-oss custom kernels were made to (`models/demos/gpt_oss/tt/experts/weights.py` `DenseDecodeExpertWeights` docstring).
   Check your own custom kernels before you choose K-grouping.

2. **Measure the baseline.** Record the model accuracy gate and RTN error per layer before any change.
   Use the model-accuracy-triage skill for the gate (KL / top-1 vs a CPU reference).
   GPTQ is worth it where RTN error is large: bf4 everywhere, and bf8 where outputs are sensitive (attention, router, LM head in gpt-oss).

3. **Map the host tensor to the device layout.** Write down, per weight, the exact `[K, N]` order the device sees:
   - output permutations (gpt-oss q/k are rounded in Meta order: `convert_hf_qkv_to_meta_format`, `tools/dense_gptq.py` `Dense.get`);
   - columns that the device splits apart (gpt-oss gate/up are interleaved in the checkpoint but held in separate column ranges, so `gptq_experts.py round_layer` rounds them as two matrices);
   - padding and TP shards (blocks must not straddle a shard or a pad boundary).
   A block that GPTQ forms differently from the device is re-rounded at load and the gain is lost.

4. **Collect calibration data.**
   - Run the HF reference on CPU in bf16 over real text. Hook each target layer's input (`register_forward_pre_hook`).
   - Dense layers: accumulate `X^T X` per input (`tools/dense_gptq.py collect`). One Hessian serves every weight that reads the same input (q/k/v share one).
   - MoE experts: store each layer's MoE inputs and routed expert ids (`tools/gptq_experts.py collect`), then build per-expert Hessians from the tokens routed to each expert. The down-projection Hessian uses the activation `A = act(X @ W_gate_up + b)` computed with the **checkpoint** weights (`expert_gptq.py expert_hessians`).
   - **Size:** in gpt-oss-20b, ~500 tokens per expert overfit (worse than RTN on held-out tokens); 82K tokens in total (~10K per expert) generalized; the release used 180,224 tokens (`gptq_experts.py`, `expert_gptq.py` docstrings). Count tokens **per expert**, not in total.
   - **Hold out data.** Collect a separate held-out file for step 6.
   - **Eval overlap:** do not calibrate on the benchmark you report. gpt-oss-20b was calibrated mostly on its own AIME 2025 reasoning traces, so AIME is not held out there; GPQA and MMLU are.
   - Cost: ~70 s per 4096 tokens on CPU for gpt-oss-20b. Storing raw MoE inputs takes T x H x 2 bytes per layer; plan disk.

5. **Round.** Copy the matching tool and replace the model-specific parts (see "Adapting the tools").
   - **N-grouped (normal tiles), bf8 or bf4:** act order. Each block lies in one row, so rows can be walked in any order. Template: `dense_gptq.py gptq_n` (bf8), `gptq_experts.py gptq` (bf4).
   - **K-grouped (transposed tiles):** natural row order. A block spans 16 rows; act order would mix rows of different blocks. Fix each column's step at the block's first row, from the error-updated values. Template: `expert_gptq.py gptq_input_groups`.
   - Defaults that worked: `damp=0.01` (times mean `diag(H)`), lazy batch `block=128`.
   - Inputs with `diag(H) = 0` are zeroed. An expert with no calibration tokens must get an identity Hessian, so it rounds to nearest instead of to zero (`expert_hessians`).
   - Use `THREADS=8`. At 16 threads the per-row ops spend most time synchronizing. gpt-oss experts: ~2.5 min per layer at 8 threads.
   - Store results in bfloat16, checkpoint channel order unless the loader expects otherwise. Keep biases from the checkpoint.

6. **Check offline.** For every weight:
   - on the device grid: `torch.equal(rtn_on_device_grid(q), q)` (`k_grouped_rne` or `bfp8_rne` on the right axis);
   - exact in bfloat16: `torch.equal(q.bfloat16().float(), q)`;
   - output error vs the reference on **held-out** inputs, next to RTN onto the same grid (`expert_gptq.py check --calib held_out.pt`).
   `dense_gptq.py round` prints output error over the calibration Hessian only. For a held-out number, collect a held-out Hessian and call `_output_error` with it.
   GPTQ output error must beat RTN on held-out data. If it does not, add calibration tokens.

7. **Load the rounded weights.** Replace the checkpoint values before `ttnn.as_tensor`.
   - Gate it behind a setting (gpt-oss: `GPT_OSS_DENSE_ROUNDED_DECODE` in `utils/lazy_state_dict.py`; `GPT_OSS_DECODE_SPLIT_ROUND_DIR` in `tt/experts/weights.py` and `tt/experts/prefill_routed.py`).
   - K-grouped weights: pass `tile=ttnn.Tile((32, 32), transpose_tile=True)` to `ttnn.as_tensor` / `ttnn.from_torch`.
   - Apply only to the checkpoint they were rounded from. gpt-oss refuses them for other checkpoints, fine-tunes, random or dummy weights (`settings.py release_defaults_on`).
   - Prefill and decode should read the same rounded values (gpt-oss does).

8. **Name caches by source.** ttnn weight caches outlive the run. Put a hash of the weight source (as given, including the pinned revision) in every cache file name built from it: `weight_source.dense_rounded_tag()` (`_drnd<sha1[:10]>`), `_g<hash>` for decode streams, `_gptq_tt_<hash>` in `fused_decode/config.py dense_moe_weight_tag`. Record the settings in the weight-cache marker (`tt/model_config.py`, `*_SETTING_VARS`). Otherwise a stale cache silently serves the old values.

9. **Verify the device keeps the values exactly.**
   - Host round trip: `ttnn.to_torch(ttnn.from_torch(q, dtype=..., layout=ttnn.TILE_LAYOUT, tile=...))` must equal `q` bit for bit.
   - Negative control: the other tile layout must change many values (the gpt-oss test asserts > 5%).
   - Op check: the real matmul / kernel with the real program config against torch on the stored values (gpt-oss: PCC >= 0.999, `test_dense_moe_transposed_tiles_device.py`).
   - Read back a loaded device tensor once and compare it to the file.

10. **Measure.** Run the accuracy gate from step 2 and the same perf test as before.
    Speed must be unchanged. If it is not, the dtype or layout changed.
    Report held-out evals first.

11. **Publish pinned weights.** Upload to a Hugging Face repo with a `SHA256SUMS` file (`<hex>  <path in repo>` per line, e.g. `sha256sum` output) and a README that names the calibration text.
    Reference them as `hf://<owner>/<repo>@<40-hex commit>/<path>`. `weight_source.resolve` rejects branches and tags, checks every file against `SHA256SUMS`, and works offline with `HF_HUB_OFFLINE=1`.
    Copy `weight_source.py` for the new model, or move it to shared code.

## Adapting the tools

The gpt-oss tools are gpt-oss-specific in these places. Replace each one:

- `_snapshot()` and the Hub id `openai/gpt-oss-20b`.
- `Checkpoint.mxfp4` and `LUT`: the MXFP4 decode. A bf16 checkpoint just loads the tensor.
- `swiglu`, `ALPHA = 1.702`, `LIMIT = 7.0`: gpt-oss's clamped SwiGLU. Use your model's activation for the down Hessian.
- `layer.mlp` / `layer.mlp.router` hooks and `out[2]` as the routed indices: HF gpt-oss module names and router output.
- `Dense.names()` and `LINEARS`: which weights share which Hessian.
- `convert_hf_qkv_to_meta_format`: only if your loader permutes q/k.
- Output file layout (`layer_<L>.pt` keys, one dense `.pt`): match your loader.

Keep unchanged: the grid functions, the GPTQ loops, the dead-input and empty-expert handling, the on-grid and bf16 checks.

## Expected gains (gpt-oss-20b, QuietBox 2; an example, not a promise)

- bf4 experts, output-grouped GPTQ (`gptq_experts.py` docstring, 180K tokens): expert output error 11.2% / 9.5% -> 6.1% / 5.8% (gate|up / down); top-1 vs FP32 90.0% -> 94.1%; effective temperature 1.10 -> 1.008. bf8 experts reach 96.5% top-1 but decode 22% slower.
- K-grouped bf4 vs N-grouped: op PCC 0.99978 vs 0.9909 (gpt-oss work notes; not in code on main).
- bf8 dense GPTQ, prefill gate: top-1 86.39% -> 86.74%, 8K-window KL 0.278 -> 0.257, but 9,216-position v4 KL 0.0985 -> 0.1001 (slightly worse). bf8 gains are small; measure.
- Speed: unchanged in all cases.

See `references/gpt-oss-example.md` for sources and caveats.

## Pitfalls

- Rounding on the wrong axis or column order: the device re-rounds and the gain disappears. Step 9 catches it.
- Too few tokens per expert: GPTQ overfits and is worse than RTN on held-out data.
- Calibrating on the eval set: the eval no longer measures generalization.
- Unpinned weight source (a branch): caches named by the source then hold other weights.
- An expert with no calibration tokens and a zero Hessian: rounds to zero unless given an identity Hessian.
- Mixing the bf16-exact check with the on-grid check: both are needed.

## Related skills

- **mxfp4-exact-on-blackhole:** hold MXFP4 checkpoints exactly (bfp4 + bfp2 split) where rounding is not good enough.
- **model-accuracy-triage:** find which layers lose accuracy, KL / top-1 gates, calibration-eval overlap.
- **ttnn-precision-checklist:** other numerics traps (math fidelity, FP32 accumulation, LoFi fallbacks) to fix before or with GPTQ.
- **accuracy-evals-release-gate:** run AIME / GPQA / MMLU with pass lines and repeated runs to confirm the gain end to end.
