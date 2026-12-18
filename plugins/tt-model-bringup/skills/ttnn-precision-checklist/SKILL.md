---
name: ttnn-precision-checklist
description: Use when porting a model to ttnn on Tenstorrent hardware, writing or tuning a matmul / norm / custom kernel, adding a program config, changing dtypes or L1 layout, or when outputs differ between runs, batch sizes, or builds. A checklist of known numerics traps (math fidelity, LoFi defaults, K blocking, FP32 accumulation, bfp packing, L1 alignment and layout, races) with symptom, cause, detection, fix and evidence from the gpt-oss-20b work.
---

# ttnn precision checklist

A list of numerics traps found while porting and speeding up gpt-oss-20b on Blackhole (QuietBox 2, a 1x4 mesh).
Each trap has five parts: **Symptom**, **Cause**, **Detect**, **Fix**, **Evidence**.
Paths starting `models/demos/gpt_oss/` are in tt-metal `main` (checked at 395ea1c4, 2026-12-18).
Paths starting `ttnn/` or `tech_reports/` are ttnn sources at the same commit.
"Internal note" means a lab note from the gpt-oss work, not code on `main`.

Terms used below:
- **SrcA / SrcB**: the two operand registers of the matrix engine (FPU).
- **DST**: the destination register where the FPU accumulates.
- **bfp8 / bfp4 (bfloat8_b / bfloat4_b)**: block floating point. 16 values share one exponent.
- **PCC**: Pearson correlation against a reference. **KL**: KL divergence of the token distribution against a CPU reference.
- **Bit-exact**: `torch.equal` on the output bytes.

## How to use this checklist

1. Before you add a program config, a new op, or a new resident L1 buffer, read traps 1-3 and 9.
2. Before you change a dtype (residual, partial sums, weights), read traps 4-8.
3. When outputs differ run to run, or between batch 1 and batch N, read traps 9-11.
4. Before you adopt any change, build the gate in trap 12.
5. Precision policy used on gpt-oss: a change that is not bit-exact is OK if it does not lower precision (summation
   order, wider K block). LoFi, bf8 inputs and approximate exp/rsqrt need explicit approval. Grep every new config
   or launcher for `LoFi`, `approx`, `bfloat8_b`, `exp_approx` before you adopt it (trap 13).

Details of the ttnn defaults (source excerpts) are in [references/ttnn-defaults.md](references/ttnn-defaults.md).
Gate recipes are in [references/bit-exact-gates.md](references/bit-exact-gates.md).

---

## 1. Math fidelity: what each level keeps

- **Symptom**: a multiply-heavy op (matmul, norm scale, RoPE) has a small, biased error. The error does not go away with fp32 output.
- **Cause**: the multiplier is 5 bits (SrcA) x 7 bits (SrcB), each including the hidden bit. Fidelity is the number of passes:
  - LoFi: SrcA hidden + 4 MSBs x SrcB hidden + 6 MSBs. One pass.
  - HiFi2: adds SrcA's next 4 bits x SrcB 6 MSBs. SrcA is then full bf16; SrcB still keeps only 6 of 7 mantissa bits.
  - HiFi3: adds SrcA 4 MSBs x SrcB's low bits. SrcB is full for the high part of SrcA.
  - HiFi4: adds the low x low term. Full bf16 x bf16.
  - Cost: LoFi 1x, HiFi2 2x, HiFi3 3x, HiFi4 4x the math time.
  - Dropped bits are truncated toward zero, so the error is biased, not random.
- **Detect**: compare the op against torch in fp32 with inputs that use all 7 bf16 mantissa bits. A bias toward smaller magnitudes points at truncation.
- **Fix**: set `math_fidelity` in an explicit `compute_kernel_config`. Use HiFi3 or HiFi4 where one operand is a scale factor applied to many values (norm rsqrt, gamma).
- **Evidence**:
  - `tech_reports/matrix_engine/matrix_engine.md` ("Math Fidelity"; written for Wormhole, the gpt-oss code applies it to Blackhole).
  - `models/demos/gpt_oss/tt/fused_decode/boundary.py:47`: at HiFi2 "the SrcB operand of each multiply keeps hidden + 6 mantissa bits"; the rsqrt factor, gamma and one side of the squares are truncated. Release settings use `GPT_OSS_BOUNDARY_FIDELITY=HiFi3`.

## 2. ttnn.matmul drops to LoFi when you pass a program config

- **Symptom**: you add a tuned `program_config` for speed and accuracy drops. Outputs no longer match the call without the config.
- **Cause**: `create_matmul_attributes` picks the default fidelity as HiFi2 only when there is no program config, no user core grid, and not both inputs bfp8/bfp4. Otherwise the default is LoFi. A `compute_kernel_config` you pass overrides it.
  - Other defaults there: `fp32_dest_acc_en` only when the output dtype is FLOAT32; `packer_l1_acc` on otherwise; `math_approx_mode` off.
  - bf8 x bf8 (or bfp4) inputs get LoFi even without a program config.
- **Detect**: grep each `ttnn.matmul` / `ttnn.linear` call that has `program_config=` or `core_grid=` and no `compute_kernel_config=`. Compare its output against the same call without the config.
- **Fix**: always pass `compute_kernel_config` with a program config. To keep the no-config numerics, copy them: `math_fidelity=HiFi2, math_approx_mode=False, fp32_dest_acc_en=False, packer_l1_acc=True`.
- **Evidence**:
  - Verified in source: `ttnn/cpp/ttnn/operations/matmul/device/matmul_device_operation.cpp:3828-3885` (`increase_fidelity = !has_program_config && !has_user_grid && !are_inputs_low_precision_df`).
  - `models/demos/gpt_oss/tt/attention/config.py:39` (`PREFILL_PROJ_BF16_COMPUTE`), `tt/topk.py:396` ("an explicit program config would otherwise default to LoFi").
  - Batch-32 prefill with a 2D config and no compute config: logits PCC 0.994, KL 0.100 -> 0.123 (`accuracy-fixes-and-skills.md` item 10; number not re-measured here).
  - Note `tt/attention/weights.py:272`: the streamed o_proj runs LoFi on purpose, to match what the tensor path ran. Matching a LoFi path is not the same as choosing it.

## 3. The auto matmul config changes K blocking with M and with free L1

- **Symptom**: batch-N prefill gives each user slightly different logits than that user's batch-1 prefill. Or the same call gives different bits after an unrelated buffer is allocated.
- **Cause**: without a program config, ttnn builds one from the shape (`per_core_M` from M) and the free L1 (`get_max_l1_space`). It shrinks blocks, and on some paths `in0_block_w` (the K block), until the circular buffers fit. A different K block sums K in a different order (each block is accumulated in DST, blocks are summed through the packer), so the result bits change.
- **Detect**: run `[B*S, K] x [K, N]` and each `[S, K] x [K, N]` slice; `torch.equal` the rows. Repeat after allocating a dummy L1 buffer.
- **Fix**: pass a fixed program config whose `in0_block_w` does not depend on M or on free L1 (and a compute config, trap 2). Assert it in a unit test.
- **Evidence**:
  - `ttnn/cpp/ttnn/operations/matmul/device/config/matmul_program_config.cpp` (`get_per_core_factor`, `get_multi_dim_per_core_factor`: block sizes fitted to `max_l1_space`).
  - `models/demos/gpt_oss/tt/attention/config.py:55`: "the ttnn default picks in0_block_w from M"; fixed `in0_block_w` makes batched prefill exact per user.
  - `tests/unit/test_prefill_proj_config.py:80` asserts "The K block does not depend on M".
  - `tt/dflash/batched.py:427`: the auto config "changed with whatever else was in L1 (DFlash lanes in lockstep); a fixed config keeps every call's result independent of the L1 state".
  - `tt/topk.py:223`: batched router linear with `in0_block_w` = all of K: 0 of 131072 logits differ from batch 1.

## 4. RMSNorm without FP32 accumulation

- **Symptom**: normed activations are a few percent too large, in every layer. PCC can still look high.
- **Cause**: `ttnn.rms_norm` without a compute config sums the squares in a bf16 DST and uses approximate math. The variance is underestimated, so 1/rms is too large.
- **Detect**: per layer, compare the norm output magnitude (mean |y| or the ratio to the reference), not only PCC.
- **Fix**: `WormholeComputeKernelConfig(math_fidelity=HiFi4, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False)`.
- **Evidence**: `models/demos/gpt_oss/tt/rms_norm.py:12-20` ("normed output ~4-5% too large, measured per layer against the reference"); switch `GPT_OSS_PREFILL_NORM_FP32=1` in `settings.py:50`. No end-to-end effect was isolated for this fix alone.

## 5. Residual stream and partial sums in bfp8

- **Symptom**: error grows with depth; accuracy is worse on long contexts. Removing a bf8 cast fixes more than its bit count suggests.
- **Cause**: bfp8 shares one exponent per 16 values. Two cases hurt:
  - A residual with a few large-magnitude channels: the small channels in the same 16-group lose their mantissa.
  - Tensor-parallel partial sums that largely cancel: rounding each partial before the reduce keeps the rounding error of the large partials in a small result.
- **Detect**: swap one tensor to bf16 at a time and run the KL / top-1 gate. Look at per-channel magnitude of the residual for outlier channels.
- **Fix**: keep the residual adds and the cross-device closing sum in bf16. Keep bf8 only where values in a group have similar size.
- **Evidence**:
  - `models/demos/gpt_oss/tt/layer.py:19-26, 405-409` (`GPT_OSS_PREFILL_RESIDUAL_BF16`): "a bf8 residual shares one exponent per 16 channels across gpt-oss's large-magnitude channels". The sequence-parallel path still adds in bf8 in place (`layer.py:323`).
  - `tt/experts/prefill_routed.py:483-487`: closing sum in bf8 vs bf16: v4 KL 0.1050 vs 0.0741; 8K window 1.24x vs 0.60x of the reference.

## 6. RoPE / copy operands loaded through a LoFi matmul

- **Symptom**: rotated Q/K differ from the reference by about one bf16 ulp, always toward zero.
- **Cause**: a kernel moved y, cos and sin into DST with a LoFi `custom_mm` (multiply by identity). LoFi keeps hidden + 6 mantissa bits of the SrcB operand, so each value loses its last bf16 bit.
- **Detect**: feed values with the last mantissa bit set and check for exact round trip.
- **Fix**: copy the operands into DST exactly (unpack + `copy_tile`), and keep matmul only where a real product is needed.
- **Evidence**: `models/demos/gpt_oss/tt/fused_decode/config.py:282-288` and `tt/fused_decode/kernels/stream_qkv_rope_compute.cpp:13-16` (`GPT_OSS_QKV_ROPE_EXACT=2`).

## 7. Split accumulators folded through SrcB (TF32)

- **Symptom**: a kernel that keeps two FP32 accumulators (for example alternate K faces) is less accurate than its FP32 DST suggests.
- **Cause**: `custom_mm`'s own finalize moves one accumulator through SrcB before the add. SrcB holds TF32 (about a 10-bit mantissa), so half the sum is rounded.
- **Detect**: compare the kernel against an fp32 torch matmul on the same bfp values; the error is larger than expected for FP32 accumulation.
- **Fix**: leave the accumulators apart and add them in FP32 on the SFPU (vector unit).
- **Evidence**: `models/demos/gpt_oss/tt/fused_decode/kernels/stream_matmul_compute.cpp:14-19` (`W_FP32_FOLD`), `tt/fused_decode/stream.py:543-549` (`GPT_OSS_DECODE_SPLIT_NATIVE_FOLD=1`). Internal note (`dflash-accuracy-compat`): porting the same fold into the DFlash verify kernels gave no measurable change there.

## 8. bfp packing re-rounds when the exponent-group axis differs

- **Symptom**: weights rounded offline (GPTQ, MXFP4) lose accuracy after `ttnn.from_torch(..., dtype=bfloat4_b)`, even though they were "already on the grid".
- **Cause**: a normal tile packs each 16-value bfp group along the output dimension (one row, 16 columns). Weights rounded with groups along the input dimension K (like MXFP4 blocks) do not share an exponent per row group, so the pack rounds them again.
- **Detect**: pack, unpack, `torch.equal` with the input. Count the changed fraction.
- **Fix**: store tiles transposed within themselves, `ttnn.Tile((32, 32), transpose_tile=True)`. Then each bfp group runs along K, and matmul transposes the tiles back when it unpacks.
- **Evidence**:
  - `models/demos/gpt_oss/tests/unit/test_dense_moe_transposed_tiles_device.py:36-45` (transposed pack exact; normal pack changes more than 5%).
  - `tools/expert_gptq.py:9-14`, `tt/experts/prefill_routed.py:136-142`.
  - Normal pack re-rounds 23.2% of values, transposed 0; op PCC 0.99978 vs 0.9909 (`accuracy-fixes-and-skills.md` item 2).
  - See skills `bfp-gptq-rounding` and `mxfp4-exact-on-blackhole`.

## 9. Output depends on the L1 address (resident L1 layout)

- **Symptom**: adding or removing a persistent L1 buffer elsewhere changes greedy text, with no change to any arithmetic. "Bit-identical" A/Bs disagree between builds.
- **Cause**: an op sizes its program to the L1 below the lowest resident buffer (`l1_end`). Less room gives a narrower K block, so a different summation order (trap 3). On gpt-oss the routed-MoE prefill op picked the widest `in0_block_w` that fit and kept bf16 partials across K blocks.
- **Detect**:
  - Log the lowest resident L1 address in both arms; compare before trusting an identity check.
  - Shift L1 on purpose (a 0/8/16/32/64 KB pad buffer) on one request, and find the first op whose output changes.
- **Fix**: pin the op's L1 budget (a fixed `l1_end`), or make the result independent of block width (FP32 partials across K blocks). Make identity checks compare arms at equal L1 layout.
- **Evidence**:
  - Internal note (`l1-address-dependent-text`, 2026-12-10): a 64 KB pad gave 0/16 identical greedy prompts; 4000-token prefill logits PCC 0.993; tap features 0.9999 -> 0.989 by depth; pinning `l1_end` made them bit-identical.
  - `models/demos/gpt_oss/tests/unit/test_routed_ffn_custom_op.py:321-323` ("a lower l1_end narrows the plan"), `:510-513` (reduced `l1_end` path PCC 0.99985, not bit-exact); `tt/experts/prefill_routed.py:495`.
  - Internal note (`b1-dead-prefill-floor`): moving resident buffers changed T=0 text; the op's error vs the HF float reference was equal in both layouts, so it was accepted as a numerics change.

## 10. DRAM -> L1 reads into L1 offsets that are 32 mod 64 (Blackhole)

- **Symptom**: a list read from DRAM comes back with every other entry missing. Greedy output can look fine; sampled (T=1) output goes wrong.
- **Cause**: NoC reads from DRAM into an L1 destination at an offset of 32 mod 64 bytes were silently dropped (seen on Blackhole with a 96-byte staging stride).
- **Detect**: in a unit test, read a known pattern at the kernel's real strides and compare every entry. Suspect this first when odd-indexed cores or entries are missing.
- **Fix**: align every L1 destination of a DRAM read to 64 bytes; pad DRAM source pages to 64 B or more (128 B used in the fix).
- **Evidence**: internal note (`dram-l1-align-64`, 2026-12-15, fused 3-user verify kernel): every odd core's top-K candidates were lost until staging moved to 64 B strides. Not on `main` and not checked against hardware docs.

## 11. Races vs determinism

- **Symptom**: outputs change between runs, or a few outputs in a batch are garbage.
- **Cause**: either a real race (a reader starts before its producer writes) or a deterministic change you did not expect (summation order, L1 layout, host timing that changes batch composition).
- **Detect**:
  - Run the same input several times in one process and across processes. A deterministic change is bit-identical on every repeat; a race is not.
  - Do not judge from a run that overlapped other activity on the host (a neighbor boot or reset).
  - Stress a new kernel for thousands of calls before any A/B; a check plus two runs proves nothing about races.
  - Check structure of many outputs (e.g. a regex on the chat format) under multi-user load; replay bad spots through a reference path.
  - Unit tests must use fresh inputs per call, or a stale buffer can pass.
- **Fix**: for races, fix the producer/consumer start (per-user start offsets, semaphores). Every core in a program's core set must have work for every kernel. For deterministic changes, judge by speed and an accuracy eval, not single-prompt text.
- **Evidence**:
  - `models/demos/gpt_oss/tests/perf/prefill_gate.py:37-40`: lengths >= 512 are bit-exact run to run; L=128 is not (call-to-call PCC 0.986-0.989, top-1 stable), so it gets its own floor.
  - Internal note (`b2-rowattn-bug`): fused 2-user round wrote 3-9 of 32 bad outputs; the attention reader took its early-read start from user 0 for all rows; prefill replay gave the right token at 55/55 bad spots.
  - Internal note (`arrn-race`): suspected race was deterministic; repeat benches were bit-identical; the first "non-deterministic" run overlapped a neighbor boot; text change came from FP32 sum order plus a 72 KB L1 shift. Test needed fresh inputs per call.
  - Internal note (`fusion-experiments-1213`): a new reader hung about 1 in 1-2K calls after passing a check and two timed runs; a 3000-call stress is now required.
  - Internal notes (`devlook-ab-1214`, `lane-op-profile-1213`): greedy text can vary with host timing under load (admission order), and some benches are not deterministic; use them for timing only.

## 12. Build bit-exact gates before you optimize

- **Symptom**: an optimization "looks fine" on PCC but changes text; or a gate passes a plainly broken build.
- **Cause**: PCC thresholds hide one-ulp drift that compounds over layers; gates that never fail on purpose may test nothing.
- **Detect / Fix** (recipes in [references/bit-exact-gates.md](references/bit-exact-gates.md)):
  - Batched vs single: each user's rows of the batch-N call must equal that user's batch-1 call (`torch.equal` on logits and KV pages).
  - Plant a fault (swap page-table rows, swap output rows) and confirm the gate fails ("bite check").
  - Repeat a call with unchanged addresses and require identical bits (program-cache reuse).
  - For a speed change that should be exact, require identical greedy text on a prompt set, at equal L1 layout (trap 9).
  - For changes that are not exact, use a KL / top-1 gate against a CPU reference, and an accuracy eval.
- **Evidence**:
  - `models/demos/gpt_oss/tests/perf/prefill_gate_b32.py:1-27` (batch-32 vs batch-1, `--plant pt_swap|out_swap`).
  - `tests/unit/test_batched_prefill.py:6-8`: KV PCC >= 0.999 "which one-ulp CCL differences at layer 0 already fail by layer 23".
  - `tests/unit/test_combine_custom_op.py:16` (repeat with unchanged addresses, bit for bit); `tests/unit/test_router_fast_topk_device.py:9`.
  - `tests/perf/prefill_gate.py --mode v4` (KL / top-1 over 9,216 positions vs CPU HF).

## 13. Precision-lowering settings creep in through configs

- **Symptom**: headline numbers improve, then cannot be reproduced under the precision rules.
- **Cause**: an env file or launcher sets LoFi (or approx exp, bf8 inputs) for speed, and later runs inherit it.
- **Detect**: grep every config and launcher for `LoFi`, `approx`, `BF8`, `bfloat8_b` before you adopt numbers from it.
- **Fix**: keep a separate "allowed precision" config; reject results from runs that used lowered precision.
- **Evidence**: internal note (`lofi-prefill-in-config`, 2026-12-10): a config set prefill SDPA to LoFi for -9% prefill; all headline runs from it were invalid. FP32 DST for prefill SDPA did not fix the issue being chased and cut throughput 3x.

---

## Related skills

- `bfp-gptq-rounding`: rounding weights onto the bfp8 / bfp4 grid, group axis, transposed tiles (trap 8).
- `mxfp4-exact-on-blackhole`: exact MXFP4 as bfp4 + bfp2 with an FP32 fold (traps 7, 8).
- `model-accuracy-triage`: KL / top-1 gate vs CPU reference, per-op PCC, finding the lossy layer.
- `accuracy-evals-release-gate`: AIME / GPQA / MMLU runs, pass lines, repeated seeds.
