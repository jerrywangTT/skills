---
name: mxfp4-exact-on-blackhole
description: Hold MXFP4 checkpoint weights (gpt-oss style E2M1 + per-32 power-of-2 scale) exactly on Tenstorrent Blackhole with a bfloat4_b + bfloat2_b split instead of lossy bfloat4_b or slower bfloat8_b, and apply the exactness selectively (for example only each token's top-1 routed expert on chosen layers). Use when bringing up an MXFP4 model (gpt-oss-20b, gpt-oss-120b, other MXFP4 MoE checkpoints) on Blackhole, when bfp4 experts lose accuracy and bfp8 experts are too slow, when choosing which layers or expert ranks get exact weights, or when reading or changing models/demos/gpt_oss/tt/fused_decode/mxfp4_split.py and the GPT_OSS_DECODE_SPLIT_* switches.
---

# MXFP4 weights, exact, on Blackhole

This skill shows how to hold MXFP4 weights bit-exactly in Blackhole block-float formats.
The method stores each weight as the sum of a bfloat4_b part and a bfloat2_b part.
It also shows how to spend the extra bytes only where accuracy needs them.

The reference code is tt-metal `models/demos/gpt_oss/tt/fused_decode/mxfp4_split.py` (gpt-oss-20b, on main since #66334).
Details that only apply to gpt-oss are marked **[gpt-oss]**.
The gpt-oss-20b code map and measurements are in `references/gpt-oss-20b.md`.
`references/verify_split.py` checks the math with no torch and no device.

## Terms

- **MXFP4**: OCP microscaling FP4. Each value is sign x E2M1 magnitude x 2^s.
  E2M1 magnitudes are {0, 0.5, 1, 1.5, 2, 3, 4, 6}.
  One power-of-2 scale 2^s (E8M0) is shared by 32 consecutive **input (K)** values of one output column.
  So the scale changes every 32 rows down a column. It is not one scale per column.
- **BFP (block float), Tenstorrent**: 16 values (one row of a 16x16 tile face) share one 8-bit exponent E.
  E is the largest FP32 exponent in the group. Each value keeps a sign and an integer magnitude q.
  - bfloat8_b: 7 magnitude bits, value = q x 2^(E-133).
  - bfloat4_b: 3 magnitude bits, value = q x 2^(E-129), q in 0..7.
  - bfloat2_b: 1 magnitude bit, value = q x 2^(E-127), q in 0..1.
- **K grouping**: a normal ttnn tile groups 16 values along a row, that is along N (output).
  Those 16 values come from 16 different MXFP4 scale blocks.
  A **transposed tile** (`ttnn.Tile(transpose_tile=True)`, or the stream packer's `stored_tiles`) groups 16 values along K.
  Then every BFP group lies inside one 32-value MXFP4 block and has one scale.
- **Exact rank k**: only the token's top-k routed experts (ranked by router weight) read the exact parts.
  The other routed experts read a cheaper bfloat4_b rounding.

## Why bfloat4_b fails and bfloat8_b works

Take one MXFP4 block whose largest code is 4 or 6 (the common case).
In bfloat4_b the step is then 1 (in units of 2^s).
Codes 0.5 and 1.5 are not multiples of 1, so the device rounds them (0.5 -> 0, 1.5 -> 2, round-half-even).
All the other codes survive.
If the group runs along N (normal tiles), different scales share one exponent and even more values round.
**[gpt-oss]** The normal pack re-rounds 23.2% of expert values. The transposed pack changes 0. Op PCC 0.9909 -> 0.99978.

bfloat8_b has a step of 1/16 when the group's largest code is 6. Every code is a multiple of 0.5, so all codes are exact along K.
Along N, bfloat8_b is exact only if the scales in one group differ by at most 2^3 (verify_split.py check 4).

## The split

Work per 16-value K group. Let m = the largest |v| in the group.
Let u = 2^(floor(log2 m) - 3). Then every v / u is a code c in {0, 1, 2, 3, 4, 6, 8, 12} (signed).

```
big   = 8u * sign(v)  if |c| >= 8, else 0      -> magnitudes {0, 8}u: bfloat2_b-exact
small = v - big                                -> magnitudes {0, 1, 2, 3, 4, 6}u: bfloat4_b-exact
v     = small + big
```

In MXFP4 units, for a block whose largest code is 4 or 6 (u = 0.5):

| code | 0 | 0.5 | 1 | 1.5 | 2 | 3 | 4 | 6 |
|---|---|---|---|---|---|---|---|---|
| small (bfp4) | 0 | 0.5 | 1 | 1.5 | 2 | 3 | 0 | 2 |
| big (bfp2) | 0 | 0 | 0 | 0 | 0 | 0 | 4 | 4 |
| plain bfp4 | 0 | **0** | 1 | **2** | 2 | 3 | 4 | 6 |

- The small part lies on the bfp4 grid of step 0.5 over 0..3.5. The big part is 0 or 4.
- Negative codes are the mirror: the sign goes into both parts (for example -6 = -2 + -4).
- Each part gets its own shared exponent.
  The packer computes it from that part's own values, so a group whose big part is all 0 is fine (exponent byte 0).
- A block whose largest code is 3 or less gets a smaller u. Its codes scale up into the same {0..12} set.
  Then "big" is 8u, which is less than 4 in MXFP4 units. The split stays exact.

**Verified** (`python3 references/verify_split.py`, 2026-12-18):
all 16 signed codes split exactly with group max 6 and 4.
All 490 (value, group max, scale) pairs pass. Every 16-value group is covered, because each element's exactness depends only on itself and the group max.
2,000 random groups pass.
Plain bfp4 loses exactly the codes 0.5 and 1.5 when the group max is 4 or 6.
bfp8 holds every code along K.
The torch unit test `models/demos/gpt_oss/tests/unit/test_mxfp4_split.py` checks the same split on the real packer.

## Memory and bandwidth

The byte layout is from `mxfp4_split.py` (tt_metal `blockfloat_common.cpp`): 64 exponent bytes per tile (one per 16-value face row), then the packed sign|magnitude codes.

| Format | Mantissa+sign bits / value | Bytes / 16 values | Bytes / 32x32 tile |
|---|---|---|---|
| bfloat4_b | 4 | 9 | 576 |
| bfloat2_b | 2 | 5 | 320 |
| split (bfp4 + bfp2) | 6 | 14 | 896 |
| bfloat8_b | 8 | 17 | 1088 |

- Split vs bfp8: 14 vs 17 bytes, about 18% less. (The "25% less" figure counts magnitude bits only.)
- Split vs bfp4: 14 vs 9 bytes, 56% more, but exact.
- Selective exactness stores **both** an exact and a rounded copy on those layers: 9 + 5 + 9 = 23 bytes / 16 values in DRAM.
  A token reads 14 bytes for an exact expert and 9 for the others.
- Layers with no exact rank store only the rounded part (9 bytes, `GPT_OSS_DECODE_SPLIT_ROUND_ONLY=1`).
- Each output column also carries one bfloat4_b bias tile (two bias terms per column).
  **Biases are not exact**: each bias is stored as two bfp4 terms (`bias_tiles_t`), the value and its residual.
- **[gpt-oss]** One exact expert of 4 on a layer reads (14 + 3 x 9) / 4 = 10.25 bytes per 16 values: +14% expert bytes on that layer.

## How the kernel combines the parts

- A compressed `custom_mm` reads tiles of mixed formats from one stream. Per-tile metadata gives each tile's format (zero, bfp2, bfp4, bfp8).
- Per output column it runs two calls into the **same DST tile**: all bfp4 tiles first, then all bfp2 tiles.
  Do not interleave formats: each bfp2 <-> other switch costs an unpacker reconfig and a stall per tile.
- DST accumulates in FP32 (`fp32_dest_acc_en=True`), so small + big add without loss.
- Weights are stored transposed (`stored[n][k] = W[k][n]`). custom_mm transposes on unpack.
- **FP32 fold (`GPT_OSS_DECODE_SPLIT_NATIVE_FOLD=1`)** is a different fix, for the plain bfp4 (rounded-only) streams.
  That custom_mm uses split accumulation: two FP32 partial sums per output row, from alternate K faces.
  Its built-in finalize moves one partial sum through SrcB before the add.
  SrcB holds TF32 (about 10 mantissa bits), so that step drops bits.
  The fold skips the finalize and adds the two partial sums in FP32 on the SFPU (`fold_rows` in `stream_matmul_compute.cpp`, `stream_gate_up_compute.cpp`).
  Use the same fix in any kernel that accumulates in split DST rows and wants full FP32.
- "Exact" means the weight values the unpacker delivers. Matmul fidelity on the activation (the kernels run LoFi) is a separate question. See ttnn-precision-checklist.

## Selective exactness

Exact weights everywhere cost the most bytes. Spend them where the output depends most on the weights.

1. **By expert rank.** Router weight is concentrated on the top-1 expert.
   **[gpt-oss-20b]** Mean router weight share by rank, over 4,000 tokens x 24 layers: top-1 ~35%, then 27%, 21%, 17%.
   So the top-1 expert carries about a third of the expert output for a quarter of the expert reads.
   `GPT_OSS_DECODE_SPLIT_RANKS=k` (or one k per layer) makes the top-k experts exact. k counts 0..4 (the routed experts per token).
2. **By layer.** Compare the log-prob of the FP32 reference's tokens under TT and under FP32 (the "log-prob gap").
   Try candidate layer sets and keep the set with the smallest gap.
   **[gpt-oss-20b]** The set 15, 17, 19, 20, 22, 23 gave gap 0.0317 vs 0.0330 with no exact layer.
   **The evidence is thin**: one 1,208-token trace and a small hand-picked shortlist of sets, not a search.
   Main now also has layers 0 and 1 (added in #67199). Their decode effect alone was never measured.
3. **Pair it with a good rounding for the non-exact parts.** The non-exact ranks read a bfp4 rounding.
   A GPTQ rounding on the K-grouped grid is much better than round-to-nearest. See bfp-gptq-rounding.
   **[gpt-oss-20b]** GPTQ cut expert output error 11.2% / 9.5% -> 6.1% / 5.8% (gate|up / down).
4. **Scope.** On gpt-oss the exact top-1 path is decode-only. Prefill reads the rounded parts from the same streams.

## Speed (gpt-oss-20b, QuietBox 2, batch 1)

- bfp8 experts everywhere: exact, but decode is 22-23% slower (1.9x the expert bytes).
- Shipped settings (split, exact top-1 on 8 layers, GPTQ elsewhere): 438.7 tok/s vs 434.7 before the accuracy fixes.
  That net gain comes from two decode speedups shipped in the same set (boundary early sum, one-pass router top-4), not from the split.
  The split's own cost was not isolated in that number.
- Layers with no exact rank must not keep the unused exact parts in their stream.
  With [bfp4][bfp2][rounded] segments every read skips 2.3x the bytes per column, and the GPTQ base ran 0.7% slower.
  `_SPLIT_ROUND_ONLY=1` stores only the rounded part; `_SPLIT_NATIVE=1` then runs it as a plain bfp4 stream of transposed tiles.
- **DFlash verify** (multi-row speculative verify, `tt/fused_decode/union.py`) supports the split: per row the router marks its top-1 expert exact (`MOE_EXACT_TOP1`).
  An expert that is one row's top-1 and another row's rank 2-4 gets both an exact and a rounded entry.
  Measured cost: +0.9% to +1.1% round time at 1K / 16K context. The FP32 fold is not ported to the union kernels (tried, no gain).

## Workflow: apply this to another MXFP4 model

1. **Read the checkpoint format.** Confirm 32-value blocks along the input dimension and power-of-2 (E8M0) scales.
   HF gpt-oss stores `*_blocks` (packed E2M1) and `*_scales`. Dequantize to FP32: FP32 holds every MXFP4 value exactly.
   Check the matmul orientation: K must be the input dimension of the stored [K, N] weight.
2. **Run the split on host and assert it.** `split_exact(w)` asserts that every 16-value K group is on one MXFP4 grid.
   A failure means the tensor was already re-quantized, transposed wrong, or is not MXFP4.
3. **Check the shard boundaries.** Each 16-value K group must lie inside one 32-value MXFP4 block.
   Tensor-parallel shards along K must start at multiples of 16 (32 is safer). Padding must be zeros.
4. **Pack transposed.** Use `stored_tiles` + `pack_columns` (bfp4 small tiles + bias tile, bfp2 big tiles, and optional rounded copy).
   For other ops, `ttnn.Tile(transpose_tile=True)` gives the same K grouping for a plain bfloat4_b or bfloat8_b tensor.
5. **Build the rounded part.** Use GPTQ on the K-grouped bfp4 grid (bfp-gptq-rounding), or `round_k` as a fallback.
6. **Measure the reference.** Build a CPU FP32 reference (HF). Measure KL, top-1 agreement, and log-prob gap (model-accuracy-triage).
   Measure router weight share by rank on your own traces. Do not reuse gpt-oss-20b's 35/27/21/17.
7. **Pick ranks and layers.** Start with all layers exact at k=1 to see the ceiling, then remove layers.
   Use more than one trace and more than 1,208 tokens. Keep the calibration and the evaluation text apart.
8. **Wire the kernel.** Two compressed custom_mm calls per column (bfp4 then bfp2) into one FP32 DST tile.
   For rank-k streams, skip the bfp2 call for ranks >= k (`SPLIT_RANKS` define), and read the rounded tiles instead of the small tiles.
9. **Test.** Host: pack/unpack round trip and reconstruction (`test_mxfp4_split.py`).
   Device: compare the stream against a torch matmul of the exact weights (`test_split_expert_streams_device.py`).
10. **Measure speed and accuracy together.** Traced decode tok/s A/B against bfp4 and bfp8. Then the release accuracy evals (accuracy-evals-release-gate).

**[gpt-oss-120b]** It has the same MXFP4 expert format as 20b but more layers and experts (check its config.json).
The 20b release settings do not apply to it (`settings.py`): the per-layer rank list and the GPTQ weights are 20b's.
A per-layer `GPT_OSS_DECODE_SPLIT_RANKS` list needs one entry per layer. A single value applies to every layer.
The split streams act only on the fused decode path (1x4 Blackhole mesh). Check that 120b runs on that path before relying on them.

## Pitfalls

- Do not pass MXFP4 values through `ttnn.from_torch(dtype=bfloat4_b)` with normal tiles. It groups along N and rounds silently.
- Do not call a split "exact" for biases. They are a two-term bfp4 approximation.
- Do not compare memory by mantissa bits alone. Count the exponent bytes (14 vs 17 vs 9 per 16 values) and the duplicate rounded copy on selective layers (23).
- Do not mix bfp2 tiles between bfp4 tiles in one call. Group by format.
- A layer list chosen on one short trace can be noise. Re-check it on held-out text.

## Related skills

- **bfp-gptq-rounding**: GPTQ rounding onto the bfp4 / bfp8 grid, for the non-exact parts.
- **model-accuracy-triage**: KL / top-1 gates, log-prob gap, routing-share and layer-set studies.
- **ttnn-precision-checklist**: matmul fidelity, FP32 accumulation, and other numerics traps.
- **accuracy-evals-release-gate**: AIME / GPQA / MMLU runs and pass lines before shipping.
