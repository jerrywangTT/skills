---
name: selective-precision-moe
description: "Get close to 4-bit decode speed with close to 8-bit (or exact) accuracy in a mixture-of-experts model on Tenstorrent hardware: keep only each token's top-1 (or top few) routed experts at higher precision, only on the layers that matter most, and store everything else in bfloat4_b. Covers measuring router weight by rank, choosing layers with a leave-one-layer-out sweep and a quarter-block sweep, the bandwidth math, and, for MXFP4 checkpoints, holding weights exactly with a bfloat4_b + bfloat2_b split that reads fewer bytes than bfloat8_b. Use when bfp4 experts lose accuracy, bfp8 experts are too slow for memory-bound decode, or you are bringing up an MXFP4 MoE (gpt-oss-20b / 120b) on Blackhole."
---

# Selective precision for MoE experts

Decode is memory-bound: each token's speed is set mostly by how many weight bytes it reads.
In an MoE model, most of those bytes are routed experts.

- **All experts in bfloat4_b:** fastest, but loses accuracy.
- **All experts in bfloat8_b:** accurate, but reads about 1.9x the expert bytes. gpt-oss-20b decode was 22–23% slower (QuietBox 2, a 4-chip Tenstorrent Blackhole workstation).

The middle ground: spend extra precision only where the output depends most on it. Three choices decide where:

1. **Which experts of each token** get higher precision: the top-1 by router weight, or the top few.
2. **Which layers** get it: found by sweeping.
3. **What "higher precision" costs in bytes:** bfloat8_b, or, for MXFP4 checkpoints, an exact bfloat4_b + bfloat2_b split that reads less.

gpt-oss-20b ships: exact MXFP4 expert weights (biases stay approximate) for each token's top-1 expert on 8 of 24 layers, GPTQ-rounded bfloat4_b everywhere else. By count, 1 of 4 experts on 8 of 24 layers, about 8% of expert reads, are exact. By bytes, about 12%.

Before you start, apply the gptq-rounding-matched-exponents skill to the low-precision experts. The better the bfp4 baseline, the fewer layers need extra precision.

## What you need

- A **CPU reference**: the original model in FP32 or bf16, run on the same tokens as the device.
- A **teacher-forced accuracy metric** that compares device and reference at every position of real text. Use:
  - **log-prob gap:** mean over positions of `log p_ref(next token) − log p_dev(next token)`, where "next token" is the real text. Lower is better. Positive means the device finds the real text less likely.
  - **KL(p_ref ‖ p_dev)** and **top-1 agreement** as second opinions.
  - **top-1 agreement:** the share of positions where device and reference pick the same most-likely token.
  Use several documents (gpt-oss used 8 × 1,024 tokens). Compute the gap per document and report the standard deviation across documents. A difference smaller than that is noise.
- A **per-layer precision switch** in the model. In gpt-oss it is `GPT_OSS_DECODE_SPLIT_RANKS`: a comma list, one number per layer, saying how many of each token's routed experts (ranked by router weight) are high precision on that layer. 0 = all low, k = all high, where k is the number of experts routed per token (4 in gpt-oss).
  The gpt-oss switch acts on the **decode** path only. Teacher-force through decode, one position per step, or the sweep measures nothing. Prefill reads the low copy.

If the device switch does not exist yet, do steps 1–3 on the CPU reference with simulated rounding first, which needs no device. Keep two copies of each expert's weights: original and bfp4-rounded. Inside each simulated layer, for each token, compute its top-r experts by router weight with the original copy and the rest with the rounded copy. A plain weight swap cannot do this, because the same expert is top-1 for some tokens and rank 3 for others. Then confirm the chosen set on device.

## Step 1: measure router weight by rank

Each token's routed experts are mixed by router weight. If the top-1 expert carries a large share of the mix, making only that expert precise should remove a large share of the expert error for a small share of the bytes. Weight share is a proxy for error share, not a measurement of it; step 4 measures the real effect.

How:
1. Run the reference on real text. Hook each MoE layer's router output: the top-k weights per token, after normalization.
2. Sort each token's k weights descending. Average each rank over tokens and layers.

```python
shares = torch.zeros(k)
for w in router_topk_weights:            # [tokens, k], one tensor per layer
    shares += w.sort(-1, descending=True).values.mean(0)
shares /= len(router_topk_weights)       # mean weight of rank 1, 2, ..., k
```

**gpt-oss-20b** (4,000 tokens × 24 layers, from a script that was never published): rank 1 ≈ 35%, then 27%, 21%, 17%.
So the top-1 expert is a quarter of the expert reads but about a third of the expert output.
Measure your own model: a router that spreads weight evenly gains less from top-1 precision.

## Step 2: find which layers matter (leave-one-layer-out sweep)

Start from the all-high-precision model, then lower **one layer** at a time. The layers whose lowering hurts the most are the ones worth keeping high.

How:
1. **Ceiling run:** all layers high (`RANKS=4,4,...,4`). Record the gap `G_all`.
2. **Floor run:** all layers low (`RANKS=0,...,0`). Record `G_none`. `G_none − G_all` is the most any layer set can recover.
3. **For each layer L:** all layers high except L low. Record `G_L`. The layer's cost is `ΔL = G_L − G_all`.
4. **Sort layers by ΔL**, largest first.

```python
n, k = num_layers, experts_per_token
# gap(spec): set the precision switch to spec, teacher-force the documents,
#            return the mean log-prob gap to the CPU reference.
def ranks(high):              # high: set of layers kept at full precision
    return ",".join(str(k) if l in high else "0" for l in range(n))

G_all = gap(ranks(set(range(n))))
cost = {L: gap(ranks(set(range(n)) - {L})) - G_all for L in range(n)}
order = sorted(cost, key=cost.get, reverse=True)
```

That is `n + 2` runs. A run is one teacher-forced pass over the documents, minutes each, not a full eval.

Why lower one layer from the top, instead of raising one layer from the bottom: errors from many low-precision layers mix and partly mask each other. Starting from the clean model shows each layer's own damage.

## Step 3: check groups of layers (quarter-block sweep)

Single-layer costs can be too small to separate from noise, and layers can interact. So also sweep blocks.

How:
1. Split the layers into four contiguous quarters (gpt-oss-20b, 24 layers: 0–5, 6–11, 12–17, 18–23).
2. For each quarter Q: all layers high except Q low. Record `ΔQ = G_Q − G_all`.
3. Compare the quarters. Then compare each quarter's `ΔQ` with the sum of its layers' `ΔL`.
   - Roughly equal: the layers act independently. Trust the per-layer ranking.
   - `ΔQ` bigger than the sum by more than about two standard deviations of the noise: layers in that quarter compound. Prefer keeping more of that quarter high.
4. Optionally split the worst quarter into halves and repeat.

These are 4 more runs. Use them to sanity-check step 2, not to replace it.

## Step 4: pick the set and the rank

1. **Pick the layers greedily, at full rank.** Take layers in the step 2 order. After each addition, run the model with only those layers high (rank k on them, 0 elsewhere) and record the gap. Stop when the curve flattens, or when the byte budget (step 5) is spent.
2. **Then lower the rank.** On the chosen layers, try top-1 only (`RANKS=1` on them), then top-2. Keep the smallest rank whose gap stays within noise of rank 4 on those layers.
3. **Confirm on held-out text,** not the documents used to choose. A set chosen on one short trace can be noise.
4. **Confirm with real evals** (AIME, GPQA, MMLU at the reference settings) and a decode speed A/B.

**gpt-oss-20b, honestly:** the shipped set is layers 0, 1, 15, 17, 19, 20, 22, 23 at top-1.
The 15–23 subset gave gap 0.0317 vs 0.0330 with no exact layers, chosen from a small hand-picked shortlist on one 1,208-token trace. Layers 0 and 1 were added later and never measured alone.
That evidence is thin. Use the sweep above for a new model, or to re-check gpt-oss.

## Step 5: the byte budget

Count bytes per 16 weight values, including the shared exponent byte:

| Format | Bytes / 16 values | vs bfp4 |
|---|---|---|
| bfloat4_b | 9 | 1.0x |
| bfloat4_b + bfloat2_b split (exact MXFP4) | 14 | 1.56x |
| bfloat8_b | 17 | 1.89x |

Expert bytes read per token on a layer with top-r high precision out of k routed experts:

```
bytes = (r * high + (k - r) * 9) / k        per 16 values
```

gpt-oss, top-1 of 4 with the split: `(14 + 3 × 9) / 4 = 10.25`, which is +14% on that layer. With 8 of 24 layers like that, total expert reads rise about 5%, against about +89% for bfloat8_b everywhere.

To turn bytes into speed, measure what share of all bytes read per token are expert bytes: attention, dense layers and the KV cache are read too. In gpt-oss-20b, +89% expert bytes (bfp8 everywhere) cost 22–23% decode speed, so expert bytes are only part of the total. Measure the speed of your chosen set directly.

Storage is different from reads: a layer with selective precision keeps both a high and a low copy of every expert, because any expert can be some token's top-1. With the split that is 9 + 5 + 9 = 23 bytes per 16 values in DRAM. Layers with r = 0 should store only the low copy. Otherwise every read skips over the unused bytes, and gpt-oss measured that as 0.7% slower.

## Step 6 (MXFP4 checkpoints): exact weights for less than bfloat8_b

MXFP4 stores each value as a 4-bit code (sign plus a 3-bit magnitude, "E2M1") times a power-of-2 scale shared by 32 values along K.
The magnitudes are {0, 0.5, 1, 1.5, 2, 3, 4, 6}.

**Why bfp4 cannot hold them.** When a 16-value group's largest code is 4 or 6, the bfp4 step is 1. Codes 0.5 and 1.5 are not multiples of 1, so they round, to 0 and to 2.

**The split.** Write each value as `small + big`. For a 16-value group whose largest code is 4 or 6:

| code | 0 | 0.5 | 1 | 1.5 | 2 | 3 | 4 | 6 |
|---|---|---|---|---|---|---|---|---|
| small (bfp4) | 0 | 0.5 | 1 | 1.5 | 2 | 3 | 0 | 2 |
| big (bfp2) | 0 | 0 | 0 | 0 | 0 | 0 | 4 | 4 |

- `small` only uses 0..3.5 in steps of 0.5: exactly a bfp4 grid.
- `big` is 0 or 4: exactly a bfp2 grid (one magnitude bit).
- `small + big` gives back every code exactly. Negative codes put the sign in both parts (−6 = −2 + −4).
- In general, with `m` = the group's largest |v| and `u = 2^(floor(log2 m) − 3)`: `big = 8u·sign(v)` where `|v/u| ≥ 8`, else 0; `small = v − big`.

How:
1. Dequantize the checkpoint to FP32. FP32 holds every MXFP4 value exactly.
2. Group along K (transposed tiles), so each 16-value group sits inside one 32-value MXFP4 block. See trick 1 of gptq-rounding-matched-exponents.
3. Split each group into `small` and `big`. Assert `small + big == v` and that each part is on its grid.
4. Store `small` as bfloat4_b and `big` as bfloat2_b tiles. Each part gets its own shared exponent; an all-zero `big` group is fine.
5. In the matmul, accumulate both parts into the same FP32 accumulator: first all bfp4 tiles of a column, then all bfp2 tiles. Do not interleave formats: each format switch makes the tile unpacker reconfigure and stall. This needs a matmul kernel that reads both formats into one accumulator. gpt-oss has one; reuse it rather than writing your own:
   - `tt/fused_decode/kernels/stream_expert_split_reader.cpp` streams each column's [bfp4][bfp2] tiles (plus the rounded copy for low-precision ranks);
   - `stream_matmul_split_compute.cpp` and `stream_gate_up_compute.cpp` run two compressed `custom_mm` calls per column into the same FP32 accumulator: bfp4 tiles, then bfp2 tiles. Per-tile metadata gives each tile's format;
   - `mxfp4_split.py pack_columns` builds the byte stream and metadata.
   Port these to your model's expert layout. Do not fall back to bfloat8_b: the split exists to hold MXFP4 exactly in 14 bytes per 16 values instead of bfloat8_b's 17.
6. For rank-r layers, the low-precision experts read a separate GPTQ-rounded bfp4 copy instead of `small`.

The split is 14 bytes per 16 values, against 17 for bfloat8_b (18% less) and exact.
Biases are not covered: gpt-oss stores each bias as two bfp4 terms, an approximation.

`references/verify_split.py` checks the split math on all 490 (value, group max, scale) cases with no torch and no device.
gpt-oss code: `models/demos/gpt_oss/tt/fused_decode/mxfp4_split.py` (`split_exact`, `pack_columns`), kernels `stream_expert_split_reader.cpp` and `stream_matmul_split_compute.cpp`, tests `tests/unit/test_mxfp4_split.py` and `test_split_expert_streams_device.py`. Details in `references/gpt-oss-20b.md`.

For a non-MXFP4 checkpoint, use bfloat8_b as the high-precision format. Steps 1–5 are the same.

## Pitfalls

- **Choosing layers on one short text.** Use several documents, report the spread, confirm on held-out text.
- **Bare bit counts.** Compare formats by bytes including exponents (9 / 14 / 17), and count the duplicate copy in DRAM.
- **Keeping unused high-precision parts in r = 0 layers.** Every read pays for skipping them.
- **Normal tiles for MXFP4.** They group along N, mix 16 different block scales in one exponent group, and round silently. For the K-grouped bfp4 expert values, normal tiles re-rounded 23.2% of them in gpt-oss.
- **Skipping GPTQ on the low copy.** The low-precision experts still carry most reads; plain rounding leaves free accuracy on the table.
