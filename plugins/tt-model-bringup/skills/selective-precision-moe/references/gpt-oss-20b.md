# gpt-oss-20b: the split in tt-metal main

Paths are relative to tt-metal `models/demos/gpt_oss/`. Checked against main at 395ea1c (2026-12-18).

## Switches (settings.py, RELEASE_DEFAULTS_20B)

The release settings turn on only for the real gpt-oss-20b checkpoint on a QuietBox 2 (P300_X2, 1x4 mesh).
`GPT_OSS_RELEASE_DEFAULTS=1` forces them on (for example QuietBox 2 emulation on Galaxy chips); `=0` turns all off.
A set environment variable (even "") overrides one switch.

| Switch | Release value | Meaning |
|---|---|---|
| `GPT_OSS_DECODE_EXPERTS_SPLIT` | `1` | Decode expert streams use the split. Spec: `1`/`all`, `gate_up`, `down`, optional `:<layer list>` |
| `GPT_OSS_DECODE_SPLIT_RANKS` | `1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,1,0,1,1,0,1,1` | Exact top-k per layer: k=1 on layers 0, 1, 15, 17, 19, 20, 22, 23. Unset = all 4 routed experts exact |
| `GPT_OSS_DECODE_SPLIT_ROUND_DIR` | `hf://Tenstorrent/gpt-oss-20b-qb2-gptq@110a7d8d.../kgptq_experts` | GPTQ rounded part (`layer_<L>.pt`), used for non-exact ranks and by prefill |
| `GPT_OSS_DECODE_SPLIT_ROUND_ONLY` | `1` | k=0 layers store only the rounded part |
| `GPT_OSS_DECODE_SPLIT_NATIVE` | `1` | k=0 round-only layers run as plain bfloat4_b streams with `W_TRANSPOSED` |
| `GPT_OSS_DECODE_SPLIT_NATIVE_FOLD` | `1` | Those native streams fold custom_mm's two split accumulators in FP32 on the SFPU (`W_FP32_FOLD`) |
| `GPT_OSS_ROUTED_DECODE_BF8_LAYERS` | unset | Alternative: bfloat8_b experts on listed layers (exact, 1.9x expert bytes). The split overrides it where both apply |

## Code map

- `tt/fused_decode/mxfp4_split.py`: `split_exact`, `pack_bfp` / `unpack_bfp`, `bias_tiles_t`, `stored_tiles`, `round_k`, `pack_columns`, `split_spec`, custom_mm metadata (`metadata_words`, `gate_up_sequences`, `down_sequences`), `page_bytes`.
- `tt/fused_decode/config.py`: switch parsing (`decode_split_ranks`, `decode_split_dtype` -> `"split"` / `"split_r<k>"`).
- `tt/fused_decode/stream.py`: `ExpertGateUpStream`, `ExpertDownStream` (column byte layout, CBs, defines `EXPERT_SPLIT`, `SPLIT_RANKS`, `SPLIT_NO_BFP2`, `SPLIT_ROUND_ONLY`, `W_TRANSPOSED`, `W_FP32_FOLD`).
- Kernels (`tt/fused_decode/kernels/`):
  - `stream_expert_split_reader.cpp`: per segment [bfp4][bfp2][rounded bfp4]; ranks < k read the exact parts, the others the rounded part.
  - `stream_gate_up_compute.cpp`, `stream_matmul_split_compute.cpp`: two compressed custom_mm calls per column into one DST tile, LoFi, FP32 DST.
  - `stream_matmul_compute.cpp`, `stream_gate_up_compute.cpp`: `fold_rows` (FP32 fold) for the native bfp4 path.
  - `stream_gate_up_union_split_reader.cpp`, `stream_down_union_split_reader.cpp` + `tt/fused_decode/union.py`: DFlash multi-row verify (`MOE_EXACT_TOP1`, `router_topk.hpp union_ids_exact`).
- Tools: `tools/expert_gptq.py`, `tools/gptq_experts.py` (GPTQ rounded part, 16-value groups along K).
- Tests: `tests/unit/test_mxfp4_split.py` (host), `tests/unit/test_split_expert_streams_device.py` (device modes r1, r0, r0_native), `tests/unit/test_stream_pages.py`.

## Stream layout per output column

- gate|up: `kx = hidden / 32` K tiles. bfp4 part = (kx + 1) x 576 bytes (small tiles + bias tile), bfp2 part = kx x 320 bytes.
- down: per expert segment `seg_tiles = inter_pad / 32 + 1`; bfp2 part has one tile fewer (a zero tile steps past the bias multiplier).
- `split_r<k>` adds a rounded bfp4 copy of the bfp4 part size after the two exact parts.
- Bias tile: row n holds column n's two bias terms at K 0 and 16 (separate exponent groups); the activation's bias tile carries the multipliers there.
- Metadata: 10 tiles per 32-bit word, 2-bit format + 1 use-activation bit per tile; a zero tile still consumes an activation tile.
- TP shards of the intermediate start at multiples of 16, so a 16-value K group never crosses a 32-value MXFP4 block.

## Measured facts (sources: accuracy-fixes-and-skills.md, code comments, DFlash work log)

| Fact | Value | Basis |
|---|---|---|
| Normal (N-grouped) bfp4 pack | re-rounds 23.2% of expert values; op PCC 0.9909 | vs transposed: 0 changed, PCC 0.99978 |
| Plain bf4 experts (code comment) | rounds ~20% of values, 12.8% relative error on layer 10 down weights | config.py |
| GPTQ rounded part | expert output error 11.2% / 9.5% -> 6.1% / 5.8%; top-1 vs FP32 90.0 -> 94.1%; effective temperature 1.10 -> 1.008 (N-grouped GPTQ tool) | gate\|up / down |
| Router weight share by rank | ~35 / 27 / 21 / 17% | 4,000 tokens x 24 layers (from the skill brief; the script was never pushed) |
| Layer set 15, 17, 19, 20, 22, 23 | log-prob gap to FP32 0.0317 vs 0.0330 with none | one 1,208-token trace, hand-picked shortlist |
| Layers 0, 1 | added in #67199 | decode effect alone not measured |
| bfp8 experts | decode 22-23% slower | vs bfp4 |
| Shipped settings, batch 1 | 438.7 vs 434.7 tok/s | gain from decode speedups shipped together |
| Round-only before `_SPLIT_ROUND_ONLY` | GPTQ base 0.7% slower than the package | unused exact parts skipped per read |
| DFlash verify with split | round +1.1% (1K) / +0.9% (16K); agreement 0.988 / 0.976 | QB2 emulation; FP32 fold in union kernels gave no gain |
| Share of expert reads that are exact | 1 of 4 experts on 8 of 24 layers = ~8% | per token |
