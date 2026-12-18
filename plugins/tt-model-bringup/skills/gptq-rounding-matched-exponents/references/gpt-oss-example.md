# gpt-oss-20b: the worked example

Everything here is gpt-oss-20b-specific. Use it as a pattern, not as defaults for another model.

## What is rounded, and how

| Weights | dtype on device | Group axis | Tool | Setting | File |
|---|---|---|---|---|---|
| Routed experts gate_up / down | bfloat4_b | K (transposed tiles) | `tools/expert_gptq.py` | `GPT_OSS_DECODE_SPLIT_ROUND_DIR` | `kgptq_experts/layer_<L>.pt` |
| q / k / v / o, router, LM head | bfloat8_b | N (normal tiles) | `tools/dense_gptq.py` | `GPT_OSS_DENSE_ROUNDED_DECODE` | `dense/dense_gptq_device.pt` |
| Routed experts (older) | bfloat4_b | N | `tools/gptq_experts.py round` | none (reference only) | `layer_<L>.pt` |

Release source (`models/demos/gpt_oss/settings.py`):
`hf://Tenstorrent/gpt-oss-20b-qb2-gptq@110a7d8d43e2a0ec9ac12bea3f6b681e2c2d0961`.

Calibration: 180,224 tokens in 4,096-token chunks, mostly gpt-oss-20b's own AIME 2025 reasoning traces, plus some code and documentation text (`expert_gptq.py` docstring). **AIME is therefore not a held-out eval for these weights.** GPQA and MMLU are.

## How the model loads them

- Settings: `settings.py setting()` reads the env var, else the release value (QuietBox 2, real gpt-oss-20b checkpoint only), else off. `GPT_OSS_DENSE_ROUNDED_DECODE=` (empty) turns it off.
- Pinned source: `tt/weight_source.py resolve()` downloads once, checks `SHA256SUMS`, stamps verified files under `~/.cache/tt_gpt_oss/verified`.
- Dense: `utils/lazy_state_dict.py` loads the file and serves its tensors in place of the checkpoint's, under the key and `<key>_decode`. q / k in the file are already in Meta order. HF-order loads (a reference model) ignore it.
- Experts, batched decode / prefill: `tt/experts/weights.py load_dense_decode_expert_weights` loads `layer_<L>.pt` and passes `tile=ttnn.Tile((32, 32), transpose_tile=True)` to `ttnn.as_tensor` (`dense_gptq_dir`).
- Experts, fused decode streams: `tt/experts/weights.py` (round part of the split streams) and `tt/fused_decode/mxfp4_split.py pack_columns(w_round=...)`.
- Experts, routed prefill: `tt/experts/prefill_routed.py`, `GPT_OSS_PREFILL_GPTQ=1`. Layers 0 and 1 keep bf8 checkpoint experts in prefill: GPTQ bf4 there measured v4 KL 0.1066 vs 0.1001 (comment above `ROUTED_PREFILL_BF8_LAYERS`).

## Cache names

- Dense: `weight_source.dense_rounded_tag()` = `"_drnd" + sha1(source)[:10]` (used in `tt/attention/weights.py`, `tt/topk.py`, `tt/model.py`).
- Decode streams: `"_g" + sha1(source)[:10]` (`tt/experts/weights.py`).
- Batched dense MoE: `"_gptq_tt_" + sha1(source)[:10]` (`tt/fused_decode/config.py dense_moe_weight_tag`).
- Weight-cache marker: `tt/model_config.py` records `DENSE_SETTING_VARS`, `FUSED_DECODE_SETTING_VARS`, `ROUTED_PREFILL_SETTING_VARS`. Tests: `tests/unit/test_weight_cache_marker.py`, `tests/unit/test_weight_cache_dense_moe.py`.

## Device-exactness tests

- `tests/unit/test_dense_moe_transposed_tiles_device.py`: K-grouped values survive a transposed-tile pack unchanged; a normal pack changes > 5%; the batched decode matmuls with transposed tiles reach PCC >= 0.999 vs torch.
- `tests/unit/test_routed_ffn_custom_op.py`: the routed expert op with `transposed` weights.

## Measured numbers (QuietBox 2)

| Change | Metric | Before | After | Source |
|---|---|---|---|---|
| bf4 experts, N-grouped GPTQ, 180K tokens | expert output error gate\|up / down | 11.2% / 9.5% | 6.1% / 5.8% | `gptq_experts.py` docstring |
| same | top-1 vs FP32 | 90.0% | 94.1% | same |
| same | effective temperature | 1.10 | 1.008 | same |
| bf8 experts (for comparison) | top-1 vs FP32, decode speed | | 96.5%, 22–23% slower | same |
| K-grouped vs N-grouped bf4 pack of K-grouped values | values re-rounded | 23.2% (normal) | 0 (transposed) | gpt-oss work notes, not on main |
| same | op PCC | 0.9909 | 0.99978 | gpt-oss work notes, not on main |
| bf8 dense GPTQ, prefill gate | v4 KL (9,216 positions) | 0.0985 | 0.1001 (worse) | gpt-oss work notes |
| same | top-1 | 86.39% | 86.74% | same |
| same | 8K-window KL | 0.278 | 0.257 | same |

Caveats:
- The expert-error, top-1 and temperature numbers are stated for the **N-grouped** tool. No K-grouped (released) equivalents are written in code on main.
- End-to-end AIME gains mix GPTQ with other fixes (norms, residual dtype, RoPE, grader change). Do not attribute them to GPTQ alone.
- Exact-MXFP4 top-1 experts on 8 layers (`GPT_OSS_DECODE_SPLIT_RANKS`) run next to GPTQ in the release. That is the selective-precision-moe skill, not GPTQ.
