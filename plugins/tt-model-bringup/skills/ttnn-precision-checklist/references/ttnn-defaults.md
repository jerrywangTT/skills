# ttnn defaults that affect numerics

Checked at tenstorrent/tt-metal 395ea1c465e7 (main, 2026-12-18) by reading source. Nothing here was run on hardware.

## Matmul default compute config

File: `ttnn/cpp/ttnn/operations/matmul/device/matmul_device_operation.cpp`, function `create_matmul_attributes` (around lines 3811-3886).

Logic, paraphrased:
- `has_program_config` = a program config was passed.
- `has_user_grid` = a `core_grid` was passed.
- `are_inputs_low_precision_df` = both inputs are BFLOAT8_B or BFLOAT4_B.
- `increase_fidelity = !has_program_config && !has_user_grid && !are_inputs_low_precision_df`.
- Default fidelity: HiFi2 if `increase_fidelity`, else LoFi.
- Both inputs FLOAT32: HiFi4 on Blackhole, HiFi3 on Wormhole B0 (hardware bug #38306 with HiFi4 + FP32 DST).
- `init_device_compute_kernel_config(arch, user_config, default_fidelity, approx=false, fp32_acc=(output is FLOAT32), l1_acc=(output is not FLOAT32))`.
- A user `compute_kernel_config` replaces these defaults.

Consequences:

| Call | Default fidelity | FP32 DST |
|---|---|---|
| bf16 x bf8, no program config, no core_grid | HiFi2 | no (unless output fp32) |
| bf16 x bf8, with program config | **LoFi** | no |
| bf16 x bf8, with core_grid | **LoFi** | no |
| bf8 x bf8 or bfp4, any | **LoFi** | no |
| fp32 x fp32 | HiFi4 (BH) / HiFi3 (WH) | yes if output fp32 |

The "no program config" HiFi2 numerics, as gpt-oss copies them (`models/demos/gpt_oss/tt/attention/config.py:41`):

```python
ttnn.WormholeComputeKernelConfig(
    math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False, fp32_dest_acc_en=False, packer_l1_acc=True
)
```

## Matmul auto program config

File: `ttnn/cpp/ttnn/operations/matmul/device/config/matmul_program_config.cpp`.
- `get_per_core_factor` and `get_multi_dim_per_core_factor` fit block sizes to `utilities::get_max_l1_space(input_tensor_a)`.
- `per_core_M` comes from M and the grid; with the all-DRAM 2D path (`adjust_in0_block_w`), `in0_block_w` shrinks first when the circular buffers do not fit.
- So the K block, and the summation order, can change with M and with the L1 free at the call. gpt-oss observed this directly (`tt/attention/config.py:55`, `tt/dflash/batched.py:427`).

## Fidelity passes

File: `tech_reports/matrix_engine/matrix_engine.md`, section "Math Fidelity" (written for Wormhole).
- Multiplier: 5 bits of SrcA x 7 bits of SrcB (hidden bit included).
- LoFi: SrcA hidden + 4 MSBs, SrcB hidden + 6 MSBs.
- HiFi2 adds: SrcA next 4 bits x SrcB 6 MSBs.
- HiFi3 adds: SrcA 4 MSBs x SrcB low bits.
- HiFi4 adds: SrcA low bits x SrcB low bits.
- Throughput divides by the pass count (LoFi 4, HiFi2 2, HiFi3 1.33, HiFi4 1 TFLOPS per core in the report's table).
- `fp32_dest_acc_en` halves the number of tiles DST holds (8 -> 4 with half sync).
- `packer_l1_acc`: the packer adds DST into the L1 output in place; used to accumulate K blocks.

Not verified here: which matmul input goes to SrcA vs SrcB for each ttnn matmul variant. The gpt-oss kernel comments (`boundary.py:47`, `stream_qkv_rope_compute.cpp:13`) state which operand is SrcB for their own kernels.

## RMSNorm default

Not checked in ttnn source. Per `models/demos/gpt_oss/tt/rms_norm.py:13-15`: without a compute config, `ttnn.rms_norm` sums squares in a bf16 DST with approximate math.
