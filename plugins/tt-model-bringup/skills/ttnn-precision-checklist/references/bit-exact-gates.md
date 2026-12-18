# Bit-exact and accuracy gates

Patterns taken from `models/demos/gpt_oss/tests/` on tt-metal main (395ea1c4) and from the gpt-oss lab notes.

## 1. Batched vs single (the batch-N gate)

Goal: every user's output from one batch-N call equals that user's own batch-1 call.

Steps:
1. Build one model for batch N.
2. Zero the KV cache. Run the N prompts in one call. Snapshot logits and each user's KV pages, read through the true page table.
3. For each checked user: zero the KV cache, run the prompt alone with that user's page-table row, snapshot.
4. Compare: `torch.equal` (report it), top-1 equal, PCC above a floor.

Reference: `tests/perf/prefill_gate_b32.py`. Its logits floor is PCC with top-1 equality; bit-exactness is reported, not required.
For op-level gates require bit-exactness: `tests/unit/test_batched_prefill.py` explains why. A KV PCC floor of 0.999 already fails by layer 23 from one-ulp CCL differences at layer 0.

Common causes of failure: auto matmul config (K block from M), CCL reduce algorithm changing with size (the direct vs ring reduce-scatter gate in `test_batched_prefill.py`), padding rows that join a reduction.

## 2. Bite check (plant a fault)

A gate that never fails proves nothing. Add a `--plant` mode that breaks the system on purpose and confirm the gate fails:
- `pt_swap`: swap page-table rows of users 0 and 1 in the batched call only. The KV check must fail.
- `out_swap`: swap the logits rows of users 0 and 1. The logits check must fail.

Reference: `tests/perf/prefill_gate_b32.py:21-24`.

## 3. Repeat with the same addresses

Run the same call twice with unchanged inputs and buffers; the output must be bit for bit equal. Also run with new addresses (program-cache hit with other buffers). Reference: `tests/unit/test_combine_custom_op.py:10-16`.

Use fresh inputs per call in kernel unit tests, or a kernel that reads a stale buffer can pass (lab note `arrn-race`: the test needed `ARRN_FRESH=1`).

## 4. Run-to-run noise floor

Measure the clean tree's own run-to-run behaviour before you set thresholds.
- gpt-oss prefill: lengths >= 512 bit-exact in and across processes; L=128 not deterministic (PCC 0.986-0.989, top-1 stable). Reference: `tests/perf/prefill_gate.py:37-40`.
- Give a noisy case its own floor below its noise; keep the strict bar elsewhere.

## 5. Equal L1 layout

An identity check between two builds is valid only if the resident L1 layout is equal (skill trap 9). Log the lowest resident L1 address in both arms. If it differs, a text change may be a K-block change, not your change.

## 6. Exact speed changes: identical text

For a change meant to be exact (scheduling, fusion, padding removal), require identical greedy text on a prompt set plus bit-exact op tests. Lab note `nopad-prefill`: text identical on 8/8 synthetic and 60/60 real bodies.

## 7. Non-exact changes: KL / top-1 and evals

For changes that are not bit-exact but do not lower precision:
- `tests/perf/prefill_gate.py --mode v4`: KL and top-1 over 9,216 positions vs a CPU Hugging Face reference (`prefill_hf_ref.py`).
- Then an accuracy eval (see skill `accuracy-evals-release-gate`).
- Judge speed by throughput (rounds/s, tok/s over many prompts), not by one prompt's output: text changes move single-prompt numbers (lab note `arrn-race`).

## 8. Multi-user stress

For any new multi-user path: run many users under load, check output structure (e.g. a regex on the chat format), and replay bad positions through a reference path (single-user prefill). Lab note `b2-rowattn-bug`: 3-9 of 32 bad outputs per run exposed a reader race that unit tests missed.

For a new kernel: a long stress (thousands of calls) before any timing A/B (lab note `fusion-experiments-1213`).
