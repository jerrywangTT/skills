# Unpublished helpers: sketches

The gpt-oss-20b accuracy work used these scripts, but they were never pushed to tt-metal.
Below are **minimal sketches to adapt. They are not tested code.** Check shapes, hook points and dtypes for your model before trusting a number.

Shared inputs:
- `tokens`: `[T]` long, a frozen real-text window (not from the calibration set).
- `ref_logits`, `dev_logits`: `[T, V]` logits at every position for the same tokens (CPU HF and device). Trim to a common vocab size (device vocab may be padded).

## 0. Common per-position scores

```python
import torch

def logprob_of_next(logits, tokens):
    """[T, V] logits, [T] tokens -> [T-1] log p(tokens[t+1] | prefix up to t)."""
    lp = torch.log_softmax(logits[:-1].float(), -1)
    return lp.gather(-1, tokens[1:, None]).squeeze(-1)

def logprob_gap(ref_logits, dev_logits, tokens):
    """Mean log p_ref(real next) - log p_dev(real next). Positive: device finds the real text less likely."""
    d = logprob_of_next(ref_logits, tokens) - logprob_of_next(dev_logits, tokens)
    return d.mean().item(), d.std().item() / d.numel() ** 0.5   # mean, standard error
```

For long T, compute in chunks of ~256 positions as `prefill_gate.py::_score_positions` does.

## 1. Doc log-prob ("doc-8")

Log-prob gap per document over several independent documents (gate v4 uses 8 x 1,024 tokens).

```python
def doc_logprob_table(docs, run_ref, run_dev):
    """docs: list of (name, tokens). run_*: tokens -> [T, V] logits at all positions."""
    rows = []
    for name, toks in docs:
        r, d = run_ref(toks), run_dev(toks)
        n = min(r.shape[-1], d.shape[-1])
        gap, se = logprob_gap(r[:, :n], d[:, :n], toks)
        rows.append((name, gap, se))
    gaps = torch.tensor([g for _, g, _ in rows])
    return rows, gaps.mean().item(), gaps.std().item()   # per doc, mean over docs, spread across docs
```

Cache `run_ref` output on disk (`prefill_hf_ref.py --v4` already stores fp16 all-position logits).
Report the spread across docs: a layer-set difference smaller than that spread is not a result.

## 2. Layer-set log-prob gap

Rank layers by how much making each one more precise closes the gap. The device run needs a per-layer switch; in gpt-oss that is `GPT_OSS_DECODE_SPLIT_RANKS`, a comma list with one 0/1 per layer (decode only). Your model needs an equivalent switch.

```python
def layer_sweep(n_layers, docs, run_ref, run_dev_with, base_set=frozenset()):
    """run_dev_with(layer_set) -> (tokens -> [T, V] logits) with those layers at higher precision.
    One layer at a time on top of base_set; returns layers sorted by gap reduction."""
    _, base_gap, spread = doc_logprob_table(docs, run_ref, run_dev_with(base_set))
    out = []
    for L in range(n_layers):
        if L in base_set:
            continue
        _, gap, _ = doc_logprob_table(docs, run_ref, run_dev_with(base_set | {L}))
        out.append((L, base_gap - gap))
    out.sort(key=lambda x: -x[1])
    return base_gap, spread, out   # keep a layer only if its gain clearly exceeds the spread

# Greedy: add the best layer to base_set, re-sweep the rest, stop when the gain < spread or the budget is spent.
```

Each sweep point is one device run per doc. Load the model once and switch the layer set in place if the model allows it; otherwise budget one model build per point.
gpt-oss compared a few hand-picked sets on one 1,208-token trace (0.0317 vs 0.0330); use several held-out docs instead, then confirm on GPQA.

## 3. Routing share (MoE)

Average weight of the rank-k expert in the mix, per layer, from the CPU reference.

```python
def routing_shares(model, token_batches, top_k):
    """HF MoE model on CPU. Returns [n_layers, top_k]: mean routing weight of rank-1..k experts."""
    acc = {}
    def hook(i):
        def f(mod, args, out):
            # gpt-oss HF router returns (logits, scores, indices); scores are the top-k weights.
            # Check what your model's router returns and whether weights are renormalized over top-k.
            w = out[1].float().reshape(-1, out[1].shape[-1])
            w = w.topk(top_k, -1).values if w.shape[-1] > top_k else w.sort(-1, descending=True).values
            w = w / w.sum(-1, keepdim=True)
            s, n = acc.get(i, (0, 0))
            acc[i] = (s + w.sum(0), n + w.shape[0])
        return f
    hs = [l.mlp.router.register_forward_hook(hook(i)) for i, l in enumerate(model.model.layers)]
    with torch.no_grad():
        for toks in token_batches:
            model(toks.unsqueeze(0), use_cache=False)
    for h in hs:
        h.remove()
    return torch.stack([acc[i][0] / acc[i][1] for i in sorted(acc)])
```

gpt-oss (top-4): the rank-1 expert is about 35% of the mix. Look at the per-layer spread too: layers with a higher rank-1 share gain more from an exact top-1 expert.

## 4. Effective temperature

Fit the temperature at which the reference's logits best explain the device's distribution.

```python
def effective_temperature(ref_logits, dev_logits, grid=None):
    """argmin_T mean KL(p_dev || softmax(z_ref / T)). T > 1: device distribution is flatter than the reference."""
    grid = grid if grid is not None else torch.linspace(0.8, 1.4, 121)
    n = min(ref_logits.shape[-1], dev_logits.shape[-1])
    z, lp_d = ref_logits[:, :n].float(), torch.log_softmax(dev_logits[:, :n].float(), -1)
    p_d = lp_d.exp()
    kls = [(p_d * (lp_d - torch.log_softmax(z / T, -1))).sum(-1).mean().item() for T in grid]
    i = min(range(len(kls)), key=kls.__getitem__)
    return float(grid[i]), kls[i]   # T_eff, KL at T_eff (chunk over positions for long T)
```

The gpt-oss figures (1.103 for bfp4 round-to-nearest experts, 1.008 for GPTQ) were measured against an FP32 reference, but the exact formula used is not in published code. Other definitions (entropy ratio, fitting on decode-time logits only) give somewhat different values: state the definition with the number.
