# Pure-Python N-Dimensional Autograd Engine and Causal Transformer LM

A zero-dependency N-dimensional reverse-mode automatic differentiation engine and GPT-style character-level Causal Transformer Language Model implemented strictly with the Python 3.12 standard library.

## Architecture and Core Components

- **N-Dimensional Reverse-Mode Autograd Engine (`Tensor`)**:
  - Contiguous flat-buffer storage with explicit shape/stride arithmetic, topological reverse-mode backpropagation (`Tensor.backward`), and a `no_grad()` inference context manager.
  - General NumPy-style broadcasting for elementwise arithmetic (`+`, `-`, `*`, `/`, `**`) with automatic gradient unbroadcasting (`_accumulate_unbroadcast`).
  - Batched N-D matrix multiplication (`Tensor.matmul`) supporting arbitrary broadcast batch dimensions, accelerated in pure Python via C-level `sum(map(operator.mul, ...))`.
  - Arbitrary axis transposition (`transpose`), `reshape`, reductions (`sum`, `mean`), `embedding_lookup`, numerically stable `softmax` and `log_softmax`, fused `cross_entropy`, exact `math.erf`-based `gelu`, and fused analytical `layer_norm`.
- **Causal Transformer Language Model (`CausalTransformerLM`)**:
  - Learned token and positional embeddings (`Embedding`).
  - Pre-LN `TransformerBlock` stack with `CausalSelfAttention` (scaled dot-product multi-head attention with upper-triangular causal mask), residual connections, and GELU `MLP`.
  - Incremental KV-cache decoding (`forward_with_cache` and `generate(..., use_kv_cache=True)`) that caches per-layer keys and values across autoregressive steps, verified to produce identical logits (`max |diff| < 1e-10`) while eliminating quadratic recomputation.
  - `AdamW` optimizer with decoupled weight decay (applied only to 2D+ weight matrices), `CosineWarmupScheduler` (linear warmup + cosine annealing), global L2 `clip_grad_norm_`, and per-step perplexity (`exp(loss)`) tracking.
  - Autoregressive generation with greedy decoding, temperature scaling, and top-k sampling.
- **Verification Suite**:
  - Central finite-difference `gradcheck` (`eps=1e-5`) verifying analytical gradients across every core op and all parameters of an end-to-end `CausalTransformerLM`.
  - Built-in KV-cache verification asserting exact numerical logit equivalence, identical sampled token sequences, and measured decoding speedup against full recomputation.

## Usage

```bash
python3 autograd_transformer.py
python3 autograd_transformer.py --steps 40 --prompt "wind " --temperature 0.5 --top-k 3 --seed 42
```

CLI options: `--steps`, `--prompt`, `--temperature`, `--top-k`, and `--seed`. Running with no flags executes the full gradcheck suite, training with perplexity tracking, KV-cache equivalence and speedup verification, and autoregressive generation.

## Verified Output

```text
========================================================================
1. Numerical Finite-Difference Gradcheck Suite (eps=1e-5)
========================================================================
  [PASS] Broadcast arithmetic (+,-,*,/,pow,mean)      max |diff| = 1.219e-11
  [PASS] Batched N-D matmul + transpose               max |diff| = 5.119e-11
  [PASS] Softmax and log_softmax (last and inner dim) max |diff| = 3.581e-11
  [PASS] LayerNorm + exact erf GELU                   max |diff| = 4.097e-11
  [PASS] Fused cross_entropy                          max |diff| = 3.808e-11
  [PASS] Full CausalTransformerLM (all params)        max |diff| = 1.361e-07

========================================================================
2. Character-Level Causal Transformer LM Training
========================================================================
  Corpus: 6 lines (180 chars) | Vocab: 25 | Params: 5,744
  Config: d_model=16, n_heads=4, n_layers=2, block_size=29, batch_size=6, steps=40, seed=42

  step   1/40 | loss = 3.7087 | ppl =  40.80 | lr = 0.00900 | grad_norm = 4.417 |  0.29s
  step   8/40 | loss = 1.6042 | ppl =   4.97 | lr = 0.04468 | grad_norm = 0.797 |  2.22s
  step  16/40 | loss = 0.3197 | ppl =   1.38 | lr = 0.03747 | grad_norm = 0.518 |  4.55s
  step  24/40 | loss = 0.0532 | ppl =   1.05 | lr = 0.02410 | grad_norm = 0.132 |  6.75s
  step  32/40 | loss = 0.0288 | ppl =   1.03 | lr = 0.01118 | grad_norm = 0.047 |  9.26s
  step  40/40 | loss = 0.0253 | ppl =   1.03 | lr = 0.00508 | grad_norm = 0.027 | 11.91s

  Training complete in 11.91s | loss: 3.7087 -> 0.0253 | ppl: 40.80 -> 1.03

========================================================================
3. KV-Cache Equivalence and Decoding Speedup Verification
========================================================================
  [PASS] Incremental logits vs full forward    max |diff| = 0.000e+00
  [PASS] Sampled token sequence equivalence    matched (29/29 tokens)
  [PASS] Decode latency (25 new tokens)      full=174.04ms | kv_cache=24.02ms (7.25x speedup)

========================================================================
4. Autoregressive Text Generation (KV-Cache + Temperature/Top-k)
========================================================================
  Prompt: 'sun '
    greedy (T=0.0)       : sun rises bright in the east.
    top-k  (T=0.5, k=3)  : sun rises bright in the east.
  Prompt: 'moon '
    greedy (T=0.0)       : moon glows silver in the sky.
    top-k  (T=0.5, k=3)  : moon glows silver in the sky.
  Prompt: 'rain '
    greedy (T=0.0)       : rain falls gently on the oak.
    top-k  (T=0.5, k=3)  : rain falls gently on the oak.
  Prompt: 'star '
    greedy (T=0.0)       : star shines clear in the air.
    top-k  (T=0.5, k=3)  : star shines clear in the air.

All autograd gradchecks, KV-cache checks, training assertions, and sampling checks PASSED.
```
