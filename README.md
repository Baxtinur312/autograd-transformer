# Pure-Python N-Dimensional Autograd Engine & Causal Transformer LM

A zero-dependency N-dimensional reverse-mode automatic differentiation engine and GPT-style character-level Causal Transformer Language Model implemented strictly with the Python 3.12 standard library.

## Architecture & Core Components

- **N-Dimensional Reverse-Mode Autograd Engine (`Tensor`)**:
  - Contiguous flat-buffer storage with explicit shape/stride arithmetic and topological reverse-mode backpropagation (`Tensor.backward`).
  - General NumPy-style broadcasting for elementwise arithmetic (`+`, `-`, `*`, `/`, `**`) with automatic gradient unbroadcasting (`_accumulate_unbroadcast`).
  - Batched N-D matrix multiplication (`Tensor.matmul`) supporting arbitrary broadcast batch dimensions, accelerated in pure Python via C-level `sum(map(operator.mul, ...))`.
  - Arbitrary axis transposition (`transpose`), `reshape`, reductions (`sum`, `mean`), `embedding_lookup`, numerically stable `softmax` & `log_softmax`, fused `cross_entropy`, exact `math.erf`-based `gelu`, and fused analytical `layer_norm`.
- **Causal Transformer Language Model (`CausalTransformerLM`)**:
  - Learned token & positional embeddings (`Embedding`).
  - Pre-LN `TransformerBlock` stack with `CausalSelfAttention` (scaled dot-product multi-head attention with upper-triangular causal mask), residual connections, and GELU `MLP`.
  - `AdamW` optimizer with decoupled weight decay (applied only to $\ge 2\text{D}$ weight matrices), `CosineWarmupScheduler` (linear warmup + cosine annealing), and global L2 `clip_grad_norm_`.
  - Autoregressive generation (`CausalTransformerLM.generate`) with greedy decoding, temperature scaling, and top-$k$ sampling.
- **Numerical Finite-Difference `gradcheck`**:
  - Central finite differences $\frac{f(x+\epsilon) - f(x-\epsilon)}{2\epsilon}$ ($\epsilon = 10^{-5}$) verified against every core op and all parameters of an end-to-end `CausalTransformerLM`.

## Usage

```bash
python3 autograd_transformer.py
```

## Verified Output

```text
========================================================================
1. Numerical Finite-Difference Gradcheck Suite (eps=1e-5)
========================================================================
  [PASS] Broadcast arithmetic (+,-,*,/,pow,mean)      max |diff| = 1.219e-11
  [PASS] Batched N-D matmul + transpose               max |diff| = 5.119e-11
  [PASS] Softmax & log_softmax (last & inner dim)     max |diff| = 3.581e-11
  [PASS] LayerNorm + exact erf GELU                   max |diff| = 4.097e-11
  [PASS] Fused cross_entropy                          max |diff| = 3.808e-11
  [PASS] Full CausalTransformerLM (all params)        max |diff| = 1.361e-07

========================================================================
2. Character-Level Causal Transformer LM Training
========================================================================
  Corpus: 6 lines (180 chars) | Vocab: 25 | Params: 5,744
  Config: d_model=16, n_heads=4, n_layers=2, block_size=29, batch_size=6, steps=40

  step   1/40 | loss = 3.7087 | lr = 0.00900 | grad_norm = 4.417 |  0.28s
  step   8/40 | loss = 1.6042 | lr = 0.04468 | grad_norm = 0.797 |  2.13s
  step  16/40 | loss = 0.3197 | lr = 0.03747 | grad_norm = 0.518 |  4.52s
  step  24/40 | loss = 0.0532 | lr = 0.02410 | grad_norm = 0.132 |  6.83s
  step  32/40 | loss = 0.0288 | lr = 0.01118 | grad_norm = 0.047 |  9.40s
  step  40/40 | loss = 0.0253 | lr = 0.00508 | grad_norm = 0.027 | 11.88s

  Training complete in 11.88s | initial loss: 3.7087 -> final loss: 0.0253

========================================================================
3. Autoregressive Text Generation (Temperature & Top-k Sampling)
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

All autograd gradchecks, training assertions, and sampling checks PASSED.
```
