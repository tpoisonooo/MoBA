# AGENTS.md — MoBA Project Overview

> This document summarizes the functionality, architecture, and usage of the **MoBA** (Mixture of Block Attention) repository, based on the paper [arXiv:2502.13189](https://arxiv.org/abs/2502.13189).

---

## 1. What is MoBA?

**MoBA** is a sparse attention mechanism for long-context Large Language Models (LLMs). It applies the **Mixture-of-Experts (MoE)** principle to the attention layer:

- The full key/value (KV) sequence is divided into fixed-size **blocks**.
- For each query token, a **parameter-less gating network** scores the relevance to each KV block (via inner product with the block mean-pooled key).
- A **top-k selection** determines which blocks the query will attend to.
- This reduces the quadratic complexity of full attention to near-linear, enabling efficient training and inference on very long sequences (tested up to 1M+ tokens).

Key properties:
- **Causal by design**: Queries cannot attend to future blocks; the current block is always included with a causal mask.
- **Seamless transition**: Can switch between full attention and sparse MoBA attention per layer or per training stage without architecture changes (no added or removed parameters).
- **Trainable**: Requires continued training on existing models to learn the block-selection gating. It is **not** a drop-in replacement for pretrained models without further training.

---

## 2. Repository Structure

```
MoBA/
├── moba/
│   ├── __init__.py          # Entry point: register_moba()
│   ├── config.py            # MoBAConfig dataclass (chunk_size, topk)
│   ├── wrapper.py           # Hugging Face attention adapter: moba_layer()
│   ├── moba_naive.py        # Educational/reference implementation (mask-based)
│   └── moba_efficient.py    # Production implementation (FlashAttention + MoE kernels)
├── examples/
│   └── llama.py             # Example: run Llama with MoBA
├── tests/
│   ├── test_moba_attn.py    # Numerical/gradient tests (efficient vs naive)
│   └── test_moba_speedup.py # Performance benchmarks
├── pyproject.toml
├── requirements.txt
└── README.md
```

---

## 3. Core Components

### 3.1 Configuration (`moba/config.py`)

```python
@dataclass
class MoBAConfig:
    moba_chunk_size: int   # Size of each KV block
    moba_topk: int         # Number of top blocks each query attends to
```

Typical values from the paper/repository:
- `moba_chunk_size = 2048` or `4096`
- `moba_topk = 3` to `12`

### 3.2 Registration (`moba/__init__.py`)

```python
from moba import register_moba, MoBAConfig

register_moba(MoBAConfig(moba_chunk_size=4096, moba_topk=12))
```

This registers two attention backends into `transformers.ALL_ATTENTION_FUNCTIONS`:
- `"moba_naive"` — mask-based reference implementation.
- `"moba"` — optimized production implementation.

### 3.3 Wrapper Layer (`moba/wrapper.py`)

`moba_layer()` adapts the MoBA kernels to the Hugging Face `ALL_ATTENTION_FUNCTIONS` signature.

- **Prefill phase** (`q_len == kv_len`): routes to the selected MoBA kernel (`moba_naive` or `moba_efficient`).
- **Decode phase** (`q_len != kv_len`): currently falls back to standard `flash_attn_func` (causal full attention). A PagedAttention decode implementation is noted as TODO.

### 3.4 Naive Implementation (`moba/moba_naive.py`)

`moba_attn_varlen_naive()` is a clean, loop-based implementation intended for understanding and debugging:
- Computes mean-pooled keys per block.
- Builds a full `[H, S, S]` attention mask where unselected blocks are masked with `-inf`.
- Performs standard softmax attention with the constructed mask.

Use this to visualize which blocks are selected for each query.

### 3.5 Efficient Implementation (`moba/moba_efficient.py`)

`moba_attn_varlen()` is the high-performance version used in production. It combines ideas from **FlashAttention** and **MoE** dispatching:

1. **Chunking**: Split KV into blocks. The last (tail) chunk of each sequence is reserved for local self-attention.
2. **Gating**: Compute per-block relevance scores and select top-k blocks under causal constraints.
3. **Reordering**: Gather queries that target the same KV block into contiguous buffers (MoE-style index/select).
4. **Block-wise Attention**: Run `flash_attn_varlen_func` on the reordered query/KV pairs.
5. **Current-block Attention**: Run a separate causal FlashAttention pass for the current/tail chunk.
6. **Online Softmax Combination**: Merge the outputs of the self-attention (current block) and the sparse block attentions using online softmax normalization (implemented in `MixedAttention` autograd function).

The `MixedAttention` class also implements a **custom backward pass** that back-propagates through both the causal self-attention and the non-causal block-wise attentions.

Performance claim from README: up to **40× speedup** over the naive implementation at 32K sequence length.

---

## 4. How to Use

### 4.1 Installation

```bash
conda create -n moba python=3.10
conda activate moba
pip install .
```

**Critical dependency**: `flash-attn == 2.6.3` and `torch >= 2.1.0`.

### 4.2 Running the Example

```bash
python examples/llama.py \
    --model meta-llama/Llama-3.1-8B \
    --attn moba \
    --moba-chunk-size 4096 \
    --moba-topk 12
```

Available `--attn` backends:
- `moba` (recommended, efficient)
- `moba_naive` (reference)
- `flash_attention_2` (baseline)

### 4.3 Unit Tests

```bash
pytest tests/test_moba_attn.py
```

This test rigorously checks that the efficient implementation matches the naive implementation in both forward outputs and gradients across varying batch sizes, head counts, sequence lengths, chunk sizes, and top-k values.

---

## 5. Important Notes for Contributors

- **Do not assume pretrained compatibility**: MoBA must be trained (or continued-pretrained) for the gating to learn meaningful block selections.
- **Causality is hard-coded**: Future blocks are masked at the gating score level; the current block is always forced on and uses a causal FlashAttention mask.
- **Decode phase fallback**: Right now generation uses full FlashAttention. Any changes to decode logic should keep this fallback in mind.
- **Numerical precision**: Gating logits are computed in `float32` on-the-fly for better discrimination, then cast back to the original dtype.
- **Zero-expert handling**: In the efficient implementation, KV blocks with no selected queries are stripped out before the FlashAttention call to avoid NaN gradients.

---

## 6. References

- Paper: [MoBA: Mixture of Block Attention for Long-Context LLMs](https://arxiv.org/abs/2502.13189)
- Code: https://github.com/MoonshotAI/MoBA
