# PagedEviction for vLLM

[![CI](https://github.com/pulkit-khanna/paged-eviction-vllm/actions/workflows/ci.yml/badge.svg)](https://github.com/pulkit-khanna/paged-eviction-vllm/actions)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-green.svg)](LICENSE)

Production-ready integration of **PagedEviction** — a structured, block-wise KV cache pruning strategy for [vLLM](https://github.com/vllm-project/vllm) ≥ 0.9.0.

> **Paper:** [PagedEviction: Structured Block-wise KV Cache Pruning for Efficient Large Language Model Inference](https://aclanthology.org/2026.findings-eacl.168)  
> Chitty-Venkata et al., *Findings of EACL 2026*, Argonne National Laboratory / IIT Chicago.

---

## Why PagedEviction?

| Method | Eviction granularity | Attention-free | No kernel change | Block-aligned |
|---|---|---|---|---|
| H2O | token | ❌ | ❌ | ❌ |
| StreamingLLM | token (sliding window) | ✅ | ✅ | ✅ |
| Inverse Key L2-Norm | token | ✅ | ✅ | ❌ |
| **PagedEviction (ours)** | **block** | ✅ | ✅ | ✅ |

PagedEviction evicts entire KV cache *blocks* rather than individual tokens, perfectly matching vLLM's paged memory layout. This eliminates fragmentation and delivers:

- **37% higher throughput** over Full Cache at budget=1024 on LLaMA-1B
- **10–12% lower latency** across 1B, 3B, 8B models
- **Less than 1.5 ROUGE-point degradation** from Full Cache at tight budgets
- **Zero changes** to CUDA attention kernels — compatible with FlashAttention

---

## Algorithm

**Token importance score** (per token, averaged over attention heads):

```
S_i = ‖V_i‖₂ / ‖K_i‖₂
```

**Prefill phase:** After the prompt is processed and K/V tensors are written to paged blocks, compute block-level importance (mean of token scores per block). Evict the ⌈(L − C) / B⌉ lowest-scoring blocks to bring the cache to budget C.

**Decode phase:** Every time the current sequence length L crosses a block boundary (L % B == 0), evict the lowest-scoring non-recent block.

Both phases require **no modification** to vLLM's CUDA attention kernels.

---

## Installation

```bash
# Core package (no vLLM required for CPU unit tests)
pip install paged-eviction-vllm

# With vLLM (requires CUDA GPU)
pip install "paged-eviction-vllm[vllm]"

# From source
git clone https://github.com/pulkit-khanna/paged-eviction-vllm
cd paged-eviction-vllm
pip install -e ".[vllm]"
```

---

## Quick Start

```python
from vllm import LLM, SamplingParams
from paged_eviction import PagedEvictionConfig, apply_paged_eviction

# 1. Initialise the model normally
llm = LLM(model="meta-llama/Llama-3.2-1B-Instruct")

# 2. Attach PagedEviction (no model reload needed)
cfg = PagedEvictionConfig(cache_budget=1024)
mgr = apply_paged_eviction(llm, cfg)

# 3. Generate as usual — eviction is automatic
outputs = llm.generate(
    ["Summarise the key ideas in the PagedAttention paper."],
    SamplingParams(max_tokens=512),
)

print(outputs[0].outputs[0].text)
print(mgr.get_stats())
```

---

## Configuration

```python
from paged_eviction import PagedEvictionConfig

cfg = PagedEvictionConfig(
    cache_budget=1024,           # max KV tokens per sequence (default: 1024)
    protect_recent_blocks=1,     # never evict the N most-recent blocks (default: 1)
    evict_mode="block",          # "block" (recommended) or "token" (experimental)
    verbose=False,               # enable per-eviction debug logging
)
```

| Parameter | Description | Default |
|---|---|---|
| `cache_budget` | Maximum KV tokens to retain per sequence | `1024` |
| `protect_recent_blocks` | Number of most-recent blocks protected from eviction | `1` |
| `evict_mode` | Eviction granularity (`"block"` aligns with vLLM pages) | `"block"` |
| `verbose` | Log every eviction event | `False` |

---

## Benchmark

Replicate the paper's throughput results:

```bash
python benchmarks/benchmark_throughput.py \
    --model meta-llama/Llama-3.2-1B-Instruct \
    --cache-budgets 256 512 1024 2048 4096 \
    --input-len 1024 \
    --output-len 8192 \
    --batch-size 64
```

Expected output (on A100 40GB):

| Cache Budget | Throughput (tok/s) | TPOT (ms) |
|---|---|---|
| Full Cache | ~2 200 | ~45 |
| 256 | ~3 100 | ~32 |
| 512 | ~3 050 | ~33 |
| 1024 | ~3 020 | ~33 |
| 2048 | ~2 800 | ~36 |
| 4096 | ~2 500 | ~40 |

---

## Dry Run (No GPU)

```bash
python examples/offline_inference.py --dry-run
```

This exercises the entire eviction pipeline on CPU with synthetic KV caches.

---

## How It Integrates with vLLM

```
LLM()                      ← normal vLLM init (unchanged)
  └─ LLMEngine (V1 or V0)
       └─ GPUModelRunner
            └─ kv_caches   ← PagedEviction reads K/V from here

apply_paged_eviction(llm, cfg)
  ├─ Locates kv_caches inside the live engine (no class patching)
  ├─ Wraps engine.step() with a thin post-step hook
  ├─ After prefill:  evict_prefill()  → free low-importance blocks
  └─ After each decode step when L % B == 0: evict_decode() → free 1 block
```

**Key design choice:** We patch the *live engine instance* rather than the class, avoiding Python's import-time class-caching problem that breaks `__init__`-level patches.

---

## Running Tests

```bash
# Install dev dependencies
pip install -e ".[dev]"
pip install torch --index-url https://download.pytorch.org/whl/cpu  # CPU-only for tests

# Run unit tests
pytest tests/ -v

# With coverage
pytest tests/ --cov=paged_eviction --cov-report=term-missing
```

---

## Citation

If you use this implementation, please cite the original paper:

```bibtex
@inproceedings{chittyvenkata2026pagedeviction,
  title     = {PagedEviction: Structured Block-wise {KV} Cache Pruning for
               Efficient Large Language Model Inference},
  author    = {Chitty-Venkata, Krishna Teja and Ye, Jie and Raskar, Siddhisanket
               and Sun, Xian-He and Kougkas, Anthony and Emani, Murali
               and Vishwanath, Venkatram and Nicolae, Bogdan},
  booktitle = {Findings of the Association for Computational Linguistics: EACL 2026},
  pages     = {3207--3218},
  year      = {2026},
  url       = {https://aclanthology.org/2026.findings-eacl.168},
}
```

---

## License

Apache 2.0. See [LICENSE](LICENSE).

---

## Acknowledgements

Algorithm by Chitty-Venkata et al. (Argonne National Laboratory / IIT Chicago / PNNL).  
This repository is an independent production-quality implementation of their EACL 2026 paper.
