"""
paged_eviction
==============

Production-ready integration of the PagedEviction KV cache pruning algorithm
for vLLM (≥ 0.9.0).

Reference
---------
"PagedEviction: Structured Block-wise KV Cache Pruning for Efficient
 Large Language Model Inference"
Chitty-Venkata et al., EACL 2026 Findings.
https://aclanthology.org/2026.findings-eacl.168

Quick start
-----------
>>> from vllm import LLM, SamplingParams
>>> from paged_eviction import PagedEvictionConfig, apply_paged_eviction
>>>
>>> llm = LLM(model="meta-llama/Llama-3.2-1B-Instruct")
>>> cfg = PagedEvictionConfig(cache_budget=1024)
>>> mgr = apply_paged_eviction(llm, cfg)
>>>
>>> outputs = llm.generate(["Tell me about KV caching."], SamplingParams(max_tokens=256))
>>> print(mgr.get_stats())
"""

from .config import PagedEvictionConfig
from .hooks import apply_paged_eviction
from .manager import PagedEvictionManager, compute_block_scores

__all__ = [
    "PagedEvictionConfig",
    "apply_paged_eviction",
    "PagedEvictionManager",
    "compute_block_scores",
]

__version__ = "0.1.0"
__paper__ = "https://aclanthology.org/2026.findings-eacl.168"
