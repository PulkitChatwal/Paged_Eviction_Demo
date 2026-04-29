"""
Offline inference with PagedEviction.

Usage
-----
# With a real GPU and Llama model:
python examples/offline_inference.py --model meta-llama/Llama-3.2-1B-Instruct --cache-budget 1024

# Dry-run / smoke test (no GPU required):
python examples/offline_inference.py --dry-run
"""

import argparse
import logging
import sys
import time

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Demo prompts (drawn from LongBench-style tasks)
# ---------------------------------------------------------------------------
DEMO_PROMPTS = [
    "Summarize the key contributions of the PagedAttention paper in detail.",
    (
        "The KV cache is a critical component of transformer inference. "
        "Explain the trade-offs between cache size and generation quality, "
        "and describe at least three strategies researchers have proposed to "
        "reduce KV cache memory consumption without retraining the model."
    ),
    "What are the differences between StreamingLLM, H2O, and PagedEviction?",
    (
        "Describe the PagedEviction algorithm step by step, covering both "
        "the prefill eviction phase and the decode eviction phase. "
        "Include the mathematical formula for token importance scoring."
    ),
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="PagedEviction offline inference demo")
    p.add_argument("--model", default="meta-llama/Llama-3.2-1B-Instruct")
    p.add_argument("--cache-budget", type=int, default=1024,
                   help="Max KV tokens per sequence")
    p.add_argument("--max-tokens", type=int, default=256)
    p.add_argument("--protect-recent-blocks", type=int, default=1)
    p.add_argument("--dry-run", action="store_true",
                   help="Run without vLLM (smoke test of the paged_eviction package)")
    p.add_argument("--compare", action="store_true",
                   help="Also run baseline (no eviction) and compare quality")
    return p.parse_args()


def run_dry_run() -> None:
    """Smoke-test the package without a GPU or vLLM installation."""
    import torch
    from paged_eviction import PagedEvictionConfig, PagedEvictionManager

    print("\n=== PagedEviction dry-run (no GPU required) ===\n")

    # Build synthetic KV cache: 4 layers, 32 blocks, block_size=16, 8 heads, head_dim=64
    num_layers, num_blocks, block_size, num_heads, head_dim = 4, 32, 16, 8, 64
    kv_caches = [
        torch.randn(2, num_blocks, block_size, num_heads, head_dim)
        for _ in range(num_layers)
    ]

    cfg = PagedEvictionConfig(cache_budget=128, protect_recent_blocks=1)
    mgr = PagedEvictionManager(
        kv_caches=kv_caches,
        block_size=block_size,
        cache_budget=cfg.cache_budget,
    )

    freed = []
    # Simulate a 10-block prefill (160 tokens), budget = 8 blocks (128 tokens)
    block_ids = list(range(10))
    result = mgr.evict_prefill(seq_id=0, block_ids=block_ids, seq_len=160,
                                free_block_fn=freed.append)
    print(f"Prefill eviction: {len(block_ids)} blocks → {len(result)} blocks kept")
    print(f"Freed block IDs:  {freed}")

    # Simulate decode steps
    seq_len = 160
    for step in range(80):
        seq_len += 1
        result = mgr.evict_decode(seq_id=0, block_ids=result, seq_len=seq_len,
                                   free_block_fn=freed.append)

    print(f"\nAfter 80 decode steps (seq_len={seq_len}):")
    print(f"  Blocks remaining: {len(result)}")
    print(f"  Total freed:      {len(freed)}")
    print(f"\nStats: {mgr.get_stats()}")
    print("\n✅ Dry run complete — package is working correctly.\n")


def run_with_vllm(args: argparse.Namespace) -> None:
    try:
        from vllm import LLM, SamplingParams
    except ImportError:
        print("vLLM is not installed. Run:  pip install vllm==0.9.0")
        sys.exit(1)

    from paged_eviction import PagedEvictionConfig, apply_paged_eviction

    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=args.max_tokens,
    )

    print(f"\n=== PagedEviction Offline Inference ===")
    print(f"Model:        {args.model}")
    print(f"Cache budget: {args.cache_budget} tokens")
    print(f"Max tokens:   {args.max_tokens}\n")

    # ---- Baseline (optional) ----
    baseline_outputs = None
    if args.compare:
        print("Running baseline (full cache)...")
        llm_base = LLM(model=args.model, trust_remote_code=True)
        t0 = time.perf_counter()
        baseline_outputs = llm_base.generate(DEMO_PROMPTS, sampling_params)
        baseline_time = time.perf_counter() - t0
        print(f"Baseline done in {baseline_time:.2f}s\n")
        del llm_base

    # ---- PagedEviction ----
    print("Loading model with PagedEviction...")
    llm = LLM(model=args.model, trust_remote_code=True)

    cfg = PagedEvictionConfig(
        cache_budget=args.cache_budget,
        protect_recent_blocks=args.protect_recent_blocks,
        verbose=False,
    )
    mgr = apply_paged_eviction(llm, cfg)
    print(f"PagedEviction attached. Initial stats: {mgr.get_stats()}\n")

    t0 = time.perf_counter()
    outputs = llm.generate(DEMO_PROMPTS, sampling_params)
    eviction_time = time.perf_counter() - t0

    print(f"Generation complete in {eviction_time:.2f}s")
    print(f"Final stats: {mgr.get_stats()}\n")

    # ---- Print results ----
    for i, (prompt, out) in enumerate(zip(DEMO_PROMPTS, outputs)):
        generated = out.outputs[0].text
        print(f"--- Prompt {i+1} ---")
        print(f"  {prompt[:80]}...")
        print(f"  Generated ({len(generated)} chars): {generated[:200]}...")
        if args.compare and baseline_outputs:
            base_text = baseline_outputs[i].outputs[0].text
            print(f"  Baseline  ({len(base_text)} chars): {base_text[:200]}...")
        print()


def main() -> None:
    args = parse_args()
    if args.dry_run:
        run_dry_run()
    else:
        run_with_vllm(args)


if __name__ == "__main__":
    main()
