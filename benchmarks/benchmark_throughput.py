"""
Benchmark: throughput and latency, replicating Table / Figure 3 from the paper.

Measures tokens/sec and TPOT across cache budgets [256, 512, 1024, 2048, 4096]
for a given model.

Usage
-----
python benchmarks/benchmark_throughput.py \
    --model meta-llama/Llama-3.2-1B-Instruct \
    --cache-budgets 256 512 1024 2048 4096 \
    --input-len 1024 \
    --output-len 256 \
    --batch-size 8

Output is a CSV saved to benchmarks/results_<model_shortname>.csv
"""

import argparse
import csv
import os
import time
from typing import List

BUDGETS_DEFAULT = [256, 512, 1024, 2048, 4096]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--cache-budgets", nargs="+", type=int, default=BUDGETS_DEFAULT)
    p.add_argument("--input-len", type=int, default=1024)
    p.add_argument("--output-len", type=int, default=256)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--output-csv", default=None)
    p.add_argument("--protect-recent-blocks", type=int, default=1)
    return p.parse_args()


def make_dummy_prompts(tokenizer, n: int, target_len: int) -> List[str]:
    """Generate prompts of approximately `target_len` tokens."""
    token = "hello "
    # Approximate: most tokenisers split "hello " to ~2 tokens
    words_needed = target_len // 2
    base = token * words_needed
    return [base] * n


def benchmark_one(llm, prompts, sampling_params, label: str) -> dict:
    import torch
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    outputs = llm.generate(prompts, sampling_params)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    total_in = sum(len(o.prompt_token_ids) for o in outputs)
    total_out = sum(sum(len(x.token_ids) for x in o.outputs) for o in outputs)
    total_tokens = total_in + total_out
    throughput = total_tokens / elapsed
    tpot_ms = (elapsed / total_out * 1000) if total_out > 0 else float("inf")

    print(
        f"  [{label}] throughput={throughput:.1f} tok/s  "
        f"TPOT={tpot_ms:.2f} ms  total_tokens={total_tokens}"
    )
    return {
        "label": label,
        "throughput_tok_s": round(throughput, 2),
        "tpot_ms": round(tpot_ms, 3),
        "total_tokens": total_tokens,
        "elapsed_s": round(elapsed, 3),
    }


def main():
    args = parse_args()

    try:
        from vllm import LLM, SamplingParams
        from transformers import AutoTokenizer
        from paged_eviction import PagedEvictionConfig, apply_paged_eviction
    except ImportError as e:
        print(f"Import error: {e}\nInstall: pip install vllm==0.9.0 transformers")
        return

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    prompts = make_dummy_prompts(tokenizer, args.batch_size, args.input_len)
    sampling_params = SamplingParams(temperature=0.0, max_tokens=args.output_len)

    results = []

    # --- Full cache baseline ---
    print(f"\n[Baseline] Full cache (no eviction)")
    llm_base = LLM(model=args.model, trust_remote_code=True)
    base_result = benchmark_one(llm_base, prompts, sampling_params, "FullCache")
    base_result["cache_budget"] = -1
    results.append(base_result)
    del llm_base

    # --- PagedEviction at each budget ---
    for budget in args.cache_budgets:
        print(f"\n[PagedEviction] cache_budget={budget}")
        llm = LLM(model=args.model, trust_remote_code=True)
        cfg = PagedEvictionConfig(
            cache_budget=budget,
            protect_recent_blocks=args.protect_recent_blocks,
        )
        try:
            mgr = apply_paged_eviction(llm, cfg)
            r = benchmark_one(llm, prompts, sampling_params, f"PagedEviction_{budget}")
            r["cache_budget"] = budget
            r["eviction_stats"] = str(mgr.get_stats())
            results.append(r)
        except Exception as e:
            print(f"  ERROR: {e}")
        finally:
            del llm

    # --- Save CSV ---
    model_short = args.model.split("/")[-1].replace("-", "_")
    out_path = args.output_csv or f"benchmarks/results_{model_short}.csv"
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fields = ["label", "cache_budget", "throughput_tok_s", "tpot_ms",
              "total_tokens", "elapsed_s"]
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)

    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()
