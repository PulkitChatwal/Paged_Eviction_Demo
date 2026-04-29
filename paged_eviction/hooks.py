"""
vLLM Integration Hooks for PagedEviction.

Design principle
----------------
We never patch classes at import time (which breaks due to Python's module
cache).  Instead, every public function here patches a *live object* returned
by LLM() **after** it has been fully initialised.

Supported engines
-----------------
* vLLM V1 engine  (default in vLLM ≥ 0.8)  — vllm.v1.*
* vLLM V0 engine  (legacy, via VLLM_USE_V1=0)

Call ``apply_paged_eviction(llm, ...)`` and everything is wired up automatically.
"""

from __future__ import annotations

import logging
import types
from typing import Any, Dict, List, Optional

import torch

from .config import PagedEvictionConfig
from .manager import PagedEvictionManager

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def apply_paged_eviction(llm: Any, config: PagedEvictionConfig) -> PagedEvictionManager:
    """
    Attach PagedEviction to a live ``vllm.LLM`` (or ``AsyncLLMEngine``) instance.

    Parameters
    ----------
    llm:    A fully-initialised ``vllm.LLM`` object.
    config: Eviction configuration.

    Returns
    -------
    The ``PagedEvictionManager`` that has been attached.  You can inspect its
    ``.get_stats()`` at any time.

    Example
    -------
    >>> from vllm import LLM, SamplingParams
    >>> from paged_eviction import PagedEvictionConfig, apply_paged_eviction
    >>>
    >>> llm = LLM(model="meta-llama/Llama-3.2-1B-Instruct")
    >>> cfg = PagedEvictionConfig(cache_budget=1024)
    >>> mgr = apply_paged_eviction(llm, cfg)
    >>> outputs = llm.generate(prompts, SamplingParams(max_tokens=512))
    """
    engine = _get_engine(llm)
    kv_caches = _get_kv_caches(engine)
    block_size = _get_block_size(engine)

    if not kv_caches:
        raise RuntimeError(
            "PagedEviction: could not locate KV caches inside the engine. "
            "Make sure the model has been loaded (call LLM() first)."
        )

    effective_budget = config.cache_budget
    if effective_budget <= 0:
        raise ValueError("cache_budget must be a positive integer.")

    mgr = PagedEvictionManager(
        kv_caches=kv_caches,
        block_size=block_size,
        cache_budget=effective_budget,
        protect_recent_blocks=config.protect_recent_blocks,
    )

    # Detect engine version and wire up the appropriate hooks
    if _is_v1_engine(engine):
        logger.info("PagedEviction: detected vLLM V1 engine — attaching V1 hooks")
        _attach_v1_hooks(engine, mgr, config)
    else:
        logger.info("PagedEviction: detected vLLM V0 engine — attaching V0 hooks")
        _attach_v0_hooks(engine, mgr, config)

    logger.info(
        "PagedEviction active: cache_budget=%d, block_size=%d",
        effective_budget, block_size,
    )
    return mgr


# ---------------------------------------------------------------------------
# Engine / KV-cache discovery
# ---------------------------------------------------------------------------

def _get_engine(llm: Any) -> Any:
    """Unwrap LLM → underlying engine object."""
    # vllm.LLM wraps an LLMEngine (V0) or uses V1 internals
    if hasattr(llm, "llm_engine"):
        return llm.llm_engine
    if hasattr(llm, "_engine"):
        return llm._engine
    return llm  # already an engine


def _is_v1_engine(engine: Any) -> bool:
    module = type(engine).__module__
    return "v1" in module or hasattr(engine, "model_executor")


def _get_kv_caches(engine: Any) -> List[torch.Tensor]:
    """
    Walk the engine object graph to find the KV cache tensors.

    Returns a list of tensors, one per transformer layer.
    Each tensor shape: [2, num_blocks, block_size, num_heads, head_dim]
    """
    # --- V1 path ---
    # engine.model_executor.driver_worker.worker.model_runner.kv_cache
    for attr_path in [
        "model_executor.driver_worker.worker.model_runner.kv_cache",
        "model_executor.driver_worker.model_runner.kv_cache",
        "driver_worker.worker.model_runner.kv_cache",
        "driver_worker.model_runner.kv_cache",
    ]:
        kv = _deep_getattr(engine, attr_path)
        if kv is not None and isinstance(kv, (list, tuple)) and len(kv) > 0:
            return list(kv)

    # --- V0 path ---
    # engine.workers[0].model_runner.kv_cache
    if hasattr(engine, "workers") and engine.workers:
        worker = engine.workers[0]
        for attr in ["model_runner.kv_cache", "cache_engine[0].gpu_cache"]:
            kv = _deep_getattr(worker, attr)
            if kv is not None and isinstance(kv, (list, tuple)) and len(kv) > 0:
                return list(kv)

    # Fallback: try cache_engine directly
    if hasattr(engine, "cache_engine"):
        ce = engine.cache_engine
        if isinstance(ce, list):
            ce = ce[0]
        if hasattr(ce, "gpu_cache"):
            return list(ce.gpu_cache)

    return []


def _get_block_size(engine: Any) -> int:
    """Extract block_size from engine config."""
    for attr_path in [
        "cache_config.block_size",
        "vllm_config.cache_config.block_size",
        "scheduler_config.block_size",          # some versions
    ]:
        v = _deep_getattr(engine, attr_path)
        if isinstance(v, int) and v > 0:
            return v
    # fallback: infer from KV cache shape
    kv = _get_kv_caches(engine)
    if kv:
        # shape [2, num_blocks, block_size, num_heads, head_dim]
        return kv[0].shape[2]
    return 16  # vLLM default


def _get_block_manager(engine: Any) -> Optional[Any]:
    """Return the scheduler's block manager object."""
    for attr_path in [
        "scheduler.block_manager",
        "scheduler[0].block_manager",
        "block_manager",
    ]:
        bm = _deep_getattr(engine, attr_path)
        if bm is not None:
            return bm
    return None


def _get_scheduler(engine: Any) -> Optional[Any]:
    sched = getattr(engine, "scheduler", None)
    if isinstance(sched, list):
        sched = sched[0] if sched else None
    return sched


# ---------------------------------------------------------------------------
# V1 engine hooks
# ---------------------------------------------------------------------------

def _attach_v1_hooks(engine: Any, mgr: PagedEvictionManager, config: PagedEvictionConfig) -> None:
    """
    In the V1 engine the main loop is ``LLMEngine.step()`` which calls
    ``model_executor.execute_model()``.  We wrap ``step()`` to apply eviction
    logic before / after the model runs.
    """
    original_step = engine.step.__func__ if hasattr(engine.step, "__func__") else engine.step

    def _step_with_eviction(self_engine, *args, **kwargs):
        result = original_step(self_engine, *args, **kwargs)
        _v1_post_step(self_engine, mgr)
        return result

    engine.step = types.MethodType(_step_with_eviction, engine)

    # Also wire up sequence finish cleanup
    _wrap_v1_finish_callback(engine, mgr)


def _v1_post_step(engine: Any, mgr: PagedEvictionManager) -> None:
    """
    After each V1 step, iterate running requests and apply eviction.
    """
    scheduler = _get_scheduler(engine)
    if scheduler is None:
        return

    # V1 scheduler keeps running requests in scheduler.requests (dict[str, Request])
    requests = getattr(scheduler, "requests", {})
    if not requests:
        return

    kv_cache_manager = getattr(scheduler, "kv_cache_manager", None)

    for req_id, req in list(requests.items()):
        seq_len = _v1_get_seq_len(req)
        if seq_len <= 0:
            continue

        block_ids = _v1_get_block_ids(req, kv_cache_manager)
        if not block_ids:
            continue

        seq_id = hash(req_id)  # use hash as numeric id

        def free_block(blk_id, _kv_mgr=kv_cache_manager, _req=req):
            _v1_free_block(blk_id, _kv_mgr, _req)

        is_prefill_complete = _v1_is_prefill_complete(req)

        if is_prefill_complete and not mgr._seq_state.get(seq_id, _Sentinel()).prefill_evicted:
            new_block_ids = mgr.evict_prefill(seq_id, block_ids, seq_len, free_block)
            _v1_set_block_ids(req, kv_cache_manager, new_block_ids)
        elif is_prefill_complete:
            new_block_ids = mgr.evict_decode(seq_id, block_ids, seq_len, free_block)
            if new_block_ids != block_ids:
                _v1_set_block_ids(req, kv_cache_manager, new_block_ids)


def _v1_get_seq_len(req: Any) -> int:
    for attr in ["num_computed_tokens", "num_prompt_tokens", "seq_len"]:
        v = getattr(req, attr, None)
        if isinstance(v, int):
            return v
    return 0


def _v1_is_prefill_complete(req: Any) -> bool:
    # In V1, a request transitions from PREFILL to DECODE
    status = getattr(req, "status", None)
    if status is not None:
        return str(status) in {"RUNNING", "DECODE", "2", "RequestStatus.RUNNING"}
    # Fallback: if num_generated_tokens > 0
    return getattr(req, "num_generated_tokens", 0) > 0


def _v1_get_block_ids(req: Any, kv_cache_manager: Any) -> List[int]:
    """Extract physical block IDs for this request."""
    # Try direct block_table attribute on request
    bt = getattr(req, "block_table", None)
    if bt is not None:
        if hasattr(bt, "get_physical_block_ids"):
            return list(bt.get_physical_block_ids())
        if hasattr(bt, "physical_block_ids"):
            return list(bt.physical_block_ids)
        if isinstance(bt, (list, tuple)):
            return [int(x) for x in bt if x >= 0]

    # Try kv_cache_manager
    if kv_cache_manager is not None:
        for attr in ["block_table", "get_block_table"]:
            fn = getattr(kv_cache_manager, attr, None)
            if callable(fn):
                try:
                    result = fn(req)
                    if isinstance(result, (list, tuple)):
                        return [int(x) for x in result if x >= 0]
                except Exception:
                    pass

    return []


def _v1_set_block_ids(req: Any, kv_cache_manager: Any, new_block_ids: List[int]) -> None:
    """Update the block table after eviction."""
    bt = getattr(req, "block_table", None)
    if bt is not None:
        if hasattr(bt, "physical_block_ids"):
            try:
                bt.physical_block_ids = new_block_ids
                return
            except Exception:
                pass

    logger.debug("PagedEviction: could not update block table for req %s", req)


def _v1_free_block(blk_id: int, kv_cache_manager: Any, req: Any) -> None:
    """Release a physical block back to the V1 KV cache manager."""
    if kv_cache_manager is None:
        return
    for method in ["free_block", "free", "release_block"]:
        fn = getattr(kv_cache_manager, method, None)
        if callable(fn):
            try:
                fn(blk_id)
                return
            except TypeError:
                try:
                    fn(req, blk_id)
                    return
                except Exception:
                    pass
            except Exception:
                pass


def _wrap_v1_finish_callback(engine: Any, mgr: PagedEvictionManager) -> None:
    """Hook into request completion to clean up eviction state."""
    scheduler = _get_scheduler(engine)
    if scheduler is None:
        return

    orig_finish = getattr(scheduler, "finish_requests", None)
    if orig_finish is None:
        return

    def _finish_with_cleanup(req_ids, *args, **kwargs):
        for rid in (req_ids if isinstance(req_ids, list) else [req_ids]):
            mgr.remove_sequence(hash(rid))
        return orig_finish(req_ids, *args, **kwargs)

    scheduler.finish_requests = _finish_with_cleanup


# ---------------------------------------------------------------------------
# V0 engine hooks
# ---------------------------------------------------------------------------

def _attach_v0_hooks(engine: Any, mgr: PagedEvictionManager, config: PagedEvictionConfig) -> None:
    """
    In the V0 engine, ``LLMEngine.step()`` calls the scheduler then
    ``_run_workers('execute_model', ...)`.  We wrap ``step()`` similarly.
    """
    original_step = engine.step.__func__ if hasattr(engine.step, "__func__") else engine.step

    def _step_with_eviction_v0(self_engine, *args, **kwargs):
        result = original_step(self_engine, *args, **kwargs)
        _v0_post_step(self_engine, mgr)
        return result

    engine.step = types.MethodType(_step_with_eviction_v0, engine)


def _v0_post_step(engine: Any, mgr: PagedEvictionManager) -> None:
    scheduler = _get_scheduler(engine)
    if scheduler is None:
        return

    bm = getattr(scheduler, "block_manager", None)
    if bm is None:
        return

    running_seqs = getattr(scheduler, "running", [])
    for seq_group in running_seqs:
        for seq in seq_group.get_seqs():
            seq_id = seq.seq_id
            seq_len = seq.get_len()

            block_ids = _v0_get_block_ids(bm, seq_id)
            if not block_ids:
                continue

            def free_block(blk_id, _bm=bm):
                _v0_free_block(blk_id, _bm)

            state = mgr._seq_state.get(seq_id)
            is_prefill = seq.is_prefill() if hasattr(seq, "is_prefill") else False

            if not is_prefill and (state is None or not state.prefill_evicted):
                new_ids = mgr.evict_prefill(seq_id, block_ids, seq_len, free_block)
                _v0_set_block_ids(bm, seq_id, block_ids, new_ids)
            elif not is_prefill:
                new_ids = mgr.evict_decode(seq_id, block_ids, seq_len, free_block)
                if new_ids != block_ids:
                    _v0_set_block_ids(bm, seq_id, block_ids, new_ids)
            else:
                # Still in prefill — just register
                mgr.register_sequence(seq_id)


def _v0_get_block_ids(block_manager: Any, seq_id: int) -> List[int]:
    block_tables = getattr(block_manager, "block_tables", {})
    blocks = block_tables.get(seq_id, [])
    return [b.block_number if hasattr(b, "block_number") else int(b) for b in blocks]


def _v0_free_block(blk_id: int, block_manager: Any) -> None:
    gpu_alloc = getattr(block_manager, "gpu_allocator", None)
    if gpu_alloc and hasattr(gpu_alloc, "free"):
        block_tables = getattr(block_manager, "block_tables", {})
        # find the PhysicalTokenBlock object
        for blocks in block_tables.values():
            for b in blocks:
                if (b.block_number if hasattr(b, "block_number") else b) == blk_id:
                    try:
                        gpu_alloc.free(b)
                    except Exception as e:
                        logger.debug("free block error: %s", e)
                    return


def _v0_set_block_ids(
    block_manager: Any, seq_id: int, old_ids: List[int], new_ids: List[int]
) -> None:
    block_tables = getattr(block_manager, "block_tables", {})
    if seq_id not in block_tables:
        return
    old_blocks = block_tables[seq_id]
    evicted_set = set(old_ids) - set(new_ids)
    block_tables[seq_id] = [
        b for b in old_blocks
        if (b.block_number if hasattr(b, "block_number") else b) not in evicted_set
    ]


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def _deep_getattr(obj: Any, path: str) -> Any:
    """Safely traverse dotted attribute path, return None on failure."""
    for attr in path.split("."):
        # Handle indexing like "scheduler[0]"
        if "[" in attr:
            name, idx_str = attr.split("[", 1)
            idx = int(idx_str.rstrip("]"))
            obj = getattr(obj, name, None)
            if obj is None:
                return None
            try:
                obj = obj[idx]
            except (IndexError, TypeError):
                return None
        else:
            obj = getattr(obj, attr, None)
        if obj is None:
            return None
    return obj


class _Sentinel:
    """Dummy object so .prefill_evicted lookup doesn't crash on missing state."""
    prefill_evicted = False
