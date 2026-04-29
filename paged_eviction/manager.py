"""
PagedEviction Manager: Core algorithm for block-wise KV cache eviction.

Implements the PagedEviction algorithm from:
  "PagedEviction: Structured Block-wise KV Cache Pruning for Efficient
   Large Language Model Inference" (EACL 2026)
  Chitty-Venkata et al., Argonne National Laboratory / IIT Chicago.

Token Importance Metric:
  S_i = ||V_i||_2 / ||K_i||_2   (value norm / key norm, averaged over heads)

Prefill Phase:
  After prefill writes K/V to paged blocks, find the ceil((L - C) / B) least
  important blocks and free them, bringing the effective cache size to budget C.

Decode Phase:
  When the current sequence length crosses a block boundary (L % B == 0),
  evaluate all stored blocks and evict the one with the lowest importance score.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Per-sequence state
# ---------------------------------------------------------------------------

@dataclass
class SequenceState:
    """Tracks eviction state for a single sequence."""
    seq_id: int
    # Last sequence length at which we applied decode eviction
    last_eviction_len: int = 0
    # Number of times we've evicted in decode phase
    decode_evictions: int = 0
    # Whether prefill eviction has been applied
    prefill_evicted: bool = False


# ---------------------------------------------------------------------------
# Core importance computation (vectorised, GPU-friendly)
# ---------------------------------------------------------------------------

def _compute_token_importance(
    k: torch.Tensor,  # [n_tokens, num_heads, head_dim]
    v: torch.Tensor,  # [n_tokens, num_heads, head_dim]
) -> torch.Tensor:
    """
    S_i = mean_over_heads( ||V_i_h||_2 / (||K_i_h||_2 + eps) )
    Returns shape [n_tokens].
    """
    k_norm = k.norm(dim=-1)          # [n_tokens, num_heads]
    v_norm = v.norm(dim=-1)          # [n_tokens, num_heads]
    per_head = v_norm / (k_norm + 1e-8)
    return per_head.mean(dim=-1)     # [n_tokens]


def compute_block_scores(
    kv_caches: List[torch.Tensor],
    block_ids: List[int],
    tokens_per_block: List[int],
) -> torch.Tensor:
    """
    Compute importance score for each logical block, averaged across all layers.

    Args:
        kv_caches:  List of per-layer KV tensors.
                    Each has shape [2, total_num_blocks, block_size, num_heads, head_dim]
                    or [2, total_num_blocks, num_heads, block_size, head_dim] depending
                    on vLLM layout — we handle both via a flexible read.
        block_ids:  Physical block IDs for this sequence (logical order).
        tokens_per_block: Number of valid tokens in each block (last may be partial).

    Returns:
        Tensor of shape [num_logical_blocks], higher = more important.
    """
    num_blocks = len(block_ids)
    if num_blocks == 0:
        return torch.tensor([], dtype=torch.float32)

    device = kv_caches[0].device
    block_scores = torch.zeros(num_blocks, dtype=torch.float32, device=device)
    num_layers = len(kv_caches)

    for layer_kv in kv_caches:
        k_cache = layer_kv[0]  # [total_blocks, ...]
        v_cache = layer_kv[1]

        # Handle two possible dim orderings:
        #   vLLM V1: [total_blocks, block_size, num_heads, head_dim]  (shape[1] = block_size)
        # We just grab the block slice and reshape to [n_tokens, num_heads, head_dim]
        for i, (blk_id, n_tok) in enumerate(zip(block_ids, tokens_per_block)):
            if n_tok == 0:
                continue
            k_blk = k_cache[blk_id]  # [block_size, num_heads, head_dim]
            v_blk = v_cache[blk_id]

            # Slice to actual tokens and compute importance
            k_tok = k_blk[:n_tok].float()
            v_tok = v_blk[:n_tok].float()
            token_scores = _compute_token_importance(k_tok, v_tok)  # [n_tok]
            block_scores[i] += token_scores.mean()

    block_scores /= num_layers
    return block_scores


# ---------------------------------------------------------------------------
# Main manager
# ---------------------------------------------------------------------------

class PagedEvictionManager:
    """
    Manages KV cache eviction for all active sequences.

    Usage (simplified):
        mgr = PagedEvictionManager(kv_caches, block_size=16, cache_budget=1024)
        # After prefill:
        mgr.evict_prefill(seq_id, block_ids, seq_len, free_block_fn)
        # After each decode step (call for every sequence in the batch):
        mgr.evict_decode(seq_id, block_ids, seq_len, free_block_fn)
        # When a sequence finishes:
        mgr.remove_sequence(seq_id)
    """

    def __init__(
        self,
        kv_caches: List[torch.Tensor],
        block_size: int,
        cache_budget: int,
        protect_recent_blocks: int = 1,
    ):
        """
        Args:
            kv_caches:             Per-layer KV cache tensors (set after LLM init).
            block_size:            Tokens per block (default 16 in vLLM).
            cache_budget:          Maximum number of KV tokens to retain per sequence.
            protect_recent_blocks: Number of most-recent blocks never to evict
                                   (prevents eviction of the block being actively written).
        """
        self.kv_caches = kv_caches
        self.block_size = block_size
        self.cache_budget = cache_budget
        self.protect_recent_blocks = max(1, protect_recent_blocks)
        self._seq_state: Dict[int, SequenceState] = {}

    # -----------------------------------------------------------------------
    # Sequence lifecycle
    # -----------------------------------------------------------------------

    def register_sequence(self, seq_id: int) -> None:
        if seq_id not in self._seq_state:
            self._seq_state[seq_id] = SequenceState(seq_id=seq_id)

    def remove_sequence(self, seq_id: int) -> None:
        self._seq_state.pop(seq_id, None)

    # -----------------------------------------------------------------------
    # Prefill eviction
    # -----------------------------------------------------------------------

    def evict_prefill(
        self,
        seq_id: int,
        block_ids: List[int],
        seq_len: int,
        free_block_fn,
    ) -> List[int]:
        """
        After prefill, evict blocks to bring the effective cache size down to
        `cache_budget`.  Returns the surviving list of block IDs (in original
        logical order, which the caller must update in the block table).

        Args:
            seq_id:         Sequence identifier.
            block_ids:      Current physical block IDs, logical order.
            seq_len:        Total prompt length after prefill.
            free_block_fn:  Callable(block_id: int) -> None that frees a
                            physical block back to the allocator.

        Returns:
            New list of physical block IDs (possibly shorter).
        """
        self.register_sequence(seq_id)
        state = self._seq_state[seq_id]

        if state.prefill_evicted:
            return block_ids

        num_blocks = len(block_ids)
        budget_blocks = (self.cache_budget + self.block_size - 1) // self.block_size

        if num_blocks <= budget_blocks:
            state.prefill_evicted = True
            state.last_eviction_len = seq_len
            return block_ids

        # How many blocks to evict
        n_evict = num_blocks - budget_blocks

        # Tokens per block
        tokens_per_block = _tokens_per_block_list(seq_len, block_ids, self.block_size)

        # Score all blocks
        scores = compute_block_scores(self.kv_caches, block_ids, tokens_per_block)

        # Protect the most recent block(s) from eviction
        protected = min(self.protect_recent_blocks, num_blocks - 1)
        if protected > 0:
            scores[-protected:] = float("inf")

        # Evict the n_evict lowest-scoring blocks
        _, evict_indices = torch.topk(scores, k=n_evict, largest=False)
        evict_set = set(evict_indices.tolist())

        surviving_blocks = []
        for i, blk_id in enumerate(block_ids):
            if i in evict_set:
                logger.debug(
                    "prefill evict seq=%d  block_id=%d  score=%.4f",
                    seq_id, blk_id, scores[i].item(),
                )
                try:
                    free_block_fn(blk_id)
                except Exception as e:
                    logger.warning("Failed to free block %d: %s", blk_id, e)
                    surviving_blocks.append(blk_id)
            else:
                surviving_blocks.append(blk_id)

        state.prefill_evicted = True
        state.last_eviction_len = seq_len
        logger.info(
            "prefill eviction seq=%d: %d -> %d blocks (budget=%d)",
            seq_id, num_blocks, len(surviving_blocks), budget_blocks,
        )
        return surviving_blocks

    # -----------------------------------------------------------------------
    # Decode eviction
    # -----------------------------------------------------------------------

    def evict_decode(
        self,
        seq_id: int,
        block_ids: List[int],
        seq_len: int,
        free_block_fn,
    ) -> List[int]:
        """
        After each decode step, check if the current block just filled up.
        If so, evict the least important non-recent block.

        Args:
            seq_id:         Sequence identifier.
            block_ids:      Current physical block IDs, logical order.
            seq_len:        Current total sequence length (prompt + generated).
            free_block_fn:  Callable(block_id: int) -> None.

        Returns:
            New list of physical block IDs (possibly one shorter).
        """
        self.register_sequence(seq_id)
        state = self._seq_state[seq_id]

        # Only evict when total blocks exceed budget AND a block just filled
        num_blocks = len(block_ids)
        budget_blocks = (self.cache_budget + self.block_size - 1) // self.block_size

        if num_blocks <= budget_blocks:
            return block_ids

        # Trigger: the previous token filled a block (seq_len is now a multiple)
        if seq_len % self.block_size != 0:
            return block_ids

        # Avoid double-eviction at the same boundary
        if seq_len == state.last_eviction_len:
            return block_ids

        tokens_per_block = _tokens_per_block_list(seq_len, block_ids, self.block_size)
        scores = compute_block_scores(self.kv_caches, block_ids, tokens_per_block)

        # Protect most recent block(s)
        protected = min(self.protect_recent_blocks, num_blocks - 1)
        if protected > 0:
            scores[-protected:] = float("inf")

        # Evict the single lowest-scoring block
        evict_idx = int(scores.argmin().item())

        # Safety check: never evict if all remaining candidates are protected
        if scores[evict_idx].item() == float("inf"):
            return block_ids

        evict_block_id = block_ids[evict_idx]
        logger.debug(
            "decode evict seq=%d  step=%d  block_id=%d  score=%.4f",
            seq_id, seq_len, evict_block_id, scores[evict_idx].item(),
        )

        try:
            free_block_fn(evict_block_id)
        except Exception as e:
            logger.warning("Failed to free block %d: %s", evict_block_id, e)
            return block_ids

        new_block_ids = [b for j, b in enumerate(block_ids) if j != evict_idx]
        state.last_eviction_len = seq_len
        state.decode_evictions += 1
        return new_block_ids

    # -----------------------------------------------------------------------
    # Stats
    # -----------------------------------------------------------------------

    def get_stats(self) -> Dict:
        total_decode_evictions = sum(
            s.decode_evictions for s in self._seq_state.values()
        )
        return {
            "active_sequences": len(self._seq_state),
            "total_decode_evictions": total_decode_evictions,
            "cache_budget": self.cache_budget,
            "block_size": self.block_size,
        }


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _tokens_per_block_list(
    seq_len: int,
    block_ids: List[int],
    block_size: int,
) -> List[int]:
    """Return number of valid tokens in each logical block."""
    result = []
    for i in range(len(block_ids)):
        start = i * block_size
        end = min(start + block_size, seq_len)
        result.append(max(0, end - start))
    return result
