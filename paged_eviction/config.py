"""Configuration for PagedEviction."""

from __future__ import annotations
from dataclasses import dataclass, field


@dataclass
class PagedEvictionConfig:
    """
    Configuration for the PagedEviction KV cache pruning strategy.

    Attributes
    ----------
    cache_budget : int
        Maximum number of KV cache tokens to retain per sequence.
        Sequences longer than this will have their least-important blocks evicted.
        Default: 1024 (matches paper's best accuracy/throughput tradeoff).

    protect_recent_blocks : int
        Number of most-recent blocks that are **never** candidates for eviction.
        Keeps the "sliding window" of recent context always intact.
        Minimum: 1 (always protect the block currently being written).
        Default: 1.

    evict_mode : str
        Granularity of importance scoring:
        - "block"  : Score computed as mean over all tokens in a block (default).
                     This is the paper's recommended mode for decode phase.
        - "token"  : Reserved for future per-token eviction experiments.

    verbose : bool
        Enable detailed per-eviction debug logging.  Default: False.

    Example
    -------
    >>> cfg = PagedEvictionConfig(cache_budget=512, protect_recent_blocks=2)
    """

    cache_budget: int = 1024
    protect_recent_blocks: int = 1
    evict_mode: str = "block"
    verbose: bool = False

    def __post_init__(self) -> None:
        if self.cache_budget <= 0:
            raise ValueError("cache_budget must be a positive integer.")
        if self.protect_recent_blocks < 1:
            raise ValueError("protect_recent_blocks must be >= 1.")
        if self.evict_mode not in ("block", "token"):
            raise ValueError("evict_mode must be 'block' or 'token'.")
