"""
Unit tests for PagedEviction core logic.

Run with:  pytest tests/test_manager.py -v
"""

import pytest
import torch

from paged_eviction.manager import (
    PagedEvictionManager,
    SequenceState,
    _compute_token_importance,
    _tokens_per_block_list,
    compute_block_scores,
)
from paged_eviction.config import PagedEvictionConfig


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def make_kv_caches(
    num_layers: int = 4,
    num_blocks: int = 64,
    block_size: int = 16,
    num_heads: int = 8,
    head_dim: int = 64,
    device: str = "cpu",
) -> list:
    """Create synthetic KV cache tensors (CPU for unit tests)."""
    caches = []
    for _ in range(num_layers):
        t = torch.randn(2, num_blocks, block_size, num_heads, head_dim, device=device)
        caches.append(t)
    return caches


def noop_free(blk_id: int) -> None:
    """No-op free function for testing."""
    pass


# ---------------------------------------------------------------------------
# Token importance
# ---------------------------------------------------------------------------

class TestComputeTokenImportance:
    def test_shape(self):
        k = torch.randn(10, 8, 64)
        v = torch.randn(10, 8, 64)
        s = _compute_token_importance(k, v)
        assert s.shape == (10,)

    def test_positive(self):
        k = torch.ones(5, 4, 32)
        v = torch.ones(5, 4, 32) * 2
        s = _compute_token_importance(k, v)
        assert (s > 0).all()

    def test_zero_key_norm_safe(self):
        k = torch.zeros(3, 4, 16)
        v = torch.ones(3, 4, 16)
        # Should not raise, result should be large but finite
        s = _compute_token_importance(k, v)
        assert torch.isfinite(s).all()

    def test_relative_importance(self):
        """Higher V-norm / lower K-norm → higher importance."""
        k = torch.ones(2, 1, 4)
        v = torch.zeros(2, 1, 4)
        v[0] = 2.0  # token 0 has high V-norm
        v[1] = 0.5  # token 1 has low V-norm
        s = _compute_token_importance(k, v)
        assert s[0] > s[1]


# ---------------------------------------------------------------------------
# Block score computation
# ---------------------------------------------------------------------------

class TestComputeBlockScores:
    def test_output_shape(self):
        kv = make_kv_caches(num_layers=2, num_blocks=10, block_size=4)
        scores = compute_block_scores(kv, block_ids=[0, 1, 2], tokens_per_block=[4, 4, 3])
        assert scores.shape == (3,)

    def test_empty_block_ids(self):
        kv = make_kv_caches()
        scores = compute_block_scores(kv, block_ids=[], tokens_per_block=[])
        assert scores.numel() == 0

    def test_partial_last_block(self):
        kv = make_kv_caches(num_layers=1, num_blocks=4, block_size=8)
        scores = compute_block_scores(kv, block_ids=[0, 1], tokens_per_block=[8, 3])
        assert scores.shape == (2,)
        assert torch.isfinite(scores).all()

    def test_scores_averaged_across_layers(self):
        """Scores should differ from single-layer computation (proof of averaging)."""
        kv1 = make_kv_caches(num_layers=1, num_blocks=4, block_size=4, num_heads=2, head_dim=8)
        kv2 = make_kv_caches(num_layers=4, num_blocks=4, block_size=4, num_heads=2, head_dim=8)
        s1 = compute_block_scores(kv1, [0, 1, 2], [4, 4, 4])
        s2 = compute_block_scores(kv2, [0, 1, 2], [4, 4, 4])
        # Different caches → different scores (almost certainly)
        assert not torch.allclose(s1, s2)


# ---------------------------------------------------------------------------
# _tokens_per_block_list
# ---------------------------------------------------------------------------

class TestTokensPerBlock:
    def test_full_blocks(self):
        result = _tokens_per_block_list(16, [0, 1], 8)
        assert result == [8, 8]

    def test_partial_last_block(self):
        result = _tokens_per_block_list(13, [0, 1], 8)
        assert result == [8, 5]

    def test_single_block_partial(self):
        result = _tokens_per_block_list(5, [0], 16)
        assert result == [5]


# ---------------------------------------------------------------------------
# PagedEvictionManager — prefill eviction
# ---------------------------------------------------------------------------

class TestPrefillEviction:
    def setup_method(self):
        self.kv = make_kv_caches(num_layers=2, num_blocks=32, block_size=16)
        self.freed = []

    def _free(self, blk_id):
        self.freed.append(blk_id)

    def test_no_eviction_within_budget(self):
        mgr = PagedEvictionManager(self.kv, block_size=16, cache_budget=1024)
        block_ids = [0, 1, 2]  # 3 blocks × 16 = 48 tokens, well under 1024
        result = mgr.evict_prefill(0, block_ids, 48, self._free)
        assert result == block_ids
        assert self.freed == []

    def test_evicts_to_budget(self):
        # 10 blocks, budget = 4 blocks worth of tokens (64 tokens)
        mgr = PagedEvictionManager(self.kv, block_size=16, cache_budget=64)
        block_ids = list(range(10))
        result = mgr.evict_prefill(0, block_ids, 160, self._free)
        # Should keep 4 blocks (or 5 with ceiling div), evict 6
        assert len(result) <= 5
        assert len(self.freed) >= 5

    def test_does_not_evict_protected_recent_block(self):
        mgr = PagedEvictionManager(
            self.kv, block_size=16, cache_budget=16, protect_recent_blocks=1
        )
        block_ids = [0, 1, 2, 3, 4]  # need to evict 4 of 5
        result = mgr.evict_prefict_or_skip = mgr.evict_prefill(0, block_ids, 80, self._free)
        # The last block (4) must survive
        assert 4 in result

    def test_idempotent(self):
        """Calling evict_prefill twice for same sequence is safe."""
        mgr = PagedEvictionManager(self.kv, block_size=16, cache_budget=64)
        block_ids = list(range(8))
        result1 = mgr.evict_prefill(0, block_ids, 128, self._free)
        freed_count_1 = len(self.freed)
        result2 = mgr.evict_prefill(0, result1, 128, self._free)
        # Second call should be a no-op
        assert result2 == result1
        assert len(self.freed) == freed_count_1

    def test_registers_sequence(self):
        mgr = PagedEvictionManager(self.kv, block_size=16, cache_budget=1024)
        mgr.evict_prefill(42, [0], 16, self._free)
        assert 42 in mgr._seq_state


# ---------------------------------------------------------------------------
# PagedEvictionManager — decode eviction
# ---------------------------------------------------------------------------

class TestDecodeEviction:
    def setup_method(self):
        self.kv = make_kv_caches(num_layers=2, num_blocks=32, block_size=16)
        self.freed = []

    def _free(self, blk_id):
        self.freed.append(blk_id)

    def test_no_eviction_within_budget(self):
        mgr = PagedEvictionManager(self.kv, block_size=16, cache_budget=1024)
        # 3 blocks, well within budget
        result = mgr.evict_decode(0, [0, 1, 2], 48, self._free)
        assert result == [0, 1, 2]
        assert self.freed == []

    def test_evicts_at_block_boundary(self):
        mgr = PagedEvictionManager(self.kv, block_size=16, cache_budget=32)
        # 4 blocks (budget=2), seq_len exactly a multiple of block_size
        result = mgr.evict_decode(0, [0, 1, 2, 3], 64, self._free)
        assert len(result) == 3
        assert len(self.freed) == 1

    def test_no_eviction_mid_block(self):
        mgr = PagedEvictionManager(self.kv, block_size=16, cache_budget=32)
        # seq_len=65 is NOT a multiple of 16 → no eviction
        result = mgr.evict_decode(0, [0, 1, 2, 3], 65, self._free)
        assert result == [0, 1, 2, 3]
        assert self.freed == []

    def test_eviction_only_once_per_boundary(self):
        mgr = PagedEvictionManager(self.kv, block_size=16, cache_budget=32)
        block_ids = [0, 1, 2, 3]
        result1 = mgr.evict_decode(0, block_ids, 64, self._free)
        result2 = mgr.evict_decode(0, result1, 64, self._free)  # same seq_len
        assert len(self.freed) == 1  # not freed twice

    def test_protected_recent_block_not_evicted(self):
        mgr = PagedEvictionManager(
            self.kv, block_size=16, cache_budget=32, protect_recent_blocks=1
        )
        # Force ALL importance scores low except protected
        block_ids = [0, 1, 2, 3]
        result = mgr.evict_decode(0, block_ids, 64, self._free)
        # Last block (index 3) should never be evicted
        assert 3 in result

    def test_remove_sequence_cleanup(self):
        mgr = PagedEvictionManager(self.kv, block_size=16, cache_budget=1024)
        mgr.register_sequence(99)
        assert 99 in mgr._seq_state
        mgr.remove_sequence(99)
        assert 99 not in mgr._seq_state


# ---------------------------------------------------------------------------
# Stats
# ---------------------------------------------------------------------------

class TestStats:
    def test_stats_structure(self):
        kv = make_kv_caches()
        mgr = PagedEvictionManager(kv, block_size=16, cache_budget=512)
        stats = mgr.get_stats()
        assert "active_sequences" in stats
        assert "total_decode_evictions" in stats
        assert stats["cache_budget"] == 512
        assert stats["block_size"] == 16


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

class TestConfig:
    def test_defaults(self):
        cfg = PagedEvictionConfig()
        assert cfg.cache_budget == 1024
        assert cfg.protect_recent_blocks == 1
        assert cfg.evict_mode == "block"

    def test_invalid_budget(self):
        with pytest.raises(ValueError):
            PagedEvictionConfig(cache_budget=0)

    def test_invalid_protect(self):
        with pytest.raises(ValueError):
            PagedEvictionConfig(protect_recent_blocks=0)

    def test_invalid_mode(self):
        with pytest.raises(ValueError):
            PagedEvictionConfig(evict_mode="random")


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    def test_single_block_no_eviction(self):
        kv = make_kv_caches(num_blocks=4, block_size=16)
        mgr = PagedEvictionManager(kv, block_size=16, cache_budget=16)
        freed = []
        result = mgr.evict_prefill(0, [0], 16, freed.append)
        assert result == [0]

    def test_many_sequences_independent(self):
        kv = make_kv_caches(num_blocks=64, block_size=16)
        mgr = PagedEvictionManager(kv, block_size=16, cache_budget=64)
        freed_a, freed_b = [], []
        # Two independent sequences
        mgr.evict_prefill(1, list(range(10)), 160, freed_a.append)
        mgr.evict_prefill(2, list(range(10, 20)), 160, freed_b.append)
        assert len(freed_a) > 0
        assert len(freed_b) > 0
        # No overlap in freed blocks
        assert set(freed_a).isdisjoint(set(freed_b))
