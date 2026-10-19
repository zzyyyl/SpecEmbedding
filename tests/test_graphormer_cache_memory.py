from __future__ import annotations

from collections import OrderedDict

import torch

from SpecEmbedding.utils.graphormer_relations import GraphormerRelationCache


def test_relation_cache_rejects_oversized_and_zero_capacity_before_clone(monkeypatch):
    cache = GraphormerRelationCache(max_bytes=4)
    cache.put("kept", {"value": torch.tensor([7], dtype=torch.int32)})
    assert cache.stats()["bytes_used"] == 4
    before = cache.stats().copy()

    def fail_clone(self, *args, **kwargs):
        raise AssertionError("a relation cache clone must not happen before oversize rejection")

    with monkeypatch.context() as patcher:
        patcher.setattr(torch.Tensor, "clone", fail_clone)
        cache.put("kept", {"value": torch.arange(1024, dtype=torch.int32)})
        zero_capacity = GraphormerRelationCache(max_bytes=0)
        zero_capacity.put("rejected", {"value": torch.tensor([1], dtype=torch.int32)})

    assert cache.stats()["bytes_used"] == before["bytes_used"]
    assert cache.stats()["entries"] == before["entries"]
    assert cache.stats()["oversized"] == before["oversized"] + 1
    assert zero_capacity.stats()["bytes_used"] == 0
    assert zero_capacity.stats()["entries"] == 0
    assert zero_capacity.stats()["oversized"] == 1
    assert cache.get("kept")["value"].tolist() == [7]


def test_normal_relation_cache_copy_and_lru_order_are_unchanged():
    cache = GraphormerRelationCache(max_bytes=16)
    original = torch.tensor([1, 2], dtype=torch.int32)
    cache.put("a", {"value": original})
    original[0] = 99
    cache.put("b", {"value": torch.tensor([3, 4], dtype=torch.int32)})

    assert isinstance(cache._entries, OrderedDict)
    assert list(cache._entries) == ["a", "b"]
    assert cache.get("a")["value"].tolist() == [1, 2]
    assert list(cache._entries) == ["b", "a"]
    cache.put("c", {"value": torch.tensor([5, 6], dtype=torch.int32)})
    assert list(cache._entries) == ["a", "c"]
    assert cache.stats()["bytes_used"] == 16
    assert cache.stats()["evictions"] == 1
