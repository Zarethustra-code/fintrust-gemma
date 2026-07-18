"""TTL cache utility (reused from the original architecture)."""

from __future__ import annotations

from utils.cache import TTLCache


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def test_set_get_hit():
    cache = TTLCache(ttl=100, clock=FakeClock())
    cache.set("k", 42)
    assert cache.get("k") == 42


def test_expiry():
    clock = FakeClock()
    cache = TTLCache(ttl=10, clock=clock)
    cache.set("k", 1)
    clock.t = 11
    assert cache.get("k") is None


def test_disabled_when_ttl_zero():
    cache = TTLCache(ttl=0, clock=FakeClock())
    cache.set("k", 1)
    assert cache.get("k") is None
    assert cache.enabled is False


def test_callable_ttl_tracks_live():
    ttl = {"v": 0}
    cache = TTLCache(ttl=lambda: ttl["v"], clock=FakeClock())
    cache.set("k", 1)
    assert cache.get("k") is None  # disabled while 0
    ttl["v"] = 100
    cache.set("k", 2)
    assert cache.get("k") == 2


def test_lru_eviction():
    cache = TTLCache(ttl=100, max_entries=2, clock=FakeClock())
    cache.set("a", 1)
    cache.set("b", 2)
    cache.set("c", 3)  # evicts oldest ("a")
    assert cache.get("a") is None
    assert cache.get("b") == 2
    assert cache.get("c") == 3


def test_demo_cache_returns_same_object(client):
    # Two identical /demo calls hit the cache and are consistent.
    r1 = client.post("/demo", json={"business": "healthy"}).json()
    r2 = client.post("/demo", json={"business": "healthy"}).json()
    assert r1["analysis_id"] == r2["analysis_id"]  # served from cache
