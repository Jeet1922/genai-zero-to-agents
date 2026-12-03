import random
import re
from types import ModuleType

import pytest

from common.llm import FakeLLM, Message


def test_disk_cache_hits_on_identical_request(lesson, tmp_path):
    m = lesson("main.py")
    cache, llm = m.DiskCache(tmp_path), FakeLLM(["first", "second"])
    q = [Message.user("hi")]
    assert cache.chat(llm, q, temperature=0)[1] is False
    reply, hit = cache.chat(llm, q, temperature=0)
    assert hit and reply.content == "first" and len(llm.calls) == 1
    assert cache.chat(llm, q, temperature=0.5)[1] is False  # different params, different key


def test_main_runs(lesson, capsys, tmp_path):
    lesson("main.py").main(provider=FakeLLM(), cache_dir=tmp_path)
    out = capsys.readouterr().out
    assert re.search(r"attempts\s+3\b", out) and "HIT" in out


def test_request_cost(exercises: ModuleType):
    assert exercises.request_cost(1_000_000, 0, 1.0, 4.0) == pytest.approx(1.0)
    assert exercises.request_cost(2000, 500, 1.0, 4.0) == pytest.approx(0.004)
    assert exercises.request_cost(2000, 0, 1.0, 4.0, cached_input_tokens=1000) == pytest.approx(
        0.0011
    )
    with pytest.raises(ValueError):
        exercises.request_cost(10, 0, 1, 1, cached_input_tokens=11)


def test_nearest_rank_percentile(exercises: ModuleType):
    data = [15, 20, 35, 40, 50]
    assert exercises.nearest_rank_percentile(data, 30) == 20
    assert exercises.nearest_rank_percentile(data, 50) == 35
    assert exercises.nearest_rank_percentile(data, 100) == 50
    assert exercises.nearest_rank_percentile(data, 0) == 15
    with pytest.raises(ValueError):
        exercises.nearest_rank_percentile([], 50)


def test_full_jitter_delays(exercises: ModuleType):
    delays = exercises.full_jitter_delays(6, base=0.5, cap=4.0, rng=random.Random(0))
    caps = [0.5, 1.0, 2.0, 4.0, 4.0, 4.0]
    assert len(delays) == 6 and all(0 <= d <= c for d, c in zip(delays, caps, strict=True))
    assert delays == exercises.full_jitter_delays(6, 0.5, 4.0, random.Random(0))
