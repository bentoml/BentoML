import pytest


def test_adjacent_buckets_at_fractional_boundary() -> None:
    pytest.importorskip("tabulate")
    from bentoml._internal.utils.benchmark import DynamicBucketMerge

    stats = DynamicBucketMerge(sample_range=2, bucket_num=10)
    stats.put(2.2, 1)
    stats.put(2.4, 3)

    assert stats.sum(2.4) == 2
    assert stats.mean(2.4) == 2

    # A full rotation replaces the first bucket but preserves the second.
    stats.put(4.2, 5)
    assert stats.sum(4.2) == 4
    assert stats.mean(4.2) == 4
