from __future__ import annotations

import math
import typing as t

QueuePolicy = t.Literal["legacy", "wait"]


def validate_batching_options(
    *,
    batchable: bool,
    max_batch_wait_ms: float | None,
    queue_policy: QueuePolicy,
    queue_timeout_ms: float | None,
    max_queue_items: int | None,
) -> None:
    if queue_policy not in ("legacy", "wait"):
        raise ValueError('queue_policy must be "legacy" or "wait"')
    if not batchable and (
        queue_policy != "legacy"
        or max_batch_wait_ms is not None
        or queue_timeout_ms is not None
        or max_queue_items is not None
    ):
        raise ValueError("Batch wait and queue options require batchable=True")
    if max_batch_wait_ms is not None and (
        not _is_finite_number(max_batch_wait_ms) or max_batch_wait_ms < 0
    ):
        raise ValueError("max_batch_wait_ms must be a finite non-negative number")
    if max_queue_items is not None and (
        type(max_queue_items) is not int or max_queue_items <= 0
    ):
        raise ValueError("max_queue_items must be a positive integer")
    if queue_policy == "wait" and max_queue_items is None:
        raise ValueError('queue_policy="wait" requires max_queue_items')
    if queue_timeout_ms is not None:
        if queue_policy != "wait":
            raise ValueError('queue_timeout_ms requires queue_policy="wait"')
        if not _is_finite_number(queue_timeout_ms) or queue_timeout_ms <= 0:
            raise ValueError("queue_timeout_ms must be a finite positive number")


def _is_finite_number(value: object) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False
