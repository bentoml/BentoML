from __future__ import annotations

import typing as t

if t.TYPE_CHECKING:
    from .. import external_typing as ext


def ndarray_to_list(arr: ext.NpNDArray) -> t.Any:
    """Convert an array to (nested) Python lists that are going to be dumped as JSON.

    Python floats are double precision. ``ndarray.tolist()`` widens ``float32`` and
    ``float16`` values, which exposes the digits beyond their precision: ``25.12``
    becomes ``25.1200008392334``. Use the shortest decimal that identifies the value
    instead, like NumPy does when it prints one. Casting the result back to the
    original dtype gives the same value.
    """
    if arr.dtype.kind == "f" and arr.dtype.itemsize < 8:
        arr = arr.astype("U").astype("float64")
    return arr.tolist()
