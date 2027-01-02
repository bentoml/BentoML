from __future__ import annotations

import logging
import os.path
import tempfile
import typing as t
from typing import TYPE_CHECKING

from bentoml._internal.utils import reserve_free_port

from ...bentos import import_bento
from ...bentos import serve
from ...client import Client
from ...client import HTTPClient
from ...exceptions import BentoMLException
from ...exceptions import MissingDependencyException
from ..bento import Bento
from ..service.loader import load_bento
from ..tag import Tag

try:
    from pyspark.files import SparkFiles
    from pyspark.sql.types import StructType
except ImportError:  # pragma: no cover (trivial error)
    raise MissingDependencyException(
        "'pyspark' is required in order to use module 'bentoml.spark', install pyspark with 'pip install pyspark'. For more information, refer to https://spark.apache.org/docs/latest/api/python/"
    )

if TYPE_CHECKING:
    import pyarrow
    import pyspark.sql.dataframe
    import pyspark.sql.session

    from _bentoml_sdk import Service as NewService
    from _bentoml_sdk.method import APIMethod

    RecordBatch: t.TypeAlias = t.Any  # pyarrow doesn't have type annotations


logger = logging.getLogger(__name__)


def _distribute_bento(spark: pyspark.sql.session.SparkSession, bento: Bento) -> str:
    file_name = f"{bento.tag.name}-{bento.tag.version}.bento"
    if os.path.isfile(SparkFiles.get(file_name)):
        # Spark refuses to add another file with the same name in a session, and the
        # archives exported from a bento are not identical.
        return file_name
    temp_dir = tempfile.mkdtemp()
    export_path = bento.export(temp_dir)
    spark.sparkContext.addFile(export_path)
    return os.path.basename(export_path)


def _load_bento_spark(bento_tag: Tag):
    """
    load Bento from local bento store or the SparkFiles directory
    """
    try:
        return load_bento(bento_tag)
    except Exception:
        # Use the default Bento export file name. This relies on the implementation
        # of _distribute_bento to use default Bento export file name.
        bento_path = SparkFiles.get(f"{bento_tag.name}-{bento_tag.version}.bento")
        if not os.path.isfile(bento_path):
            raise

        import_bento(bento_path)
        return load_bento(bento_tag)


# How long to wait for the server to load the models in the Spark worker
SERVER_READY_TIMEOUT = 300


def _batch_to_inputs(
    api: APIMethod[..., t.Any], batch: RecordBatch
) -> tuple[tuple[t.Any, ...], dict[str, t.Any]]:
    """Convert a record batch to the arguments of an API of a new-style service.

    The columns are passed to the parameters with the same names. If the only parameter
    is a DataFrame, or an array that doesn't match any column, it takes the whole batch.
    """
    import numpy as np
    import pyarrow

    from _bentoml_sdk.io_models import IORootModel
    from _bentoml_sdk.validators import DataframeSchema
    from _bentoml_sdk.validators import TensorSchema

    fields = api.input_spec.model_fields
    is_root = issubclass(api.input_spec, IORootModel)

    def has_schema(name: str, schema_type: type[t.Any]) -> bool:
        return any(isinstance(m, schema_type) for m in fields[name].metadata)

    if len(fields) == 1:
        name = next(iter(fields))
        value: t.Any = None
        if has_schema(name, DataframeSchema):
            value = batch.to_pandas()
        elif has_schema(name, TensorSchema) and (
            is_root or name not in batch.schema.names
        ):
            value = batch.to_pandas().to_numpy()
        elif is_root and batch.num_columns == 1:
            value = batch.column(0).to_pylist()
        if value is not None:
            return ((value,), {}) if is_root else ((), {name: value})

    missing = [
        name
        for name, field in fields.items()
        if field.is_required() and name not in batch.schema.names
    ]
    if missing:
        raise BentoMLException(
            f"Parameters {missing} of API '{api.name}' are not found in the columns of the input DataFrame: {batch.schema.names}"
        )

    kwargs: dict[str, t.Any] = {}
    for name in fields:
        if name not in batch.schema.names:
            continue
        column = batch.column(batch.schema.get_field_index(name))
        if not has_schema(name, TensorSchema):
            kwargs[name] = column.to_pylist()
        elif pyarrow.types.is_list(column.type):
            kwargs[name] = np.array(column.to_pylist())
        else:
            kwargs[name] = column.to_numpy(zero_copy_only=False)
    if getattr(api.input_spec, "__root_input__", False):
        return (kwargs,), {}
    return (), kwargs


def _output_to_batch(output: t.Any, schema: pyarrow.Schema) -> RecordBatch:
    """Convert the output of an API of a new-style service to a record batch."""
    import numpy as np
    import pandas as pd
    import pyarrow
    from pydantic import BaseModel

    num_columns = len(schema)
    columns: list[t.Any]

    if isinstance(output, BaseModel):
        output = {name: getattr(output, name) for name in type(output).model_fields}

    if isinstance(output, (pd.DataFrame, dict)):
        if missing := [name for name in schema.names if name not in output]:
            raise BentoMLException(
                f"Columns {missing} of the output schema are not found in the API output: {list(output)}"
            )
        columns = [output[name] for name in schema.names]
    elif isinstance(output, (list, tuple)) and num_columns > 1:
        rows = [o.model_dump() if isinstance(o, BaseModel) else o for o in output]
        return pyarrow.RecordBatch.from_pylist(rows, schema=schema)
    elif isinstance(output, (list, tuple, pd.Series)):
        columns = [output]
    else:
        array = np.asarray(output)
        if array.ndim == 2 and not (
            num_columns == 1 and pyarrow.types.is_list(schema.types[0])
        ):
            columns = list(array.T)
        elif array.ndim > 0:
            columns = [array]
        else:
            raise BentoMLException(
                f"The API must return a batch of outputs to run in Spark, got {type(output)}"
            )
        if len(columns) != num_columns:
            raise BentoMLException(
                f"The API output has {len(columns)} column(s), but the output schema has {num_columns}"
            )

    arrays = []
    for column, field in zip(columns, schema):
        if isinstance(column, np.ndarray):
            column = list(column) if column.ndim > 1 else column
        elif isinstance(column, (list, tuple)):
            column = [c.model_dump() if isinstance(c, BaseModel) else c for c in column]
        if isinstance(column, list):
            arrays.append(pyarrow.array(column, type=field.type))
        else:
            arrays.append(pyarrow.array(column).cast(field.type))
    return pyarrow.RecordBatch.from_arrays(arrays, schema=schema)


def _infer_output_schema(api: APIMethod[..., t.Any]) -> StructType:
    """Infer the Spark schema from the return annotation of a new-style service API."""
    import pyarrow
    from pyspark.sql.pandas.types import from_arrow_type
    from pyspark.sql.types import StructField

    from _bentoml_sdk.io_models import IORootModel
    from _bentoml_sdk.validators import TensorSchema

    arrow_type: t.Any = None
    if issubclass(api.output_spec, IORootModel):
        root = api.output_spec.model_fields["root"]
        # the schema with the annotated dtype and shape comes last
        tensors = [m for m in root.metadata if isinstance(m, TensorSchema)]
        if tensors:
            tensor = tensors[-1]
            # the shape must be known to tell the number of columns
            if tensor.dtype and tensor.shape is not None and len(tensor.shape) == 1:
                arrow_type = getattr(pyarrow, tensor.dtype.rstrip("_"), None)
        elif t.get_origin(root.annotation) is list:
            arrow_type = {
                bool: pyarrow.bool_,
                int: pyarrow.int64,
                float: pyarrow.float64,
                str: pyarrow.string,
            }.get(t.get_args(root.annotation)[0])
    if arrow_type is None:
        raise BentoMLException(
            f"Unable to infer the output schema of API '{api.name}' from its return annotation, please specify 'output_schema'."
        )
    return StructType([StructField("out", from_arrow_type(arrow_type()))])


def _get_new_style_process(
    bento_tag: Tag, api_name: str, output_schema: StructType
) -> t.Callable[[t.Iterable[RecordBatch]], t.Generator[RecordBatch, None, None]]:
    from pyspark.sql.pandas.types import to_arrow_schema

    arrow_schema = to_arrow_schema(output_schema)

    def process(
        iterator: t.Iterable[RecordBatch],
    ) -> t.Generator[RecordBatch, None, None]:
        from _bentoml_impl.client.http import SyncHTTPClient

        from ..configuration.containers import BentoMLContainer

        svc = _load_bento_spark(bento_tag)
        assert api_name in svc.apis, (
            "An error occurred transferring the Bento to the Spark worker."
        )
        api = t.cast("APIMethod[..., t.Any]", svc.apis[api_name])

        with reserve_free_port() as port:
            pass

        # Spark reuses the Python workers, stop the server when the partition is done
        with serve(bento_tag, port=port) as server:
            services = t.cast(
                "dict[str, t.Any]", BentoMLContainer.config.services.get()
            )
            timeout = services[svc.name].get("traffic", {}).get("timeout") or 60
            with SyncHTTPClient(
                server.url,
                service=t.cast("NewService[t.Any]", svc),
                timeout=timeout * 1.01,  # let the server time out first
                server_ready_timeout=SERVER_READY_TIMEOUT,
            ) as client:
                for batch in iterator:
                    args, kwargs = _batch_to_inputs(api, batch)
                    output = client.call(api.name, *args, **kwargs)
                    yield _output_to_batch(output, arrow_schema)

    return process


def _get_process(
    bento_tag: Tag, api_name: str
) -> t.Callable[[t.Iterable[RecordBatch]], t.Generator[RecordBatch, None, None]]:
    def process(
        iterator: t.Iterable[RecordBatch],
    ) -> t.Generator[RecordBatch, None, None]:
        svc = _load_bento_spark(bento_tag)

        assert api_name in svc.apis, (
            "An error occurred transferring the Bento to the Spark worker."
        )
        inference_api = svc.apis[api_name]
        assert inference_api.func is not None, "Inference API function not defined"

        # start bento server
        with reserve_free_port() as port:
            pass

        server = serve(bento_tag, port=port)
        Client.wait_until_server_ready("localhost", port, 30)
        client = HTTPClient(svc, server.url)

        for batch in iterator:
            func_input = inference_api.input.from_arrow(batch)
            func_output = client.call(api_name, func_input)
            yield inference_api.output.to_arrow(func_output)

    return process


def run_in_spark(
    bento: Bento,
    df: pyspark.sql.dataframe.DataFrame,
    spark: pyspark.sql.session.SparkSession,
    api_name: str | None = None,
    output_schema: StructType | None = None,
) -> pyspark.sql.dataframe.DataFrame:
    """
    Run BentoService inference API in Spark.

    The API to run must accept batches as input and return batches as output.

    For Services created with ``@bentoml.service``, each column of ``df`` is passed to the
    parameter with the same name. If the API has only one parameter and it is a pandas
    DataFrame, or a NumPy array that is not named after a column, the whole batch is passed to it.

    Args:
        bento:
            The bento containing the inference API to run.
        df:
            The input DataFrame to run the inference API on.
        spark:
            The spark session to use to run the inference API.
        api_name:
            The name of the inference API to run. If not provided, there must be only one API contained
            in the bento; that API will be run.
        output_schema:
            The Spark schema of the output DataFrame. If not provided, BentoML will attempt to infer the
            schema from the output descriptor of the inference API. For Services created with
            ``@bentoml.service``, this is possible if the API returns a list of ``bool``, ``int``,
            ``float`` or ``str``, or a one-dimensional NumPy array annotated with ``DType`` and ``Shape``.

    Returns:
        The result of the inference API run on the input ``df``.

    Examples
    --------

    .. code-block:: python

        >>> import bentoml
        >>> import pyspark
        >>> from pyspark.sql import SparkSession
        >>> from pyspark.sql.types import StructType, StructField, StringType

        >>> spark = SparkSession.builder.getOrCreate()
        >>> schema = StructType([
        ...     StructField("name", StringType(), True),
        ...     StructField("age", StringType(), True),
        ... ])
        >>> df = spark.createDataFrame([("John", 30), ("Mike", 25), ("Sally", 40)], schema)

        >>> bento = bentoml.get("my_service:latest")
        >>> results = bentoml.batch.run_in_spark(bento, df, spark)
        >>> results.show()
        +-----+---+
        | name|age|
        +-----+---+
        |John |30 |
        +-----+---+
    """
    import _bentoml_sdk

    svc = load_bento(bento)

    if api_name is None:
        if len(svc.apis) != 1:
            raise BentoMLException(
                f'Bento "{bento.tag}" has multiple APIs ({svc.apis.keys()}), specify which API should be run, e.g.: bentoml.batch.run_in_spark("my_service:latest", df, spark, api_name="predict")'
            )
        api_name = next(iter(svc.apis))
    else:
        if api_name not in svc.apis:
            raise BentoMLException(
                f"API name '{api_name}' not found in Bento '{bento.tag}', available APIs are {svc.apis.keys()}"
            )

    api = svc.apis[api_name]

    if isinstance(svc, _bentoml_sdk.Service):
        api = t.cast("APIMethod[..., t.Any]", api)
        if api.is_stream or api.is_task:
            raise BentoMLException(
                f"API '{api_name}' can't run in Spark because it is a streaming API or a task."
            )
        if output_schema is None:
            output_schema = _infer_output_schema(api)
        _distribute_bento(spark, bento)
        return df.mapInArrow(
            _get_new_style_process(bento.tag, api_name, output_schema), output_schema
        )

    _distribute_bento(spark, bento)

    process = _get_process(bento.tag, api_name)

    if output_schema is None:
        output_schema = api.output.spark_schema()

    return df.mapInArrow(process, output_schema)
