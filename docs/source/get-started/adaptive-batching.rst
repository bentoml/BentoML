=================
Adaptive batching
=================

Many models achieve higher throughput, better resource utilization, and lower latency when processing requests in batches. BentoML supports **adaptive batching**, a dynamic request dispatching mechanism that intelligently groups multiple requests for more efficient processing. It continuously adjusts batch size and window based on real-time traffic patterns. This ensures optimal performance as it provides fast responses during low-traffic periods and maximizes resource utilization under heavy load.

.. note::

    Batching means grouping multiple inputs into a single batch for processing. It includes two main concepts:

    - **Batch window** limits how long the dispatcher deliberately collects inputs.
    - **Batch size** is the number of input elements in a batch. One request may supply several elements.

Architecture
------------

Adaptive batching is implemented on the server side. This is advantageous as opposed to client-side batching because it simplifies the client's logic and it is often times more efficient due to traffic volume.

Specifically, there is a dispatcher within a BentoML Service that oversees collecting requests into a batch until the conditions of the batch window or batch size are met, at which point the batch is sent to the model for inference.

.. image:: ../_static/img/get-started/adaptive-batching/single-service-batching.png
    :width: 55%
    :align: center
    :alt: Adaptive batching in a single BentoML Service

For multiple Services, the Service responsible for running model inference (``ServiceTwo`` in the diagram below) collects requests from the intermediary Service (``ServiceOne``) and forms batches based on optimal latency.

.. image:: ../_static/img/get-started/adaptive-batching/multi-service-batching.png
    :width: 75%
    :align: center
    :alt: Adaptive batching in multiple BentoML Services

.. note::

   The ``bentoml.depends()`` function allows one Service to use the functionalities of another. For details, see :doc:`/build-with-bentoml/distributed-services`.

The adaptive batching algorithm continuously learns and adjusts the batching parameters based on recent trends in request patterns and processing time. This means that during high traffic time, batches are likely to be larger and processed more frequently, whereas during quieter periods, BentoML will prioritize reducing latency, even if that means smaller batch sizes.

The order of the requests in a batch is not guaranteed.

Configure adaptive batching
---------------------------

By default, adaptive batching is disabled. Use the ``@bentoml.api`` decorator to enable it and configure the batch behavior for an API endpoint.

Here is an example of enabling batching for the summarization Service in :doc:`hello-world`.

.. code-block:: python

    from __future__ import annotations
    import bentoml
    from typing import List
    from transformers import pipeline


    @bentoml.service
    class Summarization:
        def __init__(self) -> None:
            self.pipeline = pipeline('summarization')

        # Set `batchable` to True to enable batching
        @bentoml.api(batchable=True)
        def summarize(self, texts: List[str]) -> List[str]:
            results = self.pipeline(texts)
            return [item['summary_text'] for item in results]

Note that the batchable API:

- Should be of a type that can encapsulate multiple individual requests, such as ``typing.List[str]`` or ``numpy.ndarray``.
- Only accepts one parameter in addition to ``bentoml.Context``.

You can call the batchable endpoint through a :doc:`BentoML client </build-with-bentoml/clients>`:

.. code-block:: python

    import bentoml
    from typing import List

    client = bentoml.SyncHTTPClient("http://localhost:3000")

    # Specify the texts to summarize
    texts: List[str] = [
        "Paragraph one to summarize",
        "Paragraph two to summarize",
        "Paragraph three to summarize"
    ]

    # Call the exposed API
    response = client.summarize(texts=texts)

    print(f"Summarized results: {response}")

Other available parameters for adaptive batching:

- ``batch_dim``: The batch dimension for both input and output, which can be a tuple or a single value. See :ref:`reference/bentoml/sdk:Service api` for more information.
- ``max_batch_size`` limits the number of elements dispatched together along the input batch dimension. Set it according to available memory and compute resources.
- ``max_latency_ms`` is the latency budget used by the adaptive dispatcher and the default rejection policy. End-to-end request time also depends on the client, the server, and model execution.

.. note::

    When using a synchronous endpoint in one Service to call a batchable endpoint in another Service, it sends only one request at a time and waits for a response before sending the next. This is due to the default concurrency of 1 for synchronous endpoints. To enable concurrent requests and allow batching, set the ``threads=N`` parameter in the ``@bentoml.service`` decorator.

More BentoML examples with batchable APIs: `SentenceTransformers <https://github.com/bentoml/BentoSentenceTransformers>`_, `CLIP <https://github.com/bentoml/BentoClip>`_ and `ColPali <https://github.com/bentoml/BentoColPali>`_.

Set a batch window and queue policy
-----------------------------------

Set these options on a batchable SDK endpoint. The same options are available on
a batchable ``bentoml.task``. For a task submitted through ``/submit``, dispatch
occurs while the task runs and any queue error is recorded as a failed task.

.. list-table::
    :header-rows: 1
    :widths: 28 72

    * - Option
      - Behavior
    * - ``max_batch_wait_ms``
      - Defaults to ``None``, which selects the adaptive window and its startup
        training. A finite value greater than or equal to zero sets a fixed
        window. Zero dispatches the available items as soon as the executor is free.
    * - ``queue_policy``
      - Defaults to ``"legacy"``, which can reject a queued request based on
        ``max_latency_ms``. With ``"wait"``, requests can wait for execution even
        when predicted or actual queueing time exceeds ``max_latency_ms``.
    * - ``queue_timeout_ms``
      - Defaults to ``None``. Only ``"wait"`` accepts a timeout value. Set a finite
        positive number to expire waiting work based on time since original enqueue.
    * - ``max_queue_items``
      - Defaults to ``None`` in ``"legacy"``. With ``"wait"``, provide a positive
        integer. Either policy can use a limit. The limit counts waiting input
        elements for one endpoint in one worker, including tails of split requests.

For a fixed window, the oldest waiting job determines the deadline. The
dispatcher uses ``batch_dim`` to count elements and marks a full batch ready
immediately, including when a single request supplies all the elements. A
partial batch is ready at the deadline. New arrivals leave the deadline in
place. A ready batch can still wait for the executor or a blocked event loop,
and an expired collection window stays expired when execution capacity returns.
Fixed windows apply from the first request and skip adaptive startup training.

The window and policy can be selected independently. A fixed window with
``"legacy"`` still applies the existing ``max_latency_ms`` rejection rules,
including during accumulation or contention. The adaptive window with
``"wait"`` still uses ``max_latency_ms`` to initialize the optimizer and guide its
training, while queue expiry depends only on an explicit ``queue_timeout_ms``.
The fixed window with ``"wait"`` bases dispatch readiness on the window and
element count. Existing SDK endpoints that omit the new options and legacy
Runner configurations continue to use adaptive scheduling with legacy rejection.

Admission checks the entire incoming request before it enters the queue.
The limit excludes elements already dispatched for execution. Bounded queues
require a nonempty input batch and reject empty batches with HTTP 400. An item
limit does not cap memory in bytes because inputs and outputs vary in size.

.. list-table::
    :header-rows: 1
    :widths: 16 26 58

    * - HTTP status
      - JSON ``code``
      - Behavior
    * - 429
      - ``batch_queue_full``
      - The entire incoming call is rejected. Previously admitted work stays queued.
    * - 504
      - ``batch_queue_timeout``
      - The waiting portion of the request expires. The whole request fails,
        even if some parts already ran. A part already executing can finish.

The JSON response also includes an ``error`` message. BentoML clients expose the
two errors as ``BatchQueueFull`` and ``BatchQueueTimeout``. Legacy latency rejection
and dispatcher shutdown can produce HTTP 503. Inference and the surrounding
HTTP stack can also raise errors.

Time budgets across services
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For a path from an HTTP client through a wrapper and ``bentoml.depends`` to a
model endpoint, account for the following time budgets.

- Set ``AsyncHTTPClient(..., timeout=220)`` for the HTTP client. The default is
  30 seconds. This is the HTTPX timeout for network operations, including the
  wait for a response. ``server_ready_timeout`` is the separate startup probe budget.
- Set ``@bentoml.service(traffic={"timeout": 200})`` on the wrapper and
  ``traffic={"timeout": 180}`` on the model, for example. Both default to 60
  seconds. Service traffic timeout covers waiting and execution and can return
  HTTP 504. Allow time for the wrapper's own processing and dependent calls.
  ``traffic.max_concurrency`` is a separate HTTP admission limit that can return
  429 before a call reaches the dispatcher.
- In a distributed deployment, a typed ``depends(Model)`` proxy uses an
  aiohttp total timeout of 1.01 times the model's configured
  ``traffic.timeout``. A proxy without a known service uses 60 seconds.
  The proxy can also recycle its session when it takes a new request after
  exceeding ``runner_connection.max_requests`` (default 100) or
  ``runner_connection.max_age`` (default 300 seconds).
  Recycling closes the previous session and can interrupt outstanding calls.
  Size those limits for the expected request volume and duration.
- A reverse proxy, ingress, or load balancer can stop waiting sooner. Configure
  those timeouts in the corresponding deployment. The queue lives in the
  model worker's memory and is lost on restart.

When cancellation reaches the dispatcher, it removes that caller's waiting work
and lets a shared active batch finish for other callers. A client timeout or
closing an HTTP connection does not guarantee that the model endpoint receives
task cancellation. A locally instantiated service dependency without a
remote mapping can call the method directly and bypass server batching.

Each model process schedules its own batches. If several models share a GPU,
a possible extension is cross-process admission control with fair scheduling
across models. Measure useful parallelism on the target hardware before choosing
an execution limit. Synchronous model work inside ``async def`` can block the
event loop, delaying deadlines and cancellation handling. Check framework
execution context and thread safety before moving inference to a thread.

Run a two-service example
~~~~~~~~~~~~~~~~~~~~~~~~~

From the BentoML source checkout, install BentoML and start the wrapper Service.

.. code-block:: bash

    git rev-parse HEAD
    python -m venv .venv
    source .venv/bin/activate
    python -m pip install .
    cd examples/fixed-window-batching
    bentoml serve service.py:DocumentDetection --debug

From another shell with the same environment, run
``python examples/fixed-window-batching/client.py`` from the repository root.

.. literalinclude:: ../../../examples/fixed-window-batching/service.py
    :language: python

.. literalinclude:: ../../../examples/fixed-window-batching/client.py
    :language: python

Measure time before model invocation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

With debug logging enabled, find ``Batch queue`` and ``Batch dispatch`` records
for the model endpoint. Queue records report waiting jobs, waiting elements,
and the oldest job's age. A dispatch record reports batch size in elements,
the oldest job's wait in milliseconds from enqueue to dispatch, and one of
``full``, ``window_elapsed``, ``no_wait``, or ``adaptive``. Queue
events also record ``batch_queue_full``, ``batch_queue_timeout``,
``legacy_latency``, ``cancelled``, and ``shutdown``. Use the
``bentoml_service_adaptive_batch_size`` histogram to aggregate executed batch
sizes across requests.

Compare the dispatch records for the two large calls and the single-item
follow-up, then for the full-batch follow-up. For model timing, record a
monotonic timestamp at entry to ``predict`` and measure Redis fetch, decode,
and inference intervals within the method. These stages occur after the
dispatcher wait. The HTTP request duration also includes transport and wrapper work.

Handle multiple parameters
--------------------------

A batchable API endpoint only accepts one parameter in addition to ``bentoml.Context``. For multiple parameters, use a composite input type, such as a :ref:`Pydantic model <build-with-bentoml/iotypes:pydantic>`, to group these parameters into a single object. You also need a wrapper Service to serve as an intermediary to handle individual requests from clients.

Example usage:

.. code-block:: python

    from __future__ import annotations

    from pathlib import Path

    import bentoml
    from pydantic import BaseModel


    # Group together multiple parameters with pydantic
    class BatchInput(BaseModel):
        image: Path
        threshold: float


    # A primary BentoML Service with a batchable API
    @bentoml.service
    class ImageService:
        @bentoml.api(batchable=True)
        def predict(self, inputs: list[BatchInput]) -> list[Path]:
            # Inference logic here using the image and threshold from each input
            # For demonstration, return the image paths directly
            return [input.image for input in inputs]


    # A wrapper Service
    @bentoml.service
    class MyService:
        batch = bentoml.depends(ImageService)

        @bentoml.api
        async def generate(self, image: Path, threshold: float) -> Path:
            result = await self.batch.to_async.predict([BatchInput(image=image, threshold=threshold)])
            return result[0]

In the code snippet:

- The Pydantic model groups together all the required parameters. Each ``BatchInput`` instance represents a single request's parameters, like ``image`` and ``threshold``.
- The primary BentoML Service ``ImageService`` has a batchable API method to accept a list of ``BatchInput`` objects.
- The wrapper Service defines an API ``generate`` that accepts individual parameters (``image`` and ``threshold``) for a single request. It uses ``bentoml.depends`` to invoke the ``ImageService``'s batchable ``predict`` method with a list containing a single ``BatchInput`` instance.

Error handling
--------------

If a Service can't process requests fast enough and exceeds the ``max_latency_ms``, it will return an HTTP 503 Service Unavailable error. To resolve this, either increase ``max_latency_ms`` or improve system resources, such as adding more memory or CPUs.
