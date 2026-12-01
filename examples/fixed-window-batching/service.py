from __future__ import annotations

import asyncio

import bentoml

BATCH_SIZE = 16


@bentoml.service(traffic={"timeout": 180})
class ImageModel:
    @bentoml.api(
        batchable=True,
        max_batch_size=BATCH_SIZE,
        max_latency_ms=5000,
        max_batch_wait_ms=10,
        queue_policy="wait",
        max_queue_items=1024,
    )
    async def predict(self, images: list[str]) -> list[str]:
        # Yield to the event loop while simulating asynchronous model work.
        await asyncio.sleep(0.02)
        return [image.upper() for image in images]


@bentoml.service(traffic={"timeout": 200, "max_concurrency": 64}, threads=32)
class DocumentDetection:
    model = bentoml.depends(ImageModel)

    @bentoml.api
    async def predict(self, images: list[str]) -> list[str]:
        chunks = [
            images[start : start + BATCH_SIZE]
            for start in range(0, len(images), BATCH_SIZE)
        ]
        predictions = await asyncio.gather(
            *(self.model.to_async.predict(chunk) for chunk in chunks)
        )
        return [prediction for batch in predictions for prediction in batch]
