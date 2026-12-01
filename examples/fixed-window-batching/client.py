from __future__ import annotations

import asyncio

import bentoml


async def main() -> None:
    async with bentoml.AsyncHTTPClient("http://127.0.0.1:3000", timeout=220) as client:
        for tail_size in (1, 16):
            for _ in range(2):
                images = [f"image-{index}" for index in range(256)]
                assert await client.predict(images=images) == [
                    image.upper() for image in images
                ]
            tail = [f"tail-{index}" for index in range(tail_size)]
            assert await client.predict(images=tail) == [
                image.upper() for image in tail
            ]

        images = [f"single-{index}" for index in range(16)]
        results = await asyncio.gather(
            *(client.predict(images=[image]) for image in images)
        )
        assert results == [[image.upper()] for image in images]
        print("Large requests, follow-up batches and concurrent singleton calls passed")


if __name__ == "__main__":
    asyncio.run(main())
