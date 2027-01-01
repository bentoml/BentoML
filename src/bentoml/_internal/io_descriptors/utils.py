from __future__ import annotations

import io
import re
import typing as t

import attr

from bentoml.exceptions import BentoMLException

if t.TYPE_CHECKING:

    class SSEArgs(t.TypedDict, total=False):
        data: str
        event: str
        id: str
        retry: int


@attr.s(auto_attribs=True)
class SSE:
    data: str
    event: str | None = None
    id: str | None = None
    retry: int | None = None

    def marshal(self) -> str:
        with io.StringIO() as buffer:
            if self.event:
                if "\n" in self.event:
                    raise BentoMLException("SSE event name should not contain new line")
                buffer.write(f"event: {self.event}\n")
            if self.id is not None:
                if "\n" in self.id:
                    raise BentoMLException("SSE id should not contain new line")
                buffer.write(f"id: {self.id}\n")
            if self.retry is not None:
                buffer.write(f"retry: {self.retry}\n")
            for line in self.data.split("\n"):
                buffer.write(f"data: {line}\n")
            buffer.write("\n")
            return buffer.getvalue()

    @classmethod
    def _parse_lines(cls, lines: t.Iterable[str]) -> SSE | None:
        """Parse the lines of a single SSE event block.

        Returns ``None`` for blocks without any ``data`` field (for example
        heartbeat comments), which must not be dispatched as events.
        """
        event: SSEArgs = {}
        data_lines: list[str] = []

        for line in lines:
            if line.startswith(":"):
                # Comment line, e.g. a heartbeat; ignore it.
                continue
            field, sep, value = line.partition(":")
            if not sep:
                # A line without a colon is a field name with an empty value.
                value = ""
            elif value.startswith(" "):
                # Remove a single leading space from the value, if present.
                value = value[1:]

            if field == "data":
                data_lines.append(value)
            elif field == "event":
                if value:
                    event["event"] = value
                else:
                    event.pop("event", None)
            elif field == "id":
                if "\0" not in value:
                    event["id"] = value
            elif field == "retry" and value.isdigit():
                event["retry"] = int(value)
            # Unknown fields are ignored.

        if not data_lines:
            return None
        event["data"] = "\n".join(data_lines)
        return SSE(**event)

    @classmethod
    def _read_sse(cls, buffer: io.StringIO) -> SSE | None:
        lines: list[str] = []
        while True:
            line = buffer.readline()
            if not line:
                break
            line = line.rstrip("\r\n")
            if not line:
                break
            lines.append(line)
        return cls._parse_lines(lines)

    @classmethod
    async def from_iterator(
        cls,
        async_iterator: t.AsyncIterator[str],
    ) -> t.AsyncGenerator[SSE, None]:
        pending = ""
        lines: list[str] = []

        def feed(line: str) -> SSE | None:
            nonlocal lines
            if line:
                lines.append(line)
                return None
            event = cls._parse_lines(lines)
            lines = []
            return event

        async for chunk in async_iterator:
            pending += chunk
            # A trailing "\r" may be half of a "\r\n" split across chunks,
            # so hold it back until more input arrives.
            complete = pending.removesuffix("\r")
            parts = re.split(r"\r\n|\r|\n", complete)
            pending = parts.pop() + ("\r" if pending.endswith("\r") else "")
            for line in parts:
                event = feed(line)
                if event is not None:
                    yield event
        # Flush a final "\r" line ending held back above. An event block
        # without a terminating blank line is incomplete and discarded.
        for line in re.split(r"\r\n|\r|\n", pending)[:-1]:
            event = feed(line)
            if event is not None:
                yield event
