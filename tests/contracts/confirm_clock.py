"""Real qbench/HTTP with deterministic stream timestamps and readable timer ticks for the confirm test."""

import asyncio
import os
import selectors
import sys
import time
from contextlib import ExitStack
from unittest import mock

from quettabench import cli
from quettabench.engines import drivers
from quettabench.modes import serve


class MeasurementClock:
    """Time advances with selector wakes. A real idle wait consumes its full requested interval."""

    def __init__(self, files):
        self.now = 100.0
        self.stream_time = 0.0
        self.files = files
        self.reader = self.writer = None
        self.due = self.interval = 0.0

    def read(self):
        # Distinguish measurements for two stream chunks delivered in one selector wake.
        self.now += 1e-8
        return self.now

    def timerfd(self, due, interval):
        self.reader, self.writer = os.pipe()
        os.set_blocking(self.reader, False)
        os.set_blocking(self.writer, False)
        self.files.callback(os.close, self.writer)
        self.due, self.interval = due, interval
        return self.reader  # ClientHealth.stop owns the read end.

    def poll(self, selector, select, timeout):
        timer = selector.get_map().get(self.reader) if self.reader is not None else None
        if timer is not None:
            until_tick = max(0.0, self.due - self.now)
            timeout = until_tick if timeout is None else min(timeout, until_tick)
        ready = select(timeout)
        step = (timeout if timeout and not ready else 0.00005) + self.stream_time
        self.stream_time = 0.0
        if timer is not None and self.now + step >= self.due:
            # Hardware fired on schedule, with one microsecond of simulated callback dispatch latency.
            self.now = max(self.now, self.due + 1e-6)
            os.write(self.writer, (1).to_bytes(8, sys.byteorder))
            self.due += self.interval
            return select(0)  # the real selector can dispatch the readable pipe and any waiting streams
        self.now += step
        return ready


if __name__ == "__main__":
    with ExitStack() as patches:
        clock = MeasurementClock(patches)

        class Selector(selectors.DefaultSelector):
            def unregister(self, fileobj):
                key = super().unregister(fileobj)
                if key.fd == clock.reader:
                    clock.reader = None
                return key

            def select(self, timeout=None):
                return clock.poll(self, super().select, timeout)

        read_lines = drivers.sse_lines

        async def stream_lines(content, deadline=None):
            async for line in read_lines(content, deadline):
                if line.startswith(b"data:"):
                    # Model time per actual SSE event, independent of how many arrive in a socket read.
                    clock.stream_time += 0.0002
                    await asyncio.sleep(0)  # offer the timer an ordinary event-loop turn between events
                yield line

        patches.enter_context(mock.patch.object(drivers, "sse_lines", stream_lines))
        patches.enter_context(mock.patch.object(selectors, "DefaultSelector", Selector))
        patches.enter_context(mock.patch.object(asyncio.SelectorEventLoop, "time", lambda self: clock.now))
        patches.enter_context(mock.patch.object(time, "perf_counter", clock.read))
        patches.enter_context(mock.patch.object(serve, "periodic_timerfd", clock.timerfd))
        sys.exit(cli.main())
