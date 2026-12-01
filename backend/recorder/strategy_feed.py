"""Best-effort, non-blocking feed handoff; the recorder remains authoritative."""

import queue
import threading
import time


def relevant(stream, src, kind):
    return (
        (stream == "coinbase" and kind in {"ticker", "connected", "disconnected", "gap"})
        or (
            stream == "webull"
            and (
                (src == "webull" and kind in {"event-quote", "notice"})
                or (src == "recorder" and kind in {"connected", "disconnected", "stalled", "fatal"})
            )
        )
        or (stream == "markets" and kind == "market")
        or (stream == "settlements" and kind in {"settlement", "settlement_timeout"})
    )


class StrategyFeed:
    """Publish bounded messages without waiting; any lost input latches a pause."""

    def __init__(self, output, lost, mode="paper"):
        self.output = output
        self.lost = lost
        self.mode = mode
        self.dropped = 0
        self._lock = threading.Lock()
        self._accepting = True

    def stop(self):
        with self._lock:
            self._accepting = False

    def publish(self, stream, src, kind, data, recv_ns=None):
        if not relevant(stream, src, kind):
            return
        with self._lock:
            if not self._accepting:
                return
            try:
                self.output.put_nowait(
                    (stream, src, kind, data, recv_ns if recv_ns is not None else time.time_ns())
                )
            except (queue.Full, OSError, ValueError):
                self.dropped += 1
                self.lost.set()


class StrategyWriter:
    """Keep the existing writer first and forward selected records independently."""

    def __init__(self, writer, *feeds):
        self.writer, self.feeds = writer, feeds

    def write(self, stream, src, kind, data, recv_ns=None):
        self.writer.write(stream, src, kind, data, recv_ns)
        self.publish(stream, src, kind, data, recv_ns)

    def publish(self, stream, src, kind, data, recv_ns=None):
        if recv_ns is None:
            recv_ns = time.time_ns()
        for feed in self.feeds:
            try:
                feed.publish(stream, src, kind, data, recv_ns)
            except Exception:  # noqa: BLE001 - a failed handoff must not stop other consumers.
                feed.lost.set()

    def __getattr__(self, name):
        return getattr(self.writer, name)
