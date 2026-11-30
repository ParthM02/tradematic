"""Shutdown regression tests: stalled I/O must not trap the recorder."""

import asyncio
import os
import select
import signal
import subprocess
import sys
import textwrap
import threading
import time

import pytest

from backend.recorder import background
from backend.recorder.records import hour_files, iter_records
from backend.recorder.writer import RecordWriter


def test_main_shutdown_flushes_records_when_disconnect_never_returns(tmp_path):
    code = textwrap.dedent("""
        import asyncio, dataclasses, logging, sys, threading
        from pathlib import Path
        import backend.recorder.__main__ as main
        from backend.recorder.config import from_env

        class Slot:
            restarts = 0
            def __init__(self, *args): pass
            def start(self): pass
            def stop(self): threading.Event().wait()

        async def wait(*args):
            stop = next(a for a in args if isinstance(a, asyncio.Event))
            await stop.wait()

        main.WebullSlot = Slot
        main.coinbase.run = wait
        main.exchange.run = wait
        main.discovery_loop = wait
        main.settlement_loop = wait
        main.health_loop = wait
        main.webull_supervisor = wait
        logging.basicConfig(level=logging.INFO)
        cfg = dataclasses.replace(from_env(), data_dir=Path(sys.argv[1]))
        asyncio.run(main.main_async(cfg, True, 0.1))
        print('shutdown complete')
    """)
    proc = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=12,
        env={**os.environ, "PYTHONPATH": "."},
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "shutdown complete" in proc.stdout
    assert "disconnect did not finish" in proc.stderr
    records = [r for f in hour_files(tmp_path, "health") for r in iter_records(f)]
    assert [r["type"] for r in records] == ["start", "stop"]


def test_background_blocking_io_does_not_hold_event_loop_shutdown():
    blocked = threading.Event()

    async def run():
        try:
            await asyncio.wait_for(background.call(blocked.wait), timeout=0.02)
        except TimeoutError:
            return
        raise AssertionError("blocked operation unexpectedly returned")

    started = time.monotonic()
    asyncio.run(run())
    assert time.monotonic() - started < 1
    blocked.set()


def test_writer_rejects_late_events_after_closing(tmp_path):
    writer = RecordWriter(tmp_path).start()
    writer.write("health", "recorder", "before", {})
    assert writer.close()
    writer.write("health", "recorder", "after", {})
    records = [r for f in hour_files(tmp_path, "health") for r in iter_records(f)]
    assert [r["type"] for r in records] == ["before"]


@pytest.mark.skipif(os.name != "posix", reason="uses POSIX process groups and fork")
def test_terminal_interrupt_is_coordinated_by_parent(tmp_path):
    code = textwrap.dedent("""
        import multiprocessing, signal, sys
        from backend.recorder import paper_worker
        ctx = multiprocessing.get_context('fork')
        stop, lost, ready = ctx.Event(), ctx.Event(), ctx.Event()
        def worker(events, lost, stop, interval, capital):
            ready.set()
            stop.wait(5)
        paper_worker._run = worker
        signal.signal(signal.SIGINT, lambda *_: stop.set())
        child = ctx.Process(target=paper_worker.run, args=(None, lost, stop, 900, '10000', sys.argv[1]))
        child.start()
        if not ready.wait(5): raise RuntimeError('worker did not start')
        print('ready', flush=True)
        child.join(5)
        print('child exit', child.exitcode, flush=True)
        sys.exit(0 if child.exitcode == 0 else 1)
    """)
    proc = subprocess.Popen(
        [sys.executable, "-u", "-c", code, str(tmp_path / "paper.lock")],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
        env={**os.environ, "PYTHONPATH": "."},
    )
    try:
        assert select.select([proc.stdout], [], [], 5)[0], "worker did not become ready"
        assert proc.stdout.readline().strip() == "ready"
        os.killpg(proc.pid, signal.SIGINT)
        out, err = proc.communicate(timeout=8)
        assert proc.returncode == 0, err
        assert "child exit 0" in out
        assert "KeyboardInterrupt" not in err
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
