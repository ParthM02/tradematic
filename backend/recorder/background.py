"""Run blocking recorder I/O without letting a stuck SDK hold process shutdown open."""

import asyncio
import threading


async def call(function, *args):
    loop = asyncio.get_running_loop()
    result = loop.create_future()

    def finish(value, error):
        if result.done():
            return
        if error is None:
            result.set_result(value)
        else:
            result.set_exception(error)

    def run():
        try:
            value, error = function(*args), None
        except Exception as exc:  # noqa: BLE001 - deliver the exception to the caller.
            value, error = None, exc
        try:
            loop.call_soon_threadsafe(finish, value, error)
        except RuntimeError:
            pass  # The event loop has already closed during shutdown.

    threading.Thread(target=run, name="recorder-io", daemon=True).start()
    return await result
