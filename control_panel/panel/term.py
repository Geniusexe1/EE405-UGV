"""In-page terminals: pump bytes between a blocking remote shell (paramiko channel) and the asyncio event loop.

A "shell" is any object with blocking recv(n) -> bytes (b'' at the end), send(bytes), resize(cols, rows) and
close(). Reads and writes each have their own thread, so the event loop never blocks on the network. Output is
coalesced into one buffer and the reader pauses when the page cannot keep up (flow control, no unbounded memory).
"""
import asyncio
import logging
import queue
import threading

log = logging.getLogger('panel.term')
MAX_TERMS = 8                      # open terminals at once (each is one SSH connection to the robot)
HIGH_WATER = 1 << 20               # bytes buffered before the reader waits for the page
CHUNK = 64 * 1024


def clamp_size(cols, rows):
    """Query-string text -> a sane (cols, rows); bad values fall back to 80 x 24."""
    def one(v, lo, hi, default):
        try:
            return max(lo, min(hi, int(float(v))))
        except (TypeError, ValueError):
            return default
    return one(cols, 10, 500, 80), one(rows, 2, 200, 24)


class ShellPump:
    def __init__(self, shell, loop=None):
        self.shell = shell
        self.loop = loop or asyncio.get_running_loop()
        self._buf = bytearray()
        self._eof = False
        self._closed = False
        self._cv = threading.Condition()
        self._wake = asyncio.Event()
        self._wq = queue.Queue(maxsize=4096)
        threading.Thread(target=self._read, name='term-read', daemon=True).start()
        threading.Thread(target=self._write, name='term-write', daemon=True).start()

    def _poke(self):
        try:
            self.loop.call_soon_threadsafe(self._wake.set)
        except RuntimeError:                                 # the loop is already gone (shutdown)
            pass

    def _read(self):
        try:
            while not self._closed:
                data = self.shell.recv(32768)
                if not data:
                    break
                with self._cv:
                    self._cv.wait_for(lambda: len(self._buf) < HIGH_WATER or self._closed)
                    if self._closed:
                        break
                    self._buf += data
                self._poke()
        except Exception as e:                               # noqa: BLE001  (closing the channel ends recv with an error)
            if not self._closed:
                log.info('terminal read ended: %s', type(e).__name__)
        finally:
            with self._cv:
                self._eof = True
            self._poke()

    def _write(self):
        while True:
            item = self._wq.get()
            if item is None or self._closed:
                return
            try:
                if isinstance(item, tuple):
                    self.shell.resize(*item)
                else:
                    self.shell.send(item)
            except Exception as e:                           # noqa: BLE001
                if not self._closed:
                    log.info('terminal write ended: %s', type(e).__name__)
                self.close()
                return

    # ---- event-loop side ---------------------------------------------------------------------------------------
    async def chunks(self):
        """Output as it arrives, until the remote side ends (or close())."""
        while True:
            with self._cv:
                data = bytes(self._buf[:CHUNK])
                del self._buf[:CHUNK]
                done = (self._eof or self._closed) and not self._buf
                self._cv.notify_all()                        # the reader may be waiting for room
            if data:
                yield data
                continue
            if done:
                return
            await self._wake.wait()
            self._wake.clear()

    def write(self, data):
        if self._closed:
            return
        try:
            self._wq.put_nowait(bytes(data))
        except queue.Full:                                   # the remote side stopped reading: give up on it
            self.close()

    def resize(self, cols, rows):
        if not self._closed:
            try:
                self._wq.put_nowait((cols, rows))
            except queue.Full:
                pass

    @property
    def closed(self):
        return self._closed

    def close(self):
        """Close the channel (safe from any thread, more than once). Ends both threads and chunks()."""
        with self._cv:
            if self._closed:
                return
            self._closed = True
            self._cv.notify_all()
        try:
            self._wq.put_nowait(None)
        except queue.Full:
            pass
        threading.Thread(target=self._close_shell, daemon=True).start()   # a dead link can make close() block
        self._poke()

    def _close_shell(self):
        try:
            self.shell.close()
        except Exception:                                    # noqa: BLE001
            pass
