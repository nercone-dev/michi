"""Downloads over plain HTTP(S), for data that is not on Hugging Face
(COCO images and annotations, DOCCI images)."""

import concurrent.futures
import http.client
import os
import shutil
import time
import urllib.error
import urllib.request
from typing import Callable, Iterable, Iterator, Optional, TypeVar

T = TypeVar("T")
U = TypeVar("U")


class Web:
    RETRIES: int = 5
    TIMEOUT: float = 60.0
    USER_AGENT: str = "michi-1-data/0.1"

    @staticmethod
    def get(url: str) -> Optional[bytes]:
        """The body of `url`; None after a 404 or repeated failures."""
        for attempt in range(Web.RETRIES):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": Web.USER_AGENT})
                with urllib.request.urlopen(req, timeout=Web.TIMEOUT) as r:
                    return r.read()
            except urllib.error.HTTPError as e:
                if e.code in (403, 404, 410):
                    return None
            except (OSError, ValueError, http.client.HTTPException):
                # HTTPException covers IncompleteRead (a body cut short).
                pass
            time.sleep(2 ** attempt)
        return None

    @staticmethod
    def file(url: str, path: str) -> str:
        """Download `url` to `path` once (kept for later runs), streaming to
        disk. Processes downloading the same file at once each write their
        own temporary file; the last rename wins with identical content."""
        if os.path.exists(path):
            return path
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        tmp = "%s.%d.part" % (path, os.getpid())
        for attempt in range(Web.RETRIES):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": Web.USER_AGENT})
                with urllib.request.urlopen(req, timeout=Web.TIMEOUT) as r, open(tmp, "wb") as f:
                    shutil.copyfileobj(r, f, 16 << 20)
                    length = r.headers.get("Content-Length")
                    size = f.tell()
                # A connection closed early ends the copy without an error:
                # a short file is not kept.
                if length is not None and size != int(length):
                    raise OSError("short download: %d of %s bytes" % (size, length))
                os.replace(tmp, path)
                return path
            except (OSError, ValueError, http.client.HTTPException):
                time.sleep(2 ** attempt)
        if os.path.exists(tmp):
            os.remove(tmp)
        raise OSError("cannot download " + url)

    @staticmethod
    def ordered_map(items: Iterable[T], func: Callable[[T], U], workers: int = 16) -> Iterator[U]:
        """`map(func, items)` on a thread pool, in order, keeping at most
        `4 * workers` items in flight (for network-bound `func`)."""
        with concurrent.futures.ThreadPoolExecutor(workers) as pool:
            pending = []
            for item in items:
                pending.append(pool.submit(func, item))
                if len(pending) >= 4 * workers:
                    yield pending.pop(0).result()
            for p in pending:
                yield p.result()
