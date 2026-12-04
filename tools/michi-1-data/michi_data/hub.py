"""Reading rows from files of Hugging Face dataset repositories.

Files are read as streams over HTTP, so that a source needs to transfer
only as much of a file as it uses. A stream that breaks is opened again
and the rows already read are skipped.
"""

import fnmatch
import gzip
import io
import json
import tarfile
import time
from typing import Any, BinaryIO, Dict, Iterator, List, Optional

import pyarrow as pa
import pyarrow.parquet as pq
import zstandard
from huggingface_hub import HfApi, HfFileSystem

Row = Dict[str, Any]


class Hub:
    """Lists and reads the files of dataset repositories."""

    RETRIES: int = 20
    BLOCK_SIZE: int = 16 << 20

    def __init__(self) -> None:
        self.api: HfApi = HfApi()
        self.fs: HfFileSystem = HfFileSystem(block_size=Hub.BLOCK_SIZE)
        self._lists: Dict[str, List[str]] = {}

    def files(self, repo: str, patterns: List[str], revision: Optional[str] = None) -> List[str]:
        """The files of `repo` matching any of `patterns`, sorted by name."""
        key = repo + "@" + (revision or "")
        if key not in self._lists:
            self._lists[key] = sorted(self.api.list_repo_files(repo, repo_type="dataset", revision=revision))
        return [f for f in self._lists[key] if any(fnmatch.fnmatchcase(f, p) for p in patterns)]

    def path(self, repo: str, file: str, revision: Optional[str] = None) -> str:
        rev = "@" + revision.replace("/", "%2F") if revision else ""
        return "datasets/" + repo + rev + "/" + file

    def rows(self, repo: str, file: str, revision: Optional[str] = None, columns: Optional[List[str]] = None) -> Iterator[Row]:
        """The rows of one file; retries a broken stream from where it stopped.
        `columns` limits a parquet file to those columns (only they are
        transferred)."""
        done = 0
        failures = 0
        while True:
            try:
                n = 0
                for row in self._read(self.path(repo, file, revision), file, columns):
                    n += 1
                    if n <= done:
                        continue
                    done = n
                    yield row
                return
            except (OSError, ValueError, EOFError, tarfile.TarError, zstandard.ZstdError) as e:
                failures += 1
                if failures > Hub.RETRIES:
                    raise
                print("retry %d of %s/%s after %d rows: %s" % (failures, repo, file, done, str(e)[:200]), flush=True)
                time.sleep(min(60, 2 ** failures))

    def _read(self, path: str, name: str, columns: Optional[List[str]]) -> Iterator[Row]:
        with self.fs.open(path, "rb") as raw:
            if name.endswith(".parquet"):
                yield from Hub._parquet(raw, columns)
            elif name.endswith(".arrow"):
                yield from Hub._arrow_stream(raw)
            elif name.endswith(".tar"):
                yield from Hub._tar(raw)
            elif name.endswith(".json"):
                yield from Hub._json_array(raw)
            else:
                yield from Hub._jsonl(Hub._decompressed(raw, name))

    @staticmethod
    def _decompressed(raw: BinaryIO, name: str) -> BinaryIO:
        if name.endswith(".gz"):
            return gzip.GzipFile(fileobj=raw)  # type: ignore[return-value]
        if name.endswith(".zst"):
            return zstandard.ZstdDecompressor().stream_reader(raw)  # type: ignore[return-value]
        return raw

    @staticmethod
    def _parquet(raw: BinaryIO, columns: Optional[List[str]]) -> Iterator[Row]:
        pf = pq.ParquetFile(raw)
        for g in range(pf.num_row_groups):
            yield from pf.read_row_group(g, columns=columns).to_pylist()

    @staticmethod
    def _arrow_stream(raw: BinaryIO) -> Iterator[Row]:
        """Arrow IPC stream files (what `datasets` saves with `save_to_disk`)."""
        reader = pa.ipc.open_stream(raw)
        for batch in reader:
            yield from batch.to_pylist()

    @staticmethod
    def encodable(value: Any) -> bool:
        """Whether `value` (parsed JSON) can be written as UTF-8 JSON; a
        lone surrogate in one of its strings cannot."""
        try:
            json.dumps(value, ensure_ascii=False).encode("utf-8")
            return True
        except UnicodeEncodeError:
            return False

    @staticmethod
    def _jsonl(raw: BinaryIO) -> Iterator[Row]:
        for line in io.BufferedReader(raw, 1 << 20):  # type: ignore[arg-type]
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            # A `\udXXX` escape can decode to a lone surrogate, which
            # cannot be written as UTF-8; such rows are skipped.
            if (b"\\ud" not in line and b"\\uD" not in line) or Hub.encodable(row):
                yield row

    @staticmethod
    def _json_array(raw: BinaryIO) -> Iterator[Row]:
        data = json.load(raw)
        if isinstance(data, dict):
            data = [data]
        for row in data:
            if Hub.encodable(row):
                yield row

    @staticmethod
    def _tar(raw: BinaryIO) -> Iterator[Row]:
        """WebDataset-style tar: members with the same stem form one row,
        keyed by extension (`json` is parsed, the rest stay bytes)."""
        row: Row = {}
        stem: Optional[str] = None
        with tarfile.open(fileobj=raw, mode="r|") as tf:
            for m in tf:
                if not m.isfile():
                    continue
                s, _, ext = m.name.rpartition(".")
                if stem is not None and s != stem:
                    yield row
                    row = {}
                stem = s
                f = tf.extractfile(m)
                data = f.read() if f is not None else b""
                row["__key__"] = s
                row[ext] = json.loads(data) if ext == "json" else data
        if row:
            yield row
