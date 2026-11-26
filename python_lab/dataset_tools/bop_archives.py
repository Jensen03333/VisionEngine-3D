"""Seekable access to pinned official BOP ZIPs, without fetching complete datasets."""
from collections import OrderedDict
from contextlib import contextmanager
import io
from pathlib import Path
import time
import zipfile

import requests


ARCHIVES = {
    "tless": ("5fd309a04476a842d93abfb584fba9ee7caecdf1",
              {"test": ("tless_test_primesense_bop19.zip", 825276992), "models": ("tless_models.zip", 33468762)}),
}


class RangeFile(io.RawIOBase):
    def __init__(self, url, size):
        self.url, self.size, self.pos = url, size, 0
        self.session = requests.Session()
        self.cache = OrderedDict()
        self.transferred = 0

    def close(self):
        self.session.close()
        super().close()

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = (0, self.pos, self.size)[whence] + offset
        if self.pos < 0:
            raise OSError("negative ZIP offset")
        return self.pos

    def read(self, size=-1):
        end = self.size if size < 0 else min(self.size, self.pos + size)
        start = self.pos
        if end <= start:
            return b""
        for base, data in list(self.cache.items()):
            if base <= start and end <= base + len(data):
                self.cache.move_to_end(base)
                self.pos = end
                return data[start-base:end-base]
        last = min(self.size, max(end, start + 128 * 1024)) - 1
        expected = f"bytes {start}-{last}/{self.size}"
        for attempt in range(4):
            try:
                with self.session.get(self.url, params={"ve_range": f"{start}-{last}"},
                                      headers={"Range": f"bytes={start}-{last}", "Accept-Encoding": "identity"},
                                      stream=True, timeout=(12, 45)) as response:
                    if response.status_code != 206 or response.headers.get("Content-Range") != expected:
                        raise OSError(f"Expected {expected}, HTTP {response.status_code}")
                    data = response.content
                if len(data) != last - start + 1:
                    raise OSError("Short range response")
                break
            except (OSError, requests.RequestException):
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)
        self.cache[start] = data
        while len(self.cache) > 5:
            self.cache.popitem(last=False)
        self.transferred += len(data)
        self.pos = end
        return data[:end-start]


@contextmanager
def open_archive(dataset, kind, local=None):
    revision, entries = ARCHIVES[dataset]
    name, size = entries[kind]
    if local:
        with zipfile.ZipFile(Path(local) / name) as z:
            yield z
    else:
        url = f"https://huggingface.co/datasets/bop-benchmark/{dataset}/resolve/{revision}/{name}"
        with RangeFile(url, size) as remote, zipfile.ZipFile(remote) as z:
            yield z
        print(f"{name}: {remote.transferred:,} bytes transferred", flush=True)
