"""Pinned upstream releases, a streaming archive reader and the original performer split."""
import hashlib
import io
import re
import time

import requests
from urllib3.exceptions import HTTPError as Urllib3HTTPError

HUMAN_REV = '6733128a3d8a523b1418b06bca3cdf61c8b0987f'
BONES_REV = '2f59b2077b9da34dd4e43618e705c7cb962c9a66'


def url(repo, revision, name, dataset=False):
    return f'https://huggingface.co/{"datasets/" if dataset else ""}{repo}/resolve/{revision}/{name}?download=true'


class RemoteParts(io.RawIOBase):
    """Sequential, resumable byte-range reader over one or more archive parts."""
    def __init__(self, urls, token):
        self.urls, self.token = urls, token
        self.part, self.offset, self.total = 0, 0, 0
        self.response = None
        self.last_report = time.monotonic()

    def readable(self):
        return True

    def readinto(self, buffer):
        if self.part >= len(self.urls):
            return 0
        for attempt in range(4):
            try:
                if self.response is None:
                    self.response = requests.get(self.urls[self.part], stream=True, timeout=(30, 120),
                        headers={'Authorization': 'Bearer ' + self.token, 'Range': f'bytes={self.offset}-'})
                    self.response.raise_for_status()
                    if self.offset and not self.response.headers.get('Content-Range', '').startswith(f'bytes {self.offset}-'):
                        raise ValueError('Server did not honor resume offset')
                data = self.response.raw.read(len(buffer))
                if not data:
                    self.response.close()
                    self.response = None
                    self.part += 1
                    self.offset = 0
                    return self.readinto(buffer)
                buffer[:len(data)] = data
                self.offset += len(data)
                self.total += len(data)
                if time.monotonic() - self.last_report > 30:
                    print(f'Streamed {self.total / 2**30:.2f} GiB (part {self.part})', flush=True)
                    self.last_report = time.monotonic()
                return len(data)
            except (requests.RequestException, Urllib3HTTPError, OSError) as error:
                if self.response is not None:
                    self.response.close()
                self.response = None
                if attempt == 3:
                    raise
                print(f'Resuming archive after {type(error).__name__} at byte {self.offset}', flush=True)
                time.sleep(min(2**attempt, 8))
        raise RuntimeError('unreachable')

    def close(self):
        if self.response is not None:
            self.response.close()
        super().close()


def split_for(name):
    performer = re.search(r'__A\d+', name)
    if not performer:
        raise ValueError(f'No performer ID: {name}')
    bucket = int(hashlib.sha256(performer.group().encode()).hexdigest()[:8], 16) % 10
    return 'test' if bucket == 0 else 'validation' if bucket == 1 else 'train'
