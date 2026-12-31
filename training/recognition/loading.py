"""CPU batch preparation. Cache only unaugmented BGR pixels at the requested resolution."""

import hashlib
import mmap
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from itertools import batched
from pathlib import Path

import numpy as np

from training.sampling.samples import read_batch, splice_province


def available_mib():
    """Use available host memory and the container allowance where present."""
    try:
        lines = Path("/proc/meminfo").read_text().splitlines()
        free = next(int(x.split()[1]) * 1024 for x in lines if x.startswith("MemAvailable:"))
        for folder, limit, current in (
            (Path("/sys/fs/cgroup"), "memory.max", "memory.current"),
            (Path("/sys/fs/cgroup/memory"), "memory.limit_in_bytes", "memory.usage_in_bytes"),
        ):
            if (folder / limit).is_file():
                cap = (folder / limit).read_text().strip()
                if cap != "max":
                    free = min(free, int(cap) - int((folder / current).read_text()))
        return max(0, free // 1024**2)
    except (OSError, ValueError, StopIteration):
        return 0


def queue_buffer(root, data, size, split, count):
    """Reuse raw crops only within one locked queue and one immutable code snapshot."""
    import fcntl

    directory = Path(root)
    info = directory.stat()
    if directory.is_symlink() or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise PermissionError("Expected a private queue cache directory")
    width, height = size
    key = hashlib.sha256(repr((size, split, count)).encode())
    for i in range(count):
        sample = data[i]
        # The ordered rows include geometry, scene hashes and archive member digests.
        key.update(repr(sample).encode())
        if isinstance(sample.path, Path) and not sample.scene_sha256:
            stat = sample.path.stat()
            key.update(repr((stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)).encode())
        key.update(b"\0")
    digest = key.digest()
    length = count * (1 + width * height * 3)
    total = length + len(digest)
    path = directory / f"{width}x{height}-{split}.bgr"
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "r+b", buffering=0) as file:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if os.fstat(fd).st_size != total or os.pread(fd, len(digest), length) != digest:
            file.truncate(0)
            # Preallocate before mapping. Sparse tmpfs files can cause SIGBUS on a later write.
            if min(available_mib() * 2**20, shutil.disk_usage(directory).free) < total + 4 * 2**30:
                raise OSError("Insufficient shared memory headroom")
            try:
                os.posix_fallocate(fd, 0, total)
                if os.pwrite(fd, digest, length) != len(digest):
                    raise OSError("Short cache header write")
            except OSError:
                file.truncate(0)
                raise
        return mmap.mmap(fd, length, access=mmap.ACCESS_WRITE)


def training_readers(device, size, training, validation=()):
    """Keep a shared per-process bound across train and val. Explicit zero disables either feature."""
    cuda = str(device).split(":")[0] == "cuda"
    prefetch = os.getenv("HIGGS_PREFETCH", "1" if cuda else "0") == "1"
    configured = os.getenv("HIGGS_CROP_CACHE_MIB")
    if configured is None:
        mib = min(8192, max(0, available_mib() - 4096) // 5) if cuda else 0
    else:
        mib = int(configured)
        if mib < 0:
            raise ValueError("HIGGS_CROP_CACHE_MIB must be non-negative")
    slots = (mib * 1024**2) // (size[0] * size[1] * 3 + 1)
    # Prioritize repeated full-scene decodes, including validation, over synthetic JPEGs.
    valid = min(len(validation), slots // 4)
    root = os.getenv("HIGGS_QUEUE_CACHE")

    def reader(data, split, capacity):
        count = min(len(data), capacity)
        buffer = None
        if root and count and hasattr(os, "posix_fallocate"):
            try:
                buffer = queue_buffer(root, data, size, split, count)
            except OSError as exc:
                print("queue cache unavailable", split, exc, flush=True)
                count = min(count, max(0, available_mib() - 4096) * 2**20 // 5 // (size[0] * size[1] * 3 + 1))
        result = CropReader(data, size, count, buffer=buffer)
        if buffer is not None:
            print("queue cache", split, "ready", int(result.ready.sum()), "/", count, flush=True)
        return result

    train = reader(training, "train", slots - valid)
    val = reader(validation, "val", slots - len(train.ready))
    if slots or prefetch:
        print("crop cache slots", len(train.ready), len(val.ready), "prefetch", prefetch, flush=True)
    if slots and os.getenv("HIGGS_CROP_WARMUP") == "1":
        with ThreadPoolExecutor(max_workers=4) as pool:
            for split, source in (("train", train), ("val", val)):
                missing = np.flatnonzero(source.ready == 0)
                for i, group in enumerate(batched(missing, 128), 1):
                    source.read(group, pool)
                    if i % 256 == 0 or i * 128 >= len(missing):
                        print("warmup", split, min(i * 128, len(missing)), "/", len(missing), flush=True)
    return train, val, prefetch


class CropReader:
    """One ordered sample pool, one size, one producer. The first rows are the real scenes."""

    def __init__(self, data, size, capacity=0, *, buffer=None):
        self.data = data
        self.size = size
        n = min(len(data), capacity)
        width, height = size
        if buffer is None:
            self.ready = np.zeros(n, dtype=np.uint8)
            self.pixels = np.empty((n, height, width, 3), dtype=np.uint8)
        else:
            self.ready = np.ndarray(n, dtype=np.uint8, buffer=buffer)
            self.pixels = np.ndarray((n, height, width, 3), dtype=np.uint8, buffer=buffer, offset=n)

    def read(self, group, pool):
        if not len(self.ready):
            return read_batch(self.data, group, self.size, pool)

        rows = np.asarray(group)
        ids = rows if rows.ndim == 1 else rows[:, 0]
        limit = len(self.ready)
        missing = [i for i in dict.fromkeys(rows.flat) if i >= limit or (i >= 0 and not self.ready[i])]
        extra = {}
        for i, image in zip(missing, pool.map(self._decode, missing), strict=True):
            if i < limit:
                self.pixels[i] = image
                self.ready[i] = 1
            else:
                extra[i] = image
        # Both paths make a fresh batch for in-place augmentation, including repeated IDs.
        if extra:
            images = np.stack([self.pixels[i] if i < limit else extra[i] for i in ids])
        else:
            images = self.pixels[ids]
        numbers = [self.data[i].number for i in ids]
        if rows.ndim == 2:
            for pos, partner in enumerate(rows[:, 1]):
                if partner >= 0:
                    other = self.pixels[partner] if partner < limit else extra[partner]
                    images[pos] = splice_province(images[pos], other, len(numbers[pos]))
                    numbers[pos] = numbers[pos][0] + self.data[partner].number[1:]
        return images, numbers, ids

    def _decode(self, index):
        return self.data[index].read(self.size)

    def batches(self, order, batch, pool, *, prefetch=False):
        groups = batched(order, batch)
        if not prefetch:
            for group in groups:
                yield self.read(group, pool)
            return
        # Keep augmentation RNG and CUDA on the consumer thread for exact checkpoint replay.
        # A separate coordinator avoids deadlocking even with a single decode worker.
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="crop-prefetch") as producer:
            pending = None
            for group in groups:
                current = pending.result() if pending is not None else None
                pending = producer.submit(self.read, group, pool)
                if current is not None:
                    yield current
            if pending is not None:
                yield pending.result()
