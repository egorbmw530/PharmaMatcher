"""Время этапов и RSS процесса, без сканирования SQLite."""

from contextlib import contextmanager
from pathlib import Path
import threading
import time

import psutil

from .storage import atomic_json


class ResourceMonitor:
    def __init__(self, path):
        self.path = Path(path)
        self.process = psutil.Process()
        self.start = time.perf_counter()
        self.peak = 0
        self.minimum_available = psutil.virtual_memory().available
        self.stages = []
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._poll, daemon=True)
        self.thread.start()

    def sample(self):
        info = self.process.memory_info()
        self.peak = max(self.peak, info.rss, getattr(info, "peak_wset", 0))
        self.minimum_available = min(
            self.minimum_available, psutil.virtual_memory().available
        )

    def _poll(self):
        while not self.stop_event.wait(0.1):
            self.sample()

    def record(self):
        self.sample()
        value = dict(
            elapsed_seconds=time.perf_counter() - self.start,
            peak_rss_bytes=self.peak,
            minimum_system_available_bytes=self.minimum_available,
            stages=self.stages,
            rss_method="psutil rss sampled 0.1s and Windows peak_wset when available",
        )
        atomic_json(self.path, value)
        return value

    @contextmanager
    def stage(self, name):
        started = time.perf_counter()
        try:
            yield
        finally:
            self.sample()
            self.stages.append(
                dict(
                    stage=name,
                    seconds=time.perf_counter() - started,
                    peak_rss_bytes=self.peak,
                    system_available_bytes=psutil.virtual_memory().available,
                )
            )
            self.record()

    def close(self):
        self.stop_event.set()
        self.thread.join(timeout=1)
        return self.record()


def ensure_memory(required_bytes, label):
    available = psutil.virtual_memory().available
    if available < required_bytes:
        raise MemoryError(
            f"{label}: доступно {available} байт, требуется запас {required_bytes}"
        )
    return available
