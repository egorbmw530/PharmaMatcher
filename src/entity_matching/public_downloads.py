"""Bounded public downloads with explicit network, atomic cache and persistent budget."""

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from urllib.parse import urlsplit

from .integrity import sha256_file
from .storage import atomic_json


class PublicDownloader:
    def __init__(
        self,
        root,
        enabled=False,
        spacing=1.0,
        retries=1,
        max_file_bytes=500_000_000,
        max_total_bytes=5_000_000_000,
    ):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.enabled = enabled
        self.spacing = spacing
        self.retries = retries
        self.max_file_bytes = max_file_bytes
        self.max_total_bytes = max_total_bytes
        self.last = 0.0

    def fetch(self, url, source, version=None, expected_bytes=None, retry_failed=False):
        if urlsplit(url).scheme != "https":
            raise ValueError("Only public HTTPS URLs")
        key = hashlib.sha256(url.encode()).hexdigest()
        meta_path = self.root / (key + ".json")
        blob = self.root / (key + ".raw")
        previous_attempts = []
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta["status"] == "received":
                if not blob.exists() or sha256_file(blob) != meta["sha256"]:
                    raise ValueError("Corrupt download " + url)
                return blob, meta
            previous_attempts = meta.get("attempts", [])
            if not self.enabled or not retry_failed:
                return None, meta
            if len(previous_attempts) >= 2:
                return None, meta
            if previous_attempts and previous_attempts[-1].get("http_status") == 429:
                elapsed = (
                    datetime.now(timezone.utc)
                    - datetime.fromisoformat(meta["retrieved_at"])
                ).total_seconds()
                advertised = previous_attempts[-1].get("retry_after")
                cooldown = max(60, int(advertised)) if str(advertised).isdigit() else 60
                if elapsed < cooldown:
                    raise RuntimeError("Respect server Retry-After cooldown")
        if not self.enabled:
            raise FileNotFoundError("Offline cache missing: " + url)
        total = sum(p.stat().st_size for p in self.root.glob("*.raw"))
        if expected_bytes and (
            expected_bytes > self.max_file_bytes
            or total + expected_bytes > self.max_total_bytes
        ):
            raise ValueError("Download exceeds authorized size budget")
        meta = dict(
            url=url,
            source=source,
            source_version=version,
            retrieved_at=datetime.now(timezone.utc).isoformat(),
            publication_date=None,
            record_id=key,
            status="failed",
            attempts=previous_attempts,
            raw_file=blob.name,
        )
        pending = blob.with_suffix(".pending")
        for attempt in range(self.retries + 1):
            time.sleep(max(0, self.spacing - (time.monotonic() - self.last)))
            self.last = time.monotonic()
            try:
                request = Request(
                    url,
                    headers={
                        "User-Agent": "PharmaSpotted-research/1.0",
                        "Accept": "*/*",
                    },
                )
                with urlopen(request, timeout=40) as response:
                    declared = int(response.headers.get("Content-Length", 0))
                    if (
                        declared > self.max_file_bytes
                        or total + declared > self.max_total_bytes
                    ):
                        raise ValueError("Declared size exceeds authorized budget")
                    written = 0
                    with pending.open("wb") as stream:
                        while True:
                            block = response.read(1024 * 1024)
                            if not block:
                                break
                            written += len(block)
                            if (
                                written > self.max_file_bytes
                                or total + written > self.max_total_bytes
                            ):
                                raise ValueError(
                                    "Streaming size exceeds authorized budget"
                                )
                            stream.write(block)
                    if expected_bytes is not None and written != expected_bytes:
                        raise ValueError("Source size mismatch")
                    pending.replace(blob)
                    meta.update(
                        status="received",
                        http_status=response.status,
                        bytes=written,
                        sha256=sha256_file(blob),
                        content_type=response.headers.get("Content-Type"),
                        etag=response.headers.get("ETag"),
                    )
                break
            except (HTTPError, URLError, TimeoutError, OSError, ValueError) as exc:
                meta["attempts"].append(
                    dict(
                        attempt=len(meta["attempts"]) + 1,
                        error=str(exc),
                        http_status=getattr(exc, "code", None),
                        retry_after=exc.headers.get("Retry-After")
                        if isinstance(exc, HTTPError)
                        else None,
                    )
                )
                # Access controls and throttling are not retried/bypassed.
                if isinstance(exc, ValueError) or getattr(exc, "code", None) in (
                    401,
                    403,
                    404,
                    429,
                ):
                    break
                if attempt < self.retries:
                    time.sleep(2)
        atomic_json(meta_path, meta)
        print(source, meta["status"], meta.get("bytes", 0), url[:105], flush=True)
        return (blob if meta["status"] == "received" else None), meta

    def json(self, url, source, version=None):
        path, meta = self.fetch(url, source, version)
        return (json.loads(path.read_text(encoding="utf-8")) if path else None), meta
