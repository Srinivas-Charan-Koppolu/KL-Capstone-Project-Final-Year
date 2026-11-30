"""
Bounded audio-job processing.

Each incoming audio chunk becomes an independent AudioJob. A fixed pool
of worker threads pulls jobs from a bounded queue, so:

  * independent chunks run concurrently (up to `workers`),
  * memory and latency cannot grow without limit (`max_queue`),
  * stale audio is reported instead of being processed late
    (`max_wait_s`),
  * every outcome is counted and observable.
"""

import logging
import queue
import threading
import time
from dataclasses import dataclass, field
from typing import Callable

logger = logging.getLogger(__name__)


class QueueFullError(Exception):
    """Raised when the job queue is at capacity."""


@dataclass
class AudioJob:
    job_id: str
    audio: bytes
    metadata: dict
    target_languages: list[str]
    # Snapshot taken when the chunk was accepted: {language: [socket ids]}
    recipients: dict[str, list[str]]
    received_at: float = field(default_factory=time.perf_counter)
    received_wall: float = field(default_factory=time.time)


class JobManager:
    def __init__(
        self,
        handler: Callable[[AudioJob, float], None],
        on_expired: Callable[[AudioJob, float], None],
        workers: int = 4,
        max_queue: int = 32,
        max_wait_s: float = 6.0,
    ):
        self._handler = handler
        self._on_expired = on_expired
        self._queue: queue.Queue = queue.Queue(maxsize=max_queue)
        self._workers_count = workers
        self._max_wait_s = max_wait_s
        self._threads: list[threading.Thread] = []

        self._lock = threading.Lock()
        self._running = 0
        self._counters = {
            "submitted": 0,
            "completed": 0,
            "failed": 0,
            "rejected": 0,
            "expired": 0,
        }

    def start(self):
        for index in range(self._workers_count):
            thread = threading.Thread(
                target=self._worker_loop,
                name=f"audio-worker-{index}",
                daemon=True,
            )
            thread.start()
            self._threads.append(thread)

        logger.info(
            "JobManager started: workers=%d max_queue=%d max_wait_s=%.1f",
            self._workers_count,
            self._queue.maxsize,
            self._max_wait_s,
        )

    def submit(self, job: AudioJob):
        try:
            self._queue.put_nowait(job)
        except queue.Full:
            self._bump("rejected")
            raise QueueFullError("Server is busy; chunk rejected.")

        self._bump("submitted")

    def stats(self) -> dict:
        with self._lock:
            return {
                **self._counters,
                "pending": self._queue.qsize(),
                "running": self._running,
                "workers": self._workers_count,
                "max_queue": self._queue.maxsize,
            }

    # --------------------------------------------------------

    def _bump(self, key: str):
        with self._lock:
            self._counters[key] += 1

    def _worker_loop(self):
        while True:
            job: AudioJob = self._queue.get()
            queue_wait_ms = (time.perf_counter() - job.received_at) * 1000

            try:
                if queue_wait_ms / 1000 > self._max_wait_s:
                    self._bump("expired")
                    self._on_expired(job, queue_wait_ms)
                    continue

                with self._lock:
                    self._running += 1

                try:
                    status = self._handler(job, queue_wait_ms)
                    self._bump("failed" if status == "failed" else "completed")
                except Exception:
                    self._bump("failed")
                    logger.exception("Job %s crashed.", job.job_id)
                finally:
                    with self._lock:
                        self._running -= 1
            except Exception:
                logger.exception("Worker loop error for job %s.", job.job_id)
            finally:
                self._queue.task_done()
