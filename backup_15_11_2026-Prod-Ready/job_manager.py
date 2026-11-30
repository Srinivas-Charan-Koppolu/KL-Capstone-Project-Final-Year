
"""
Bounded audio-job processing.

Each incoming audio chunk becomes an independent AudioJob. A fixed pool
of worker threads pulls jobs from a bounded queue, so:

  * independent chunks run concurrently (up to `workers`),
  * memory and latency cannot grow without limit (`max_queue`),
  * stale audio is reported instead of being processed late
    (`max_wait_s`),
  * every outcome is counted and observable.

All structured lifecycle traces are written through the shared
tracer.py module to test_results.txt.
"""

import logging
import queue
import threading
import time

from dataclasses import dataclass, field
from typing import Callable

from tracer import trace


logger = logging.getLogger(__name__)


# ============================================================
# TRACE HELPERS
# ============================================================

def trace_job(event: str, job=None, **details):
    """
    Write a structured job lifecycle event using the shared tracer.

    AudioJob metadata is included when a job is available.
    The tracer module supplies the timestamp and writes the JSON line.
    """

    metadata = job.metadata if job is not None else {}

    record = {
        "component": "job_manager",
        "job_id": job.job_id if job is not None else None,
        "room_id": metadata.get("room_id"),
        "sender": metadata.get("name"),
        "sender_sid": metadata.get("sender_sid"),
        "chunk_id": metadata.get("chunk_id"),
        "target_languages": (
            list(job.target_languages)
            if job is not None
            else None
        ),
        **details,
    }

    trace(event, **record)


def _elapsed_ms(start: float) -> float:
    """Return elapsed time in milliseconds."""

    return round(
        (time.perf_counter() - start) * 1000,
        3,
    )


# ============================================================
# EXCEPTIONS
# ============================================================

class QueueFullError(Exception):
    """Raised when the job queue is at capacity."""


# ============================================================
# AUDIO JOB
# ============================================================

@dataclass
class AudioJob:

    job_id: str
    audio: bytes
    metadata: dict
    target_languages: list[str]

    # Snapshot taken when the chunk was accepted:
    # {language: [socket ids]}
    recipients: dict[str, list[str]]

    received_at: float = field(
        default_factory=time.perf_counter
    )

    received_wall: float = field(
        default_factory=time.time
    )


# ============================================================
# JOB MANAGER
# ============================================================

class JobManager:

    def __init__(
        self,
        handler: Callable,
        on_expired: Callable,
        workers: int = 4,
        max_queue: int = 32,
        max_wait_s: float = 6.0,
    ):

        if workers < 1:
            raise ValueError(
                "workers must be at least 1."
            )

        if max_queue < 1:
            raise ValueError(
                "max_queue must be at least 1."
            )

        if max_wait_s < 0:
            raise ValueError(
                "max_wait_s cannot be negative."
            )

        self._handler = handler
        self._on_expired = on_expired

        self._queue: queue.Queue = queue.Queue(
            maxsize=max_queue
        )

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

        # ----------------------------------------------------
        # Initialization trace
        # ----------------------------------------------------

        trace_job(
            "job_manager_initialized",
            workers=self._workers_count,
            max_queue=self._queue.maxsize,
            max_wait_s=self._max_wait_s,
        )

    # ========================================================
    # START WORKERS
    # ========================================================

    def start(self):

        start_time = time.perf_counter()

        trace_job(
            "workers_starting",
            worker_count=self._workers_count,
            max_queue=self._queue.maxsize,
            max_wait_s=self._max_wait_s,
        )

        for index in range(self._workers_count):

            thread = threading.Thread(
                target=self._worker_loop,
                name=f"audio-worker-{index}",
                daemon=True,
            )

            thread.start()

            self._threads.append(thread)

            trace_job(
                "worker_started",
                worker_name=thread.name,
                worker_index=index,
            )

        startup_ms = _elapsed_ms(start_time)

        logger.info(
            "JobManager started: workers=%d max_queue=%d max_wait_s=%.1f",
            self._workers_count,
            self._queue.maxsize,
            self._max_wait_s,
        )

        trace_job(
            "workers_started",
            worker_count=self._workers_count,
            startup_duration_ms=startup_ms,
            worker_names=[
                thread.name
                for thread in self._threads
            ],
        )

    # ========================================================
    # SUBMIT JOB
    # ========================================================

    def submit(self, job: AudioJob):

        submit_start = time.perf_counter()

        trace_job(
            "job_submission_started",
            job,
            audio_size_bytes=len(job.audio),
            recipient_count=sum(
                len(sockets)
                for sockets in job.recipients.values()
            ),
            recipient_languages=list(
                job.recipients.keys()
            ),
            queue_size=self._queue.qsize(),
            max_queue=self._queue.maxsize,
        )

        try:

            self._queue.put_nowait(job)

        except queue.Full:

            self._bump("rejected")

            submission_duration_ms = _elapsed_ms(
                submit_start
            )

            trace_job(
                "job_rejected",
                job,
                reason="queue_full",
                queue_size=self._queue.qsize(),
                max_queue=self._queue.maxsize,
                submission_duration_ms=submission_duration_ms,
            )

            raise QueueFullError(
                "Server is busy; chunk rejected."
            )

        # Count only successfully accepted jobs.
        self._bump("submitted")

        submission_duration_ms = _elapsed_ms(
            submit_start
        )

        trace_job(
            "job_submitted",
            job,
            audio_size_bytes=len(job.audio),
            recipient_count=sum(
                len(sockets)
                for sockets in job.recipients.values()
            ),
            recipient_languages=list(
                job.recipients.keys()
            ),
            queue_size=self._queue.qsize(),
            max_queue=self._queue.maxsize,
            submission_duration_ms=submission_duration_ms,
        )

    # ========================================================
    # QUEUE STATISTICS
    # ========================================================

    def stats(self) -> dict:

        with self._lock:

            result = {
                **self._counters,
                "pending": self._queue.qsize(),
                "running": self._running,
                "workers": self._workers_count,
                "max_queue": self._queue.maxsize,
            }

        trace_job(
            "queue_statistics",
            **result,
        )

        return result

    # ========================================================
    # COUNTER HELPER
    # ========================================================

    def _bump(self, key: str):

        with self._lock:

            self._counters[key] += 1

    # ========================================================
    # WORKER LOOP
    # ========================================================

    def _worker_loop(self):

        worker_name = threading.current_thread().name

        trace_job(
            "worker_loop_started",
            worker_name=worker_name,
        )

        while True:

            # ------------------------------------------------
            # Wait for a job
            # ------------------------------------------------

            job: AudioJob = self._queue.get()

            queue_wait_ms = round(
                (time.perf_counter() - job.received_at) * 1000,
                3,
            )

            trace_job(
                "worker_picked_job",
                job,
                worker_name=worker_name,
                queue_wait_ms=queue_wait_ms,
                remaining_queue_size=self._queue.qsize(),
            )

            try:

                # ================================================
                # CHECK JOB EXPIRATION
                # ================================================

                if queue_wait_ms / 1000 > self._max_wait_s:

                    self._bump("expired")

                    trace_job(
                        "job_expired",
                        job,
                        worker_name=worker_name,
                        queue_wait_ms=queue_wait_ms,
                        max_wait_ms=round(
                            self._max_wait_s * 1000,
                            3,
                        ),
                        total_job_duration_ms=_elapsed_ms(
                            job.received_at
                        ),
                    )

                    # --------------------------------------------
                    # Notify expiration callback
                    # --------------------------------------------

                    callback_start = time.perf_counter()

                    try:

                        self._on_expired(
                            job,
                            queue_wait_ms,
                        )

                        trace_job(
                            "expiration_callback_completed",
                            job,
                            worker_name=worker_name,
                            callback_duration_ms=_elapsed_ms(
                                callback_start
                            ),
                        )

                    except Exception as exc:

                        logger.exception(
                            "Expiration callback failed for job %s.",
                            job.job_id,
                        )

                        trace_job(
                            "expiration_callback_failed",
                            job,
                            worker_name=worker_name,
                            callback_duration_ms=_elapsed_ms(
                                callback_start
                            ),
                            error_type=type(exc).__name__,
                            error=str(exc)[:300],
                        )

                    continue

                # ================================================
                # MARK JOB AS RUNNING
                # ================================================

                with self._lock:

                    self._running += 1

                    running_jobs = self._running

                trace_job(
                    "job_processing_started",
                    job,
                    worker_name=worker_name,
                    queue_wait_ms=queue_wait_ms,
                    running_jobs=running_jobs,
                )

                # ================================================
                # EXECUTE JOB HANDLER
                # ================================================

                processing_start = time.perf_counter()

                try:

                    status = self._handler(
                        job,
                        queue_wait_ms,
                    )

                    processing_duration_ms = _elapsed_ms(
                        processing_start
                    )

                    total_job_duration_ms = _elapsed_ms(
                        job.received_at
                    )

                    failed = status == "failed"

                    self._bump(
                        "failed" if failed else "completed"
                    )

                    trace_job(
                        (
                            "job_processing_failed"
                            if failed
                            else "job_processing_completed"
                        ),
                        job,
                        worker_name=worker_name,
                        status=(
                            "failed"
                            if failed
                            else str(status)
                            if status is not None
                            else "completed"
                        ),
                        queue_wait_ms=queue_wait_ms,
                        processing_duration_ms=processing_duration_ms,
                        total_job_duration_ms=total_job_duration_ms,
                    )

                except Exception as exc:

                    processing_duration_ms = _elapsed_ms(
                        processing_start
                    )

                    total_job_duration_ms = _elapsed_ms(
                        job.received_at
                    )

                    self._bump("failed")

                    logger.exception(
                        "Job %s crashed.",
                        job.job_id,
                    )

                    trace_job(
                        "job_processing_failed",
                        job,
                        worker_name=worker_name,
                        status="failed",
                        queue_wait_ms=queue_wait_ms,
                        processing_duration_ms=processing_duration_ms,
                        total_job_duration_ms=total_job_duration_ms,
                        error_type=type(exc).__name__,
                        error=str(exc)[:300],
                    )

                finally:

                    # --------------------------------------------
                    # Decrease running count
                    # --------------------------------------------

                    with self._lock:

                        self._running -= 1

                        running_jobs = self._running

                    trace_job(
                        "job_worker_released",
                        job,
                        worker_name=worker_name,
                        running_jobs=running_jobs,
                    )

            except Exception as exc:

                logger.exception(
                    "Worker loop error for job %s.",
                    job.job_id,
                )

                trace_job(
                    "worker_loop_error",
                    job,
                    worker_name=worker_name,
                    error_type=type(exc).__name__,
                    error=str(exc)[:300],
                )

            finally:

                # ================================================
                # MARK QUEUE TASK AS DONE
                # ================================================

                self._queue.task_done()

                trace_job(
                    "queue_task_done",
                    job,
                    worker_name=worker_name,
                    remaining_queue_size=self._queue.qsize(),
                    total_job_duration_ms=_elapsed_ms(
                        job.received_at
                    ),
                )





# 
# """
# Bounded audio-job processing.

# Each incoming audio chunk becomes an independent AudioJob. A fixed pool
# of worker threads pulls jobs from a bounded queue, so:

#   * independent chunks run concurrently (up to `workers`),
#   * memory and latency cannot grow without limit (`max_queue`),
#   * stale audio is reported instead of being processed late
#     (`max_wait_s`),
#   * every outcome is counted and observable.
# """

# import logging
# import queue
# import threading
# import time
# from dataclasses import dataclass, field
# from typing import Callable

# logger = logging.getLogger(__name__)


# class QueueFullError(Exception):
#     """Raised when the job queue is at capacity."""


# @dataclass
# class AudioJob:
#     job_id: str
#     audio: bytes
#     metadata: dict
#     target_languages: list[str]
#     # Snapshot taken when the chunk was accepted: {language: [socket ids]}
#     recipients: dict[str, list[str]]
#     received_at: float = field(default_factory=time.perf_counter)
#     received_wall: float = field(default_factory=time.time)


# class JobManager:
#     def __init__(
#         self,
#         handler: Callable[[AudioJob, float], None],
#         on_expired: Callable[[AudioJob, float], None],
#         workers: int = 4,
#         max_queue: int = 32,
#         max_wait_s: float = 6.0,
#     ):
#         self._handler = handler
#         self._on_expired = on_expired
#         self._queue: queue.Queue = queue.Queue(maxsize=max_queue)
#         self._workers_count = workers
#         self._max_wait_s = max_wait_s
#         self._threads: list[threading.Thread] = []

#         self._lock = threading.Lock()
#         self._running = 0
#         self._counters = {
#             "submitted": 0,
#             "completed": 0,
#             "failed": 0,
#             "rejected": 0,
#             "expired": 0,
#         }

#     def start(self):
#         for index in range(self._workers_count):
#             thread = threading.Thread(
#                 target=self._worker_loop,
#                 name=f"audio-worker-{index}",
#                 daemon=True,
#             )
#             thread.start()
#             self._threads.append(thread)

#         logger.info(
#             "JobManager started: workers=%d max_queue=%d max_wait_s=%.1f",
#             self._workers_count,
#             self._queue.maxsize,
#             self._max_wait_s,
#         )

#     def submit(self, job: AudioJob):
#         try:
#             self._queue.put_nowait(job)
#         except queue.Full:
#             self._bump("rejected")
#             raise QueueFullError("Server is busy; chunk rejected.")

#         self._bump("submitted")

#     def stats(self) -> dict:
#         with self._lock:
#             return {
#                 **self._counters,
#                 "pending": self._queue.qsize(),
#                 "running": self._running,
#                 "workers": self._workers_count,
#                 "max_queue": self._queue.maxsize,
#             }

#     # --------------------------------------------------------

#     def _bump(self, key: str):
#         with self._lock:
#             self._counters[key] += 1

#     def _worker_loop(self):
#         while True:
#             job: AudioJob = self._queue.get()
#             queue_wait_ms = (time.perf_counter() - job.received_at) * 1000

#             try:
#                 if queue_wait_ms / 1000 > self._max_wait_s:
#                     self._bump("expired")
#                     self._on_expired(job, queue_wait_ms)
#                     continue

#                 with self._lock:
#                     self._running += 1

#                 try:
#                     status = self._handler(job, queue_wait_ms)
#                     self._bump("failed" if status == "failed" else "completed")
#                 except Exception:
#                     self._bump("failed")
#                     logger.exception("Job %s crashed.", job.job_id)
#                 finally:
#                     with self._lock:
#                         self._running -= 1
#             except Exception:
#                 logger.exception("Worker loop error for job %s.", job.job_id)
#             finally:
#                 self._queue.task_done()
