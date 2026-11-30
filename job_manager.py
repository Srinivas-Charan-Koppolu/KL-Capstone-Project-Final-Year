
import queue
import threading
import time
import uuid

from dataclasses import dataclass, field

from config import Config


# ==========================================================
# AUDIO JOB
# ==========================================================

@dataclass
class AudioJob:

    audio: bytes

    metadata: dict = field(default_factory=dict)

    target_languages: list = field(default_factory=list)

    recipients: dict = field(default_factory=dict)

    job_id: str = field(
        default_factory=lambda: str(uuid.uuid4())
    )

    received_at: float = field(
        default_factory=time.perf_counter
    )

    received_wall: float = field(
        default_factory=time.time
    )


# ==========================================================
# JOB MANAGER
# ==========================================================

class JobManager:
    """
    Bounded audio job queue with multiple worker threads.
    """

    def __init__(
        self,
        handler,
        workers=None,
        max_queue=None,
        max_wait_s=None,
        auto_start=True
    ):

        self.handler = handler

        self.workers_count = (
            workers if workers is not None
            else Config.JOB_WORKERS
        )

        self.max_queue = (
            max_queue if max_queue is not None
            else Config.JOB_QUEUE_MAX
        )

        self.max_wait_s = (
            max_wait_s if max_wait_s is not None
            else Config.JOB_MAX_WAIT_S
        )

        if self.workers_count < 1:
            raise ValueError("At least one worker is required.")

        if self.max_queue < 1:
            raise ValueError("Queue size must be at least one.")

        if self.max_wait_s <= 0:
            raise ValueError("Maximum job wait time must be positive.")

        self.job_queue = queue.Queue(
            maxsize=self.max_queue
        )

        self.threads = []

        self.lock = threading.Lock()

        self.running = False

        self.stats_data = {
            "submitted": 0,
            "completed": 0,
            "failed": 0,
            "rejected": 0,
            "expired": 0
        }

        if auto_start:
            self.start()

    # ------------------------------------------------------
    # START WORKERS
    # ------------------------------------------------------

    def start(self):

        with self.lock:

            if self.running:
                return

            self.running = True

            for index in range(self.workers_count):

                worker = threading.Thread(
                    target=self._worker,
                    name=f"AudioWorker-{index + 1}",
                    daemon=True
                )

                self.threads.append(worker)

                worker.start()

    # ------------------------------------------------------
    # SUBMIT AUDIO JOB
    # ------------------------------------------------------

    def submit(self, job):
        """
        Add a job to the bounded queue.

        Raises:
            queue.Full: If the queue has no available space.
            RuntimeError: If the manager is stopped.
        """

        if not isinstance(job, AudioJob):
            raise TypeError("Expected an AudioJob instance.")

        with self.lock:

            if not self.running:
                raise RuntimeError("Job manager is not running.")

            try:
                self.job_queue.put_nowait(job)

            except queue.Full:

                self.stats_data["rejected"] += 1

                raise

            self.stats_data["submitted"] += 1

        return job.job_id

    # ------------------------------------------------------
    # WORKER LOOP
    # ------------------------------------------------------

    def _worker(self):

        while True:

            try:
                job = self.job_queue.get(timeout=0.5)

            except queue.Empty:

                with self.lock:
                    if not self.running:
                        return

                continue

            try:

                # Reject jobs that have waited too long.
                queue_wait = (
                    time.perf_counter() - job.received_at
                )

                if queue_wait > self.max_wait_s:

                    with self.lock:
                        self.stats_data["expired"] += 1

                    continue

                # Process the job.
                self.handler(job)

                with self.lock:
                    self.stats_data["completed"] += 1

            except Exception:

                with self.lock:
                    self.stats_data["failed"] += 1

                import logging

                logging.exception(
                    "Audio job failed: %s",
                    job.job_id
                )

            finally:

                self.job_queue.task_done()

    # ------------------------------------------------------
    # GET QUEUE STATISTICS
    # ------------------------------------------------------

    def get_stats(self):

        with self.lock:

            stats = self.stats_data.copy()

            stats.update({
                "pending": self.job_queue.qsize(),
                "workers": self.workers_count,
                "running": self.running,
                "max_queue": self.max_queue
            })

            return stats

    # Compatibility alias for code using stats().
    def stats(self):

        return self.get_stats()

    # ------------------------------------------------------
    # SHUTDOWN
    # ------------------------------------------------------

    def shutdown(self, wait=True, timeout=None):
        """
        Stop accepting new jobs and allow workers to finish
        queued jobs before exiting.

        timeout=None waits without a fixed deadline.
        """

        with self.lock:
            self.running = False

            threads = list(self.threads)

        if wait:

            for worker in threads:
                worker.join(timeout=timeout)

        self.threads = [
            worker for worker in threads
            if worker.is_alive()
        ]
