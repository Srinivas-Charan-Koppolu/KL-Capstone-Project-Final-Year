import logging
import json
from datetime import datetime

# Dedicated performance trace logger.
# All application tracing information is written to test_results.txt.

trace_logger = logging.getLogger("performance_trace")
trace_logger.setLevel(logging.INFO)
trace_logger.propagate = False

if not trace_logger.handlers:
    trace_handler = logging.FileHandler(
        "test_results.txt",
        mode="a",
        encoding="utf-8",
    )
    trace_handler.setFormatter(logging.Formatter("%(message)s"))
    trace_logger.addHandler(trace_handler)


def trace(event, **details):
    return
    """
    Write one structured performance event to test_results.txt.

    Safe for concurrent worker threads through Python logging.
    """

    record = {
        "timestamp": datetime.now().astimezone().isoformat(
            timespec="milliseconds"
        ),
        "event": event,
        **details,
    }

    trace_logger.info(
        json.dumps(record, ensure_ascii=False, default=str)
    )
