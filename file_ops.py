"""Bounded retries for transient Windows file access and sharing errors."""
import time


def retry_busy(operation, *args, **kwargs):
    # A reader can briefly deny delete/rename access. Retry the same atomic
    # operation, never fall back to deleting or rewriting the destination.
    for attempt in range(6):
        try:
            return operation(*args, **kwargs)
        except PermissionError as error:
            if getattr(error, "winerror", None) not in (5, 32, 33) or attempt == 5:
                raise
            time.sleep(0.01 * 2 ** attempt)
