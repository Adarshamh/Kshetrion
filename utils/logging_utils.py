
"""
Kshetrion - Centralized Structured Logging

Provides consistent JSON-formatted logging for all project modules.
Supports console logging, optional rotating file logging, contextual
metadata, and exception stack traces.

Python: 3.11+
"""

from __future__ import annotations

import json
import logging
import logging.handlers
import sys

from datetime import datetime, timezone
from pathlib import Path
from typing import Any


_RESERVED_LOG_RECORD_FIELDS = frozenset(
    logging.makeLogRecord({}).__dict__.keys()
) | frozenset(
    {
        "message",
        "asctime",
        "exc_text",
    }
)


class JSONFormatter(logging.Formatter):
    """
    Format log records as structured JSON.

    Time complexity: O(n), where n is the serialized log-record size.
    Space complexity: O(n), for the output dictionary and JSON string.
    """

    def format(self, record: logging.LogRecord) -> str:
        log_entry: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(
                record.created,
                tz=timezone.utc,
            ).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
            "process_id": record.process,
            "thread_id": record.thread,
        }

        # Include caller-provided contextual metadata.
        for key, value in record.__dict__.items():
            if key not in _RESERVED_LOG_RECORD_FIELDS and not key.startswith("_"):
                log_entry[key] = value

        # Preserve exception type, message and complete traceback.
        if record.exc_info:
            log_entry["exception"] = self.formatException(
                record.exc_info
            )

        if record.stack_info:
            log_entry["stack_trace"] = self.formatStack(
                record.stack_info
            )

        return json.dumps(
            log_entry,
            default=str,
            ensure_ascii=False,
        )


def configure_logging(
    level: int = logging.INFO,
    log_file: Path | str | None = None,
    max_bytes: int = 5 * 1024 * 1024,
    backup_count: int = 5,
) -> None:
    """
    Configure centralized Kshetrion logging.

    Args:
        level: Minimum logging severity.
        log_file: Optional destination for rotating JSON log files.
        max_bytes: Maximum size of an individual log file.
        backup_count: Number of rotated files to retain.

    Time complexity: O(h), where h is the number of configured handlers.
    Space complexity: O(h), excluding handler buffers and file storage.

    Raises:
        ValueError: If configuration parameters are invalid.
        OSError: If the requested log directory or file cannot be created.
    """

    if not isinstance(level, int):
        raise TypeError("Logging level must be an integer.")

    if max_bytes <= 0:
        raise ValueError("max_bytes must be greater than zero.")

    if backup_count < 0:
        raise ValueError("backup_count cannot be negative.")

    root_logger = logging.getLogger("kshetrion")

    # Avoid accumulating duplicate handlers on repeated configuration.
    root_logger.handlers.clear()
    root_logger.setLevel(level)
    root_logger.propagate = False

    formatter = JSONFormatter()

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)

    root_logger.addHandler(console_handler)

    if log_file is not None:
        file_path = Path(log_file).expanduser().resolve()

        try:
            file_path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )

            file_handler = logging.handlers.RotatingFileHandler(
                filename=file_path,
                maxBytes=max_bytes,
                backupCount=backup_count,
                encoding="utf-8",
            )

            file_handler.setLevel(level)
            file_handler.setFormatter(formatter)

            root_logger.addHandler(file_handler)

        except OSError:
            # Do not silently continue with incomplete logging.
            root_logger.exception(
                "Failed to initialize rotating file logging.",
                extra={
                    "log_file": str(file_path),
                },
            )
            raise

    root_logger.info(
        "Kshetrion logging configured.",
        extra={
            "logging_level": logging.getLevelName(level),
            "file_logging_enabled": log_file is not None,
        },
    )


def get_logger(name: str) -> logging.Logger:
    """
    Return a logger within the Kshetrion namespace.

    Args:
        name: Module or component name.

    Time complexity: O(1) average for logger retrieval.
    Space complexity: O(1) additional space per retrieval.

    Raises:
        ValueError: If the logger name is empty or invalid.
    """

    if not isinstance(name, str) or not name.strip():
        raise ValueError("Logger name must be a non-empty string.")

    normalized_name = name.strip()

    if normalized_name == "kshetrion":
        return logging.getLogger("kshetrion")

    if normalized_name.startswith("kshetrion."):
        return logging.getLogger(normalized_name)

    return logging.getLogger(
        f"kshetrion.{normalized_name}"
    )
