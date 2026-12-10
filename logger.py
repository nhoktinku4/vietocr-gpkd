"""Ghi log ứng dụng xoay vòng theo ngày kèm ngữ cảnh idRequest theo từng file/request."""

from __future__ import annotations

import datetime
import logging
import os
import re
from contextvars import ContextVar
from logging.handlers import TimedRotatingFileHandler
from pathlib import Path

request_id_context: ContextVar[str] = ContextVar("ocr_request_id", default="")


class MicrosecondFormatter(logging.Formatter):
    def __init__(self) -> None:
        super().__init__(
            "%(asctime)s [%(levelname)s] [%(filename_only)s:%(lineno)d] "
            "[idRequest: %(id)s] - Message: %(message)s"
        )

    def formatTime(self, record, datefmt=None):
        return datetime.datetime.fromtimestamp(record.created).strftime(
            "%Y-%m-%d %H:%M:%S.%f"
        )

    def format(self, record):
        record.filename_only = Path(record.filename).stem
        if not hasattr(record, "id"):
            record.id = request_id_context.get()
        return super().format(record)


class ReadableTimedRotatingFileHandler(TimedRotatingFileHandler):
    def _open(self):
        stream = super()._open()
        try:
            os.chmod(self.baseFilename, 0o644)
        except OSError:
            pass
        return stream


class HealthCheckFilter(logging.Filter):
    def filter(self, record):
        return "/health" not in record.getMessage()


def create_logger(logfile: str = "ocr.log") -> logging.Logger:
    level_name = os.environ.get("LOG_LEVEL", "INFO").upper()
    levels = {
        "DEBUG": logging.DEBUG,
        "INFO": logging.INFO,
        "WARNING": logging.WARNING,
        "ERROR": logging.ERROR,
        "CRITICAL": logging.CRITICAL,
    }
    if level_name not in levels:
        raise ValueError("LOG_LEVEL phải thuộc DEBUG, INFO, WARNING, ERROR hoặc CRITICAL")
    backup_count = max(1, int(os.environ.get("LOG_BACKUP_COUNT", "5")))

    log_dir = Path(os.environ.get("LOG_DIR", str(Path(__file__).resolve().parent / "logs")))
    log_path = log_dir / logfile
    log_path.parent.mkdir(parents=True, exist_ok=True)

    formatter = MicrosecondFormatter()
    file_handler = ReadableTimedRotatingFileHandler(
        filename=log_path,
        when="midnight",
        backupCount=backup_count,
        encoding="utf-8",
    )
    file_handler.suffix = "%Y%m%d"
    file_handler.extMatch = re.compile(r"^\d{8}(\.\w+)?$", re.ASCII)
    console_handler = logging.StreamHandler()

    app_logger = logging.getLogger("vietocr_gpkd")
    app_logger.setLevel(levels[level_name])
    app_logger.propagate = False

    for handler in list(app_logger.handlers):
        if getattr(handler, "_ocr_handler", False):
            app_logger.removeHandler(handler)
            handler.close()

    for handler in (console_handler, file_handler):
        handler.setLevel(levels[level_name])
        handler.setFormatter(formatter)
        handler._ocr_handler = True  # type: ignore[attr-defined]
        app_logger.addHandler(handler)

    for uvicorn_logger_name in ("uvicorn.error", "uvicorn.access"):
        uv_logger = logging.getLogger(uvicorn_logger_name)
        for handler in list(uv_logger.handlers):
            if getattr(handler, "_ocr_handler", False):
                uv_logger.removeHandler(handler)
        uv_logger.addHandler(file_handler)
        if uvicorn_logger_name == "uvicorn.access":
            for flt in list(uv_logger.filters):
                if getattr(flt, "_ocr_filter", False):
                    uv_logger.removeFilter(flt)
            health_filter = HealthCheckFilter()
            health_filter._ocr_filter = True  # type: ignore[attr-defined]
            uv_logger.addFilter(health_filter)

    return app_logger


logger = create_logger()
