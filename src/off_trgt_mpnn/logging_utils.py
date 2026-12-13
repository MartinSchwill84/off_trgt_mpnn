"""Centralized logging and exception capture to ``log.txt``.

Every script and model entrypoint uses ``get_logger`` and ``catch_and_log`` so
that all runtime events, warnings, and caught exceptions (with full stack
tracebacks) are persisted deterministically to ``off_trgt_mpnn/log.txt`` (or an
override path via ``OFF_TRGT_LOG_FILE``).
"""
from __future__ import annotations

import functools
import logging
import os
import sys
import traceback
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator, TypeVar

F = TypeVar("F", bound=Callable[..., Any])


def repo_root() -> Path:
    """Return the root directory of the ``off_trgt_mpnn`` repository."""
    return Path(__file__).resolve().parents[2]


def default_log_path() -> Path:
    """Return the canonical ``log.txt`` path."""
    override = os.environ.get("OFF_TRGT_LOG_FILE")
    if override:
        return Path(override).expanduser().resolve()
    return repo_root() / "log.txt"


def get_logger(name: str = "off_trgt_mpnn", log_file: str | os.PathLike | None = None) -> logging.Logger:
    """Configure and return a logger writing to both stdout and ``log.txt``."""
    target_path = Path(log_file).expanduser().resolve() if log_file else default_log_path()
    target_path.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    has_file = any(
        isinstance(h, logging.FileHandler) and Path(getattr(h, "baseFilename", "")).resolve() == target_path
        for h in logger.handlers
    )
    if not has_file:
        fh = logging.FileHandler(target_path, mode="a", encoding="utf-8")
        fh.setLevel(logging.INFO)
        fh.setFormatter(fmt)
        logger.addHandler(fh)

    has_stream = any(
        isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
        for h in logger.handlers
    )
    if not has_stream:
        sh = logging.StreamHandler(sys.stdout)
        sh.setLevel(logging.INFO)
        sh.setFormatter(fmt)
        logger.addHandler(sh)

    return logger


def log_exception(logger: logging.Logger, context: str, exc: BaseException | None = None) -> None:
    """Record a caught exception with full traceback into ``log.txt``."""
    if exc is not None:
        tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    else:
        tb = traceback.format_exc()
    logger.error("EXCEPTION in %s:\n%s", context, tb.rstrip())


def install_global_excepthook(logger: logging.Logger | None = None) -> None:
    """Ensure any uncaught exception is also flushed to ``log.txt``."""
    log = logger or get_logger("off_trgt_mpnn.uncaught")

    def _hook(exc_type, exc_value, exc_tb):
        if issubclass(exc_type, KeyboardInterrupt):
            log.warning("Interrupted by user (KeyboardInterrupt).")
            sys.__excepthook__(exc_type, exc_value, exc_tb)
            return
        tb = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        log.critical("UNCAUGHT EXCEPTION:\n%s", tb.rstrip())
        sys.__excepthook__(exc_type, exc_value, exc_tb)

    sys.excepthook = _hook


@contextmanager
def logged_section(logger: logging.Logger, section_name: str, reraise: bool = True) -> Iterator[None]:
    """Context manager that logs entry/exit and captures any exception to ``log.txt``."""
    logger.info("==> START: %s", section_name)
    try:
        yield
        logger.info("<== DONE:  %s", section_name)
    except Exception as exc:  # noqa: BLE001
        log_exception(logger, section_name, exc)
        if reraise:
            raise


def catch_and_log(context: str | None = None, reraise: bool = True, default: Any = None) -> Callable[[F], F]:
    """Decorator that logs all exceptions with full tracebacks to ``log.txt``."""
    def _decorator(fn: F) -> F:
        label = context or f"{fn.__module__}.{fn.__qualname__}"

        @functools.wraps(fn)
        def _wrapped(*args: Any, **kwargs: Any) -> Any:
            logger = get_logger(fn.__module__)
            try:
                return fn(*args, **kwargs)
            except Exception as exc:  # noqa: BLE001
                log_exception(logger, label, exc)
                if reraise:
                    raise
                return default

        return _wrapped  # type: ignore[return-value]

    return _decorator
