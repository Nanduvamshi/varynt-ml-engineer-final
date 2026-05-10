from __future__ import annotations

import json
import logging
import sys

from app import config

_LOGGER_NAME = "varynt.ml"


def _get_logger() -> logging.Logger:
    logger = logging.getLogger(_LOGGER_NAME)
    if logger.handlers:
        return logger
    handler = logging.StreamHandler(stream=sys.stdout)
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
    logger.setLevel(getattr(logging, config.LOG_LEVEL.upper(), logging.INFO))
    logger.propagate = False
    return logger


def log_event(payload: dict) -> None:
    _get_logger().info(json.dumps(payload, default=str))


def log_error(payload: dict) -> None:
    _get_logger().error(json.dumps(payload, default=str))
