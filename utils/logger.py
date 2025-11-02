"""Logging configuration for the application."""

import logging
import os
from datetime import datetime

# Force UTF-8 encoding for Windows console
import sys

if sys.platform == "win32":
    import io

    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")


def setup_logger(name="superttt", log_file="logs/superttt.log", level=logging.INFO):
    """Set up logger with file and console handlers."""
    os.makedirs("logs", exist_ok=True)

    logger = logging.getLogger(name)
    logger.setLevel(level)

    # Remove existing handlers
    logger.handlers = []

    # File handler
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(level)

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)

    # Formatter
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    return logger


# Create loggers
algorithm_logger = setup_logger("algorithm", "logs/algorithm.log")
game_logger = setup_logger("game", "logs/game.log")
metrics_logger = setup_logger("metrics", "logs/metrics.log")
