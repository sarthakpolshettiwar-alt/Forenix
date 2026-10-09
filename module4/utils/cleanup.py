"""
Safe filesystem cleanup utilities for Forenix Module 4.
Ensures temporary analysis artifacts are deterministically removed.
"""

import os
import shutil
import logging
from typing import Optional

logger = logging.getLogger(__name__)


def safe_remove_file(file_path: Optional[str]) -> bool:
    """Safely removes a single file without raising unhandled exceptions."""
    if not file_path:
        return False
    try:
        if os.path.isfile(file_path) or os.path.islink(file_path):
            os.remove(file_path)
            logger.info("Successfully cleaned temporary file: %s", os.path.basename(file_path))
            return True
    except Exception as exc:
        logger.warning("Failed to remove temporary file %s: %s", os.path.basename(file_path), exc)
    return False


def safe_remove_dir(dir_path: Optional[str]) -> bool:
    """Safely removes a directory tree without raising unhandled exceptions."""
    if not dir_path:
        return False
    try:
        if os.path.isdir(dir_path):
            shutil.rmtree(dir_path, ignore_errors=True)
            logger.info("Successfully cleaned temporary directory: %s", os.path.basename(dir_path))
            return True
    except Exception as exc:
        logger.warning("Failed to remove temporary directory %s: %s", os.path.basename(dir_path), exc)
    return False
