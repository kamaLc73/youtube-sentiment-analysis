import logging
import os
from logging.handlers import RotatingFileHandler
from pythonjsonlogger import jsonlogger
from pathlib import Path


def setup_logging(level: str | int = None, logfile: str = "logs/app.log"):
    """Configure logging for the application. This function will set the root logger, console handler and rotating file handler.

    Parameters:
    - level: logging level name (or int) to set. If None reads from env LOG_LEVEL (default INFO)
    - logfile: path to a file where logs are written (rotating file handler)
    """
    if level is None:
        level = os.getenv("LOG_LEVEL", "INFO")
    # Normalize level
    if isinstance(level, str):
        numeric_level = logging.getLevelName(level.upper())
    else:
        numeric_level = int(level)

    # Basic root logger config
    root = logging.getLogger()
    root.setLevel(numeric_level)

    # Remove existing handlers (for idempotence)
    for h in list(root.handlers):
        root.removeHandler(h)

    # Console handler: JSON by default, unless LOG_JSON=0
    console_handler = logging.StreamHandler()
    console_handler.setLevel(numeric_level)
    use_json = os.getenv('LOG_JSON', '1') not in ('0', 'false', 'False', 'no', 'NO')
    if use_json:
        console_formatter = jsonlogger.JsonFormatter('%(asctime)s %(name)s %(levelname)s %(message)s')
    else:
        console_formatter = logging.Formatter('%(asctime)s %(name)s %(levelname)s %(message)s')
    console_handler.setFormatter(console_formatter)
    root.addHandler(console_handler)

    # File handler (rotating)
    logfile_path = Path(logfile)
    logfile_path.parent.mkdir(parents=True, exist_ok=True)
    file_handler = RotatingFileHandler(str(logfile_path), maxBytes=5 * 1024 * 1024, backupCount=5)
    file_handler.setLevel(numeric_level)
    file_hdlr_fmt = logging.Formatter('%(asctime)s %(name)s %(levelname)s %(message)s')
    file_handler.setFormatter(file_hdlr_fmt)
    root.addHandler(file_handler)


def setup_module_logging(module_name: str, level: str | int = None):
    """Configure logging for a specific module with its own log file.

    Parameters:
    - module_name: name of the module (e.g., 'train', 'predict', 'preprocess', 'api')
    - level: logging level name (or int) to set. If None reads from env LOG_LEVEL (default INFO)
    """
    if level is None:
        level = os.getenv("LOG_LEVEL", "INFO")
    # Normalize level
    if isinstance(level, str):
        numeric_level = logging.getLevelName(level.upper())
    else:
        numeric_level = int(level)

    # Get or create logger for this module
    logger = logging.getLogger(module_name)
    logger.setLevel(numeric_level)

    # Remove existing handlers for this logger
    for h in list(logger.handlers):
        logger.removeHandler(h)

    # Create module-specific log file
    logs_dir = Path("logs")
    logs_dir.mkdir(parents=True, exist_ok=True)
    logfile_path = logs_dir / f"{module_name}.log"

    # File handler for this module
    file_handler = RotatingFileHandler(str(logfile_path), maxBytes=5 * 1024 * 1024, backupCount=5)
    file_handler.setLevel(numeric_level)
    file_formatter = logging.Formatter('%(asctime)s %(name)s %(levelname)s %(message)s')
    file_handler.setFormatter(file_formatter)
    logger.addHandler(file_handler)

    # Also add console handler if not already present at root level
    if not any(isinstance(h, logging.StreamHandler) for h in logging.getLogger().handlers):
        console_handler = logging.StreamHandler()
        console_handler.setLevel(numeric_level)
        use_json = os.getenv('LOG_JSON', '1') not in ('0', 'false', 'False', 'no', 'NO')
        if use_json:
            console_formatter = jsonlogger.JsonFormatter('%(asctime)s %(name)s %(levelname)s %(message)s')
        else:
            console_formatter = logging.Formatter('%(asctime)s %(name)s %(levelname)s %(message)s')
        console_handler.setFormatter(console_formatter)
        logger.addHandler(console_handler)

    return logger


def get_logger(name: str | None = None):
    """Return a logger with setup configured. Call `setup_logging` once at program start.

    Example:
        from src.utils.logger import setup_logging, get_logger
        setup_logging()
        logger = get_logger(__name__)
    """
    return logging.getLogger(name if name else __name__)


def get_module_logger(module_name: str):
    """Get a logger configured for a specific module with its own log file.

    Parameters:
    - module_name: name of the module (e.g., 'train', 'predict', 'preprocess', 'api')

    Returns:
    - Logger configured for the module
    """
    return setup_module_logging(module_name)
