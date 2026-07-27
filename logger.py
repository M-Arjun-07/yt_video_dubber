import logging
import sys
from pathlib import Path
from config import config

# Ensure the logs directory exists before setting up the logger
config.LOGS_DIR.mkdir(parents=True, exist_ok=True)

def get_logger(name: str = "yt_dubber") -> logging.Logger:
    """
    Creates and returns a configured logger instance.
    Logs to both the console and a file.
    """
    logger = logging.getLogger(name)
    
    # Only configure if no handlers are present to prevent duplicate logging
    if not logger.handlers:
        logger.setLevel(getattr(logging, config.LOG_LEVEL.upper(), logging.INFO))
        
        formatter = logging.Formatter(
            fmt="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )
        
        # File Handler
        file_handler = logging.FileHandler(config.LOG_FILE_PATH, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        
        # Stream Handler (Console)
        stream_handler = logging.StreamHandler(sys.stdout)
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)
        
    return logger
