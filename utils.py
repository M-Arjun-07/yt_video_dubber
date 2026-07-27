import os
import shutil
from pathlib import Path
from datetime import timedelta

def ensure_directories(*dirs: Path) -> None:
    """Ensure that the given directories exist, creating them if necessary."""
    for directory in dirs:
        directory.mkdir(parents=True, exist_ok=True)

def cleanup_files(*file_paths: Path) -> None:
    """Delete specified files if they exist."""
    for file_path in file_paths:
        if file_path and file_path.exists():
            try:
                if file_path.is_file():
                    file_path.unlink()
                elif file_path.is_dir():
                    shutil.rmtree(file_path)
            except Exception as e:
                # We can't use the logger here directly without circular imports
                # or complicated setups, so just ignore or print cleanup errors.
                pass

def format_timestamp(seconds: float) -> str:
    """Format seconds into HH:MM:SS.mmm string."""
    td = timedelta(seconds=seconds)
    hours, remainder = divmod(td.seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    milliseconds = td.microseconds // 1000
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{milliseconds:03d}"

def is_valid_file(file_path: Path) -> bool:
    """Check if the given path is a valid file."""
    return file_path.exists() and file_path.is_file() and file_path.stat().st_size > 0

def log_gpu_info(logger) -> None:
    """Log GPU and CUDA information."""
    import torch
    cuda_available = torch.cuda.is_available()
    logger.info(f"CUDA Available: {cuda_available}")
    if cuda_available:
        logger.info(f"GPU Name: {torch.cuda.get_device_name(0)}")
    logger.info(f"Torch Version: {torch.__version__}")
    logger.info(f"CUDA Version: {torch.version.cuda}")
