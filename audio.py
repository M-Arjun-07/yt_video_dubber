import subprocess
from pathlib import Path
from config import config
from logger import get_logger

logger = get_logger(__name__)

class AudioExtractionError(Exception):
    """Custom exception for audio extraction errors."""
    pass

class AudioProcessor:
    """Handles audio extraction from video files."""

    def __init__(self):
        config.TEMP_DIR.mkdir(parents=True, exist_ok=True)

    def extract_audio(self, video_path: Path) -> Path:
        """
        Extracts audio from the provided video file.
        Converts to mono WAV, 16kHz PCM, and saves in temp folder.
        Returns the path to the extracted WAV file.
        """
        if not video_path.exists():
            raise AudioExtractionError(f"Source video file not found: {video_path}")
            
        audio_path = config.TEMP_DIR / f"{video_path.stem}.wav"
        
        logger.info(f"Extracting audio from {video_path.name} to {audio_path.name}")
        
        # FFmpeg command to extract 16kHz mono WAV
        # -y: overwrite output
        # -vn: no video
        # -acodec pcm_s16le: 16-bit PCM
        # -ar: sample rate
        # -ac 1: mono (1 channel)
        command = [
            config.FFMPEG_PATH,
            "-y",
            "-i", str(video_path),
            "-vn",
            "-acodec", "pcm_s16le",
            "-ar", str(config.AUDIO_SAMPLE_RATE),
            "-ac", "1",
            str(audio_path)
        ]
        
        try:
            result = subprocess.run(
                command, 
                stdout=subprocess.PIPE, 
                stderr=subprocess.PIPE,
                text=True
            )
            
            if result.returncode != 0:
                logger.error(f"FFmpeg error: {result.stderr}")
                raise AudioExtractionError(f"FFmpeg failed with return code {result.returncode}")
                
            if not audio_path.exists():
                raise AudioExtractionError("Audio file was not created by FFmpeg.")
                
            logger.info("Audio extraction completed successfully.")
            return audio_path
            
        except FileNotFoundError:
            logger.error(f"FFmpeg executable not found at '{config.FFMPEG_PATH}'")
            raise AudioExtractionError("FFmpeg not found. Ensure it is installed and in PATH.")
        except Exception as e:
            logger.error(f"Unexpected error during audio extraction: {str(e)}")
            raise AudioExtractionError(f"An unexpected error occurred: {str(e)}")
