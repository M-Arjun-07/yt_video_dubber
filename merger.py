import subprocess
from pathlib import Path
from config import config
from logger import get_logger

logger = get_logger(__name__)

class MergerError(Exception):
    """Custom exception for video merging errors."""
    pass

class VideoMerger:
    """Handles replacing the original audio of a video with new audio."""

    def __init__(self):
        config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    def merge(self, video_path: Path, audio_path: Path) -> Path:
        """
        Replaces the original audio of video_path with audio_path.
        Keeps original video untouched (no re-encoding).
        Returns the path to the final dubbed video.
        """
        if not video_path.exists():
            raise MergerError(f"Video file not found: {video_path}")
        if not audio_path.exists():
            raise MergerError(f"Audio file not found: {audio_path}")

        output_path = config.OUTPUT_DIR / f"{video_path.stem}_dubbed{config.SUPPORTED_OUTPUT_FORMAT}"
        
        logger.info(f"Merging video ({video_path.name}) with dubbed audio ({audio_path.name})...")
        
        # FFmpeg command explanation:
        # -i video: Input video
        # -i audio: Input audio
        # -c:v copy: Copy video stream without re-encoding
        # -c:a aac: Encode audio to AAC format
        # -map 0:v: Map video stream from first input (index 0)
        # -map 1:a: Map audio stream from second input (index 1)
        # -shortest: Finish encoding when the shortest input stream ends
        command = [
            config.FFMPEG_PATH,
            "-y",
            "-i", str(video_path),
            "-i", str(audio_path),
            "-c:v", "copy",
            "-c:a", "aac",
            "-map", "0:v:0",
            "-map", "1:a:0",
            "-shortest",
            str(output_path)
        ]
        
        try:
            result = subprocess.run(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True
            )
            
            if result.returncode != 0:
                logger.error(f"FFmpeg merging error: {result.stderr}")
                raise MergerError(f"FFmpeg failed with return code {result.returncode}")
                
            if not output_path.exists():
                raise MergerError("Output file was not created by FFmpeg.")
                
            logger.info(f"Merging completed successfully. Final video saved to {output_path}")
            return output_path
            
        except FileNotFoundError:
            logger.error(f"FFmpeg executable not found at '{config.FFMPEG_PATH}'")
            raise MergerError("FFmpeg not found. Ensure it is installed and in PATH.")
        except Exception as e:
            logger.error(f"Unexpected error during merging: {str(e)}")
            raise MergerError(f"An unexpected error occurred: {str(e)}")
