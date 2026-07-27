import os
import re
import yt_dlp
from pathlib import Path
from config import config
from logger import get_logger

logger = get_logger(__name__)

class DownloaderError(Exception):
    """Custom exception for video downloading errors."""
    pass

class Downloader:
    """Handles downloading YouTube videos."""

    def __init__(self):
        # We ensure the temp directory exists here just in case
        config.TEMP_DIR.mkdir(parents=True, exist_ok=True)

    def _is_valid_url(self, url: str) -> bool:
        """Basic validation for YouTube URL."""
        # Simple regex for youtube and youtu.be domains
        youtube_regex = (
            r'(https?://)?(www\.)?'
            r'(youtube\.com/watch\?v=|youtu\.be/|youtube\.com/shorts/)'
            r'[\w-]+'
        )
        return bool(re.match(youtube_regex, url))

    def download_video(self, url: str) -> Path:
        """
        Validates the URL, downloads the highest quality video into temp directory,
        and returns the downloaded file path.
        """
        if not self._is_valid_url(url):
            raise DownloaderError(f"Invalid YouTube URL provided: {url}")
        
        logger.info(f"Preparing to download video from {url}")
        
        # Download template
        outtmpl = str(config.TEMP_DIR / '%(id)s.%(ext)s')
        
        ydl_opts = {
            'format': 'bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best',
            'outtmpl': outtmpl,
            'quiet': True,
            'no_warnings': True,
            'ffmpeg_location': config.FFMPEG_PATH,
        }

        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info_dict = ydl.extract_info(url, download=True)
                if not info_dict:
                    raise DownloaderError("Could not extract video information.")
                
                video_id = info_dict.get('id', None)
                ext = info_dict.get('ext', 'mp4')
                
                if not video_id:
                    raise DownloaderError("Could not determine video ID.")
                    
                downloaded_file = config.TEMP_DIR / f"{video_id}.{ext}"
                
                if not downloaded_file.exists():
                    raise DownloaderError(f"File was not found after download at {downloaded_file}")
                    
                logger.info(f"Successfully downloaded video to {downloaded_file}")
                return downloaded_file
                
        except yt_dlp.utils.DownloadError as e:
            logger.error(f"Download failed: {str(e)}")
            raise DownloaderError(f"Failed to download video: {str(e)}")
        except Exception as e:
            logger.error(f"Unexpected error during download: {str(e)}")
            raise DownloaderError(f"An unexpected error occurred: {str(e)}")
