from pathlib import Path
from typing import Dict, List, Any, Tuple
from faster_whisper import WhisperModel
import torch
from config import config
from logger import get_logger
from utils import format_timestamp

logger = get_logger(__name__)

class TranscriptionError(Exception):
    """Custom exception for transcription errors."""
    pass

class Transcriber:
    """Handles audio transcription using Faster-Whisper."""

    def __init__(self):
        gpu_str = "GPU" if config.DEVICE == "cuda" else "CPU"
        logger.info(f"Using Faster-Whisper on {gpu_str}.")
        logger.info(f"Initializing WhisperModel '{config.WHISPER_MODEL}' on {config.DEVICE} ({config.WHISPER_COMPUTE_TYPE})...")
        try:
            self.model = WhisperModel(
                config.WHISPER_MODEL, 
                device=config.DEVICE, 
                compute_type=config.WHISPER_COMPUTE_TYPE
            )
            logger.info("WhisperModel initialized successfully.")
        except Exception as e:
            logger.error(f"Failed to initialize WhisperModel: {str(e)}")
            raise TranscriptionError(f"Could not load WhisperModel: {str(e)}")

    def transcribe(self, audio_path: Path) -> Tuple[str, List[Dict[str, Any]]]:
        """
        Transcribes the given audio file.
        Returns:
            - detected_language: str
            - segments: List of dictionaries with id, start, end, text
        """
        if not audio_path.exists():
            raise TranscriptionError(f"Audio file not found: {audio_path}")

        logger.info(f"Starting transcription for {audio_path.name}")
        logger.info(f"Inference Device: {config.DEVICE}")
        
        try:
            segments_generator, info = self.model.transcribe(str(audio_path), beam_size=5)
            
            detected_language = info.language
            logger.info(f"Detected language: {detected_language} with probability {info.language_probability:.2f}")

            formatted_segments = []
            
            # The segments object is a generator, so we iterate to perform the actual transcription
            for segment in segments_generator:
                formatted_segments.append({
                    "id": segment.id,
                    "start": segment.start,
                    "end": segment.end,
                    "text": segment.text.strip()
                })
                
            logger.info(f"Transcription completed. Generated {len(formatted_segments)} segments.")
            
            # Log Whisper Output
            for seg in formatted_segments:
                start_str = format_timestamp(seg["start"])[:-1]
                end_str = format_timestamp(seg["end"])[:-1]
                print(f"Segment {seg['id']}")
                print(f"Start : {start_str}")
                print(f"End   : {end_str}")
                print(f"Whisper:\n{seg['text']}\n")
                
            return detected_language, formatted_segments
            
        except Exception as e:
            logger.error(f"Error during transcription: {str(e)}")
            raise TranscriptionError(f"Transcription failed: {str(e)}")
        finally:
            if config.DEVICE == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()

    def unload_model(self) -> None:
        """Frees GPU memory by deleting the Whisper model."""
        if hasattr(self, 'model'):
            del self.model
            
        import gc
        gc.collect()
        
        if config.DEVICE == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
            logger.info("Whisper model unloaded from VRAM.")
