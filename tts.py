import asyncio
import os
import wave
import struct
import subprocess
from pathlib import Path
from typing import Dict, List, Any, Tuple
import edge_tts
import numpy as np

from config import config
from logger import get_logger

logger = get_logger(__name__)

class TTSError(Exception):
    """Custom exception for TTS generation errors."""
    pass

class TTSGenerator:
    """Handles Text-to-Speech generation using Edge-TTS."""

    def __init__(self):
        config.TEMP_DIR.mkdir(parents=True, exist_ok=True)
        self.voice = config.TTS_VOICE
        self.sample_rate = config.AUDIO_SAMPLE_RATE

    async def _generate_segment(self, text: str, output_path: str, max_retries: int = 3) -> None:
        """Asynchronously generates audio for a single text segment with retries."""
        for attempt in range(max_retries):
            try:
                communicate = edge_tts.Communicate(text, self.voice)
                await communicate.save(output_path)
                return
            except Exception as e:
                if attempt < max_retries - 1:
                    wait_time = 2 ** attempt
                    logger.warning(f"TTS network error, retrying in {wait_time}s... (Attempt {attempt + 1}/{max_retries}) | Error: {str(e)[:50]}")
                    await asyncio.sleep(wait_time)
                else:
                    logger.error(f"TTS generation completely failed after {max_retries} attempts.")
                    raise TTSError(f"Edge-TTS failed: {str(e)}")

    def _convert_to_wav(self, input_mp3: Path, output_wav: Path) -> None:
        """Converts an MP3 file to 16kHz Mono 16-bit PCM WAV using FFmpeg."""
        command = [
            config.FFMPEG_PATH,
            "-y",
            "-i", str(input_mp3),
            "-acodec", "pcm_s16le",
            "-ar", str(self.sample_rate),
            "-ac", "1",
            str(output_wav)
        ]
        
        result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if result.returncode != 0:
            raise TTSError(f"FFmpeg failed to convert mp3 to wav: {result.stderr.decode()}")

    def _apply_time_stretch(self, input_wav: Path, output_wav: Path, atempo: float) -> None:
        """Applies time stretching using FFmpeg's atempo filter."""
        command = [
            config.FFMPEG_PATH,
            "-y",
            "-i", str(input_wav),
            "-filter:a", f"atempo={atempo}",
            "-acodec", "pcm_s16le",
            "-ar", str(self.sample_rate),
            "-ac", "1",
            str(output_wav)
        ]
        
        result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if result.returncode != 0:
            raise TTSError(f"FFmpeg failed to apply time stretch: {result.stderr.decode()}")

    def generate_audio(self, segments: List[Dict[str, Any]]) -> Tuple[Path, int]:
        """
        Generates English speech for each segment.
        Maintains speaking order and original timestamps using silence padding.
        Returns the path to the final merged audio file and the number of clips generated.
        """
        if not segments:
            raise TTSError("No segments provided for TTS generation.")
            
        logger.info(f"Generating speech for {len(segments)} segments using voice '{self.voice}'...")
        
        final_wav_path = config.TEMP_DIR / "final_dubbed_audio.wav"
        clips_generated = 0
        
        try:
            loop = asyncio.get_event_loop()
        except RuntimeError:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            
        try:
            # Determine total duration
            last_end_time = max(seg["end"] for seg in segments)
            total_duration_ms = int(last_end_time * 1000) + 1000
            
            # 16-bit PCM mono = 2 bytes per sample
            total_samples = int((total_duration_ms / 1000.0) * self.sample_rate)
            
            # Pre-allocate silence array (zeros) using numpy
            final_audio_data = np.zeros(total_samples, dtype=np.int16)
            
            for index, segment in enumerate(segments):
                text = segment["text"]
                if not text.strip():
                    continue
                    
                start_ms = segment["start"] * 1000
                mp3_file = config.TEMP_DIR / f"segment_{index}.mp3"
                wav_file = config.TEMP_DIR / f"segment_{index}.wav"
                
                # Generate audio MP3
                loop.run_until_complete(self._generate_segment(text, str(mp3_file)))
                
                if mp3_file.exists():
                    # Convert to WAV
                    self._convert_to_wav(mp3_file, wav_file)
                    
                    if wav_file.exists():
                        target_duration = segment["end"] - segment["start"]
                        
                        # Read initial WAV to check duration
                        with wave.open(str(wav_file), "rb") as wf:
                            n_frames = wf.getnframes()
                            actual_duration = n_frames / self.sample_rate
                            
                        # If actual > target, ratio > 1 (speed up). If actual < target, ratio < 1 (slow down)
                        speed_ratio = actual_duration / target_duration if target_duration > 0 else 1.0
                        
                        final_segment_wav = wav_file
                        stretched_wav_file = config.TEMP_DIR / f"segment_{index}_stretched.wav"
                        
                        # Apply stretch if duration differs by more than 5%
                        if speed_ratio < 0.95 or speed_ratio > 1.05:
                            # 0.75x is the sweet spot. Stretches to cover gaps but avoids sounding demonic/laggy.
                            atempo = max(0.75, min(1.5, speed_ratio))
                            self._apply_time_stretch(wav_file, stretched_wav_file, atempo)
                            if stretched_wav_file.exists():
                                final_segment_wav = stretched_wav_file
                        
                        # Read final WAV data
                        with wave.open(str(final_segment_wav), "rb") as wf:
                            n_frames = wf.getnframes()
                            segment_data = wf.readframes(n_frames)
                        
                        segment_np = np.frombuffer(segment_data, dtype=np.int16)
                        
                        # Place exactly at the original start timestamp
                        start_sample = int((start_ms / 1000.0) * self.sample_rate)
                        end_sample = start_sample + len(segment_np)
                        
                        # Dynamically extend array if needed
                        if end_sample > len(final_audio_data):
                            padding = np.zeros(end_sample - len(final_audio_data), dtype=np.int16)
                            final_audio_data = np.concatenate((final_audio_data, padding))
                            
                        # Mix audio to prevent overwriting
                        mixed = final_audio_data[start_sample:end_sample].astype(np.int32) + segment_np.astype(np.int32)
                        mixed = np.clip(mixed, -32768, 32767).astype(np.int16)
                        final_audio_data[start_sample:end_sample] = mixed
                        
                        # Cleanup temp files
                        if stretched_wav_file.exists():
                            stretched_wav_file.unlink()
                        wav_file.unlink()
                    mp3_file.unlink()
                    clips_generated += 1
                    
            with wave.open(str(final_wav_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(self.sample_rate)
                wf.writeframes(final_audio_data.tobytes())

            logger.info("Speech generation and merging completed successfully.")
            return final_wav_path, clips_generated
            
        except Exception as e:
            logger.error(f"Error during TTS generation: {str(e)}")
            raise TTSError(f"TTS generation failed: {str(e)}")
