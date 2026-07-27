import os
import torch
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict

@dataclass
class AppConfig:
    # Project paths
    BASE_DIR: Path = Path(__file__).resolve().parent
    TEMP_DIR: Path = BASE_DIR / "temp"
    OUTPUT_DIR: Path = BASE_DIR / "outputs"
    LOGS_DIR: Path = BASE_DIR / "logs"
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO").upper()
    
    # Hugging Face
    HF_TOKEN: str = "" # Replace with your actual Hugging Face token

    # Global Device Configuration
    DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"

    # Whisper Settings
    WHISPER_MODEL: str = "turbo"
    WHISPER_COMPUTE_TYPE: str = "float16" if torch.cuda.is_available() else "int8"
    
    # IndicTrans2 Settings
    # Using the 1B parameter model as a default suitable for translation
    TRANSLATION_MODEL: str = "ai4bharat/indictrans2-indic-en-1B"
    INDIC_DTYPE: torch.dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    TRANSLATION_BATCH_SIZE: int = 4
    LANGUAGE_MAPPING: Dict[str, str] = field(default_factory=lambda: {
        "hi": "hin_Deva",
        "te": "tel_Telu",
        "ta": "tam_Taml",
        "kn": "kan_Knda",
        "ml": "mal_Mlym",
        "bn": "ben_Beng",
        "mr": "mar_Deva",
        "gu": "guj_Gujr",
        "pa": "pan_Guru",
        "or": "ory_Orya",
        "as": "asm_Beng"
    })
    
    # TT Settings
    TTS_VOICE: str = "en-US-AriaNeural"
    
    # Audio Settings
    AUDIO_SAMPLE_RATE: int = 16000
    
    # FFmpeg Settings
    # Use imageio_ffmpeg to get a bundled ffmpeg binary to ensure it's available.
    @property
    def FFMPEG_PATH(self) -> str:
        try:
            import imageio_ffmpeg
            return imageio_ffmpeg.get_ffmpeg_exe()
        except ImportError:
            return "ffmpeg"
    
    # Output Settings
    SUPPORTED_OUTPUT_FORMAT: str = ".mp4"
    
    # Logging
    LOG_FILE_PATH: Path = LOGS_DIR / "project.log"
    LOG_LEVEL: str = "INFO"

config = AppConfig()
