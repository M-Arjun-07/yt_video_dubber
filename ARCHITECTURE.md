# YouTube Video Dubbing System: Architecture Documentation

This document outlines the end-to-end architecture of the AI-powered YouTube Video Dubbing pipeline. The system is designed to take a YouTube URL containing Hindi (or other Indic languages) audio and autonomously generate a high-quality, lip-synced English dubbed video. 

The architecture is highly optimized for consumer hardware, specifically functioning seamlessly on GPUs with limited VRAM (e.g., 4GB RTX 3050) through aggressive memory management and dynamic precision casting.

---

## 1. System Orchestration (`main.py`)
The main entry point of the application acts as a linear orchestrator. It executes the pipeline in 7 distinct, sequentially verified steps. 
- **Memory Management**: It actively monitors VRAM usage. After transcription, it forces the Whisper model to unload from the GPU cache to make room for the 1B parameter Translation model.
- **State Tracking**: Generates JSON snapshots (`whisper_segments.json`, `merged_sentences.json`, `translated_sentences.json`) at each step for debugging and integrity verification.

---

## 2. Media Acquisition (`downloader.py` & `audio.py`)
- **Downloader**: Utilizes `yt-dlp` to securely fetch the highest available quality video stream from YouTube and saves it to a local temporary directory.
- **Audio Extractor**: Wraps `FFmpeg` to strip the audio track from the downloaded MP4 container, converting it into a standardized 16kHz Mono 16-bit PCM WAV file required by the Whisper AI.

---

## 3. Speech-to-Text (`transcriber.py`)
Converts the raw audio into timestamped text segments in the original language.
- **Engine**: `Faster-Whisper` (backed by CTranslate2 engine) for high-performance, low-latency transcription.
- **VAD Integration**: Uses built-in Voice Activity Detection to ignore silent parts of the video.
- **VRAM Optimization**: Features an `unload_model()` destructor that manually invokes PyTorch's `torch.cuda.empty_cache()` and Python's Garbage Collector to flush the GPU memory immediately after transcription is complete.

---

## 4. NLP Sentence Reconstruction (`sentence_merger.py`)
Because AI transcription tools output random fragmented chunks based on breath pauses (not grammar), translating these chunks directly results in broken English.
- **Logic**: This module reconstructs complete, grammatically correct sentences by grouping Whisper segments together until a terminal punctuation mark (e.g., `|`, `?`, `!`, `.`) is found.
- **Indic NLP**: Uses `indic-nlp-library` for accurate sentence boundary detection in Hindi and other regional languages.
- **Timestamp Preservation**: Mathematically recalculates the `start` and `end` timestamps for the newly merged super-sentences.

---

## 5. Neural Machine Translation (`translator.py`)
Translates the reconstructed Hindi sentences into natural English.
- **Model**: `ai4bharat/indictrans2-indic-en-1B` (1 Billion Parameters) running via HuggingFace `transformers`.
- **4GB VRAM Optimization**: Instead of loading the model in `Float32` (which requires 4.2GB of VRAM and instantly causes an Out-Of-Memory crash), the model is natively instantiated in `Float16` precision (`torch_dtype=torch.float16`). This shrinks the memory footprint to ~2.1GB, allowing it to run effortlessly on budget GPUs.
- **Fault Tolerance**: Contains a fallback mechanism that automatically shifts processing to the CPU if a specific batch exceeds GPU memory limits.

---

## 6. Text-to-Speech & Lip-Sync Engine (`tts.py`)
Converts the translated English text back into speech while mathematically enforcing lip-sync.
- **Engine**: Microsoft `edge-tts` (Aria Neural Voice).
- **Network Resilience**: Includes an exponential backoff retry loop to survive WebSocket connection drops during massive, 1000+ segment generation runs.
- **The "Hybrid Stretch" Alignment Algorithm**:
  1. Reads the physical duration of the newly generated English TTS audio.
  2. Compares it against the original Whisper timestamp duration.
  3. Uses FFmpeg's `atempo` filter to dynamically stretch or compress the English audio to fit the original gap.
  4. **The Clamp**: Prevents robotic or "laggy" sounding audio by mathematically clamping the stretch ratio between `0.75x` and `1.50x`.
  5. Injects the audio into a massive blank numpy array at the *exact* original millisecond timestamp, guaranteeing absolute zero lip-sync drift over long videos.

---

## 7. Integrity Verification (`verifier.py`)
A safety module running in parallel with the pipeline.
- Ensures that zero data is dropped during complex NLP merging and translations. 
- Verifies that `Count(Whisper Segments) == Count(Merged Sentences) == Count(Translated Sentences)`.
- If a sentence goes missing, the verifier safely aborts the pipeline to prevent creating a corrupted video.

---

## 8. Final Compilation (`merger.py`)
- Uses `FFmpeg` to take the original downloaded MP4, completely mute its original audio track, and mux the new, perfectly aligned English TTS WAV file into it.
- Exports the final artifact to the project root.
