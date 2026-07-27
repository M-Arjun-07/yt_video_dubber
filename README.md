# 🎙️ AI-Powered YouTube Video Dubbing System

An end-to-end AI pipeline that automatically downloads a YouTube video, transcribes speech, translates it into English, generates natural AI speech, and produces a synchronized dubbed video while preserving the original timestamps.

Designed for long-duration videos and optimized to run on consumer GPUs like the RTX 3050 (4 GB VRAM).

---

## ✨ Features

- 🎥 Download videos directly from YouTube using **yt-dlp**
- 🎵 Extract audio using **FFmpeg**
- 🗣️ Fast multilingual transcription using **Faster-Whisper Turbo**
- 🌍 Automatic language detection
- 🧩 Sentence reconstruction for context-aware translation
- 🤖 Translation using **AI4Bharat IndicTrans2 (1B)**
- 🔊 Natural English speech generation with **Microsoft Edge-TTS**
- 🎯 Timestamp-preserving dubbing
- ⚡ CUDA GPU acceleration with automatic CPU fallback
- 📄 Intermediate JSON generation for debugging
- 📊 Detailed logging and pipeline verification
- 🎬 Automatic merging of dubbed audio with the original video

---

# 🏗️ Architecture

```
YouTube URL
      │
      ▼
yt-dlp
      │
      ▼
FFmpeg Audio Extraction
      │
      ▼
Faster-Whisper Turbo
(Language Detection + Transcription)
      │
      ▼
Sentence Reconstruction
      │
      ▼
IndicTrans2 Translation
      │
      ▼
Edge-TTS
      │
      ▼
Dynamic Audio Alignment
      │
      ▼
FFmpeg Video Merge
      │
      ▼
Dubbed Video
```

---

# 📂 Project Structure

```
yt_video_dubber/
│
├── main.py
├── config.py
├── downloader.py
├── audio.py
├── transcriber.py
├── sentence_merger.py
├── translator.py
├── tts.py
├── merger.py
├── verifier.py
├── utils.py
├── logger.py
│
├── outputs/
├── temp/
└── logs/
```

---

# 🛠️ Tech Stack

- Python
- PyTorch
- Faster-Whisper
- CTranslate2
- Hugging Face Transformers
- AI4Bharat IndicTrans2
- IndicTransToolkit
- Edge-TTS
- yt-dlp
- FFmpeg
- NumPy

---

# ⚙️ Requirements

- Python 3.10+
- FFmpeg installed
- CUDA-compatible GPU (optional)

---

# 🚀 Installation

```bash
git clone <repository-url>

cd yt_video_dubber

conda create -n yt_dubber python=3.10

conda activate yt_dubber

pip install -r requirements.txt
```

---

# 🔑 Configuration

Open `config.py`

Replace

```python
HF_TOKEN = "YOUR_HUGGINGFACE_TOKEN"
```

with your Hugging Face token.

You can also configure:

- Whisper model
- Translation model
- Batch size
- GPU / CPU device
- TTS voice

---

# ▶️ Usage

```bash
python main.py "https://youtu.be/VIDEO_ID"
```

---

# 📄 Intermediate Outputs

During execution, the pipeline generates:

```
temp/
├── whisper_segments.json
├── merged_sentences.json
└── translated_sentences.json
```

These files help debug transcription, sentence merging, and translation quality.

---

# ⚡ GPU Optimization

The pipeline supports CUDA acceleration.

Features include:

- Float16 inference
- Automatic GPU detection
- Memory cleanup between stages
- CPU fallback when GPU memory is insufficient

---

# 📁 Output

```
outputs/
└── dubbed_video.mp4
```

Logs are stored in:

```
logs/project.log
```

---

# 📈 Future Improvements

- Voice cloning
- Emotion-aware speech synthesis
- Subtitle generation
- Multi-speaker diarization
- Web interface
- Docker deployment

---

# 📜 License

This project is intended for educational and research purposes.
