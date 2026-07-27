import argparse
import sys
from utils import cleanup_files, log_gpu_info
from logger import get_logger
from downloader import Downloader, DownloaderError
from audio import AudioProcessor, AudioExtractionError
from transcriber import Transcriber, TranscriptionError
from translator import Translator, TranslationError
from tts import TTSGenerator, TTSError
from merger import VideoMerger, MergerError
from sentence_merger import SentenceMerger
from verifier import PipelineVerifier
import json
from config import config

logger = get_logger("main")

def print_progress(message: str) -> None:
    """Print progress to the terminal and log it."""
    print(f"\n>>> {message}\n")
    logger.info(message)

def main():
    parser = argparse.ArgumentParser(description="AI-powered YouTube Video Dubbing System")
    parser.add_argument("url", help="The YouTube URL to dub")
    args = parser.parse_args()
    
    url = args.url
    
    # Store references to temp files for cleanup later
    downloaded_video = None
    extracted_audio = None
    dubbed_audio = None
    
    try:
        log_gpu_info(logger)
        print_progress("Initializing modules...")
        downloader = Downloader()
        audio_processor = AudioProcessor()
        transcriber = Transcriber()
        translator = Translator()
        tts_generator = TTSGenerator()
        merger = VideoMerger()
        sentence_merger = SentenceMerger()
        verifier = PipelineVerifier()

        # Step 1: Download
        print_progress("Downloading...")
        downloaded_video = downloader.download_video(url)

        # Step 2: Extract audio
        print_progress("Extracting audio...")
        extracted_audio = audio_processor.extract_audio(downloaded_video)

        # Step 3: Transcribe
        print("\n================================================================================")
        print("Whisper Output\n")
        print_progress("Transcribing...")
        detected_language, segments = transcriber.transcribe(extracted_audio)
        print_progress(f"Detected language: {detected_language}")
        
        # Free GPU memory immediately to allow Translator to use the VRAM (fixes OOM and slow processing on 4GB cards)
        transcriber.unload_model()
        
        total_words = sum(len(seg["text"].split()) for seg in segments)
        total_chars = sum(len(seg["text"]) for seg in segments)
        print("\nWhisper produced:")
        print(f"Total Segments: {len(segments)}")
        print(f"Total Words: {total_words}")
        print(f"Total Characters: {total_chars}")

        whisper_json_path = config.TEMP_DIR / "whisper_segments.json"
        with open(whisper_json_path, "w", encoding="utf-8") as f:
            json.dump(segments, f, ensure_ascii=False, indent=2)

        # Step 4: Merge Sentences
        print("\n================================================================================")
        print("↓\nSentence Merging\n")
        print_progress("Merging segments into sentences...")
        merged_sentences = sentence_merger.merge(segments, detected_language)
        
        verifier.verify_whisper_coverage(segments, merged_sentences)
        
        merged_json_path = config.TEMP_DIR / "merged_sentences.json"
        with open(merged_json_path, "w", encoding="utf-8") as f:
            json.dump(merged_sentences, f, ensure_ascii=False, indent=2)
            
        translation_input_path = config.TEMP_DIR / "translation_input.json"
        with open(translation_input_path, "w", encoding="utf-8") as f:
            json.dump(merged_sentences, f, ensure_ascii=False, indent=2)

        # Step 5: Translate
        print("\n================================================================================")
        print("↓\nTranslation Output\n")
        print_progress("Translating...")
        translated_segments = translator.translate_segments(merged_sentences, detected_language)
        
        translated_json_path = config.TEMP_DIR / "translated_sentences.json"
        with open(translated_json_path, "w", encoding="utf-8") as f:
            json.dump(translated_segments, f, ensure_ascii=False, indent=2)
            
        verifier.detect_missing_sentences(merged_sentences, translated_segments)
        verifier.verify_timestamps(translated_segments)
        verifier.final_integrity_check(translated_segments, len(merged_sentences))

        # Step 6: Generate speech
        print("\n================================================================================")
        print("↓\nTTS Generation\n")
        print_progress("Generating speech...")
        dubbed_audio, clips_generated = tts_generator.generate_audio(translated_segments)
        
        tts_json_path = config.TEMP_DIR / "tts_segments.json"
        with open(tts_json_path, "w", encoding="utf-8") as f:
            json.dump(translated_segments, f, ensure_ascii=False, indent=2)
            
        print("\n================================================================================")
        print("Count Verification")
        print(f"Whisper Segments : {len(segments)}")
        print(f"Merged Sentences : {len(merged_sentences)}")
        print(f"Translated Sentences : {len(translated_segments)}")
        print(f"Generated Audio Clips : {clips_generated}")
        
        if not (len(merged_sentences) == len(translated_segments) == clips_generated):
            verifier.abort("Count verification failed. Sentence disappeared!")
            
        pipeline_log_path = config.TEMP_DIR / "pipeline_debug.log"
        with open(pipeline_log_path, "w", encoding="utf-8") as f:
            for i, seg in enumerate(translated_segments):
                sid = seg.get("sentence_id")
                start = seg.get("start")
                end = seg.get("end")
                orig = next((m["original_text"] for m in merged_sentences if m["sentence_id"] == sid), "N/A")
                w_ids = next((m["segment_ids"] for m in merged_sentences if m["sentence_id"] == sid), [])
                whisper_text = " ".join([s["text"] for s in segments if s["id"] in w_ids])
                trans = seg.get("translated_text")
                
                start_str = f"{int(start//60):02d}:{start%60:05.2f}"
                end_str = f"{int(end//60):02d}:{end%60:05.2f}"
                
                log_entry = (
                    f"Sentence ID : {sid}\n\n"
                    f"Timestamp:\n{start_str} → {end_str}\n\n"
                    f"Whisper:\n{whisper_text}\n\n"
                    f"Merged:\n{orig}\n\n"
                    f"Translated:\n{trans}\n\n"
                    f"TTS File:\nsegment_{i}.wav\n\n"
                    f"Status:\nOK\n\n"
                    "--------------------------------------------------\n\n"
                )
                f.write(log_entry)

        # Step 7: Merge
        print("\n================================================================================")
        print("↓\nVideo Merge\n")
        print_progress("Replacing audio...")
        final_video = merger.merge(downloaded_video, dubbed_audio)

        print_progress(f"Completed successfully. Output saved to: {final_video}")

    except DownloaderError as e:
        logger.error(f"Downloader Error: {e}")
        print(f"\n[Error] {e}")
        sys.exit(1)
    except AudioExtractionError as e:
        logger.error(f"Audio Extraction Error: {e}")
        print(f"\n[Error] {e}")
        sys.exit(1)
    except TranscriptionError as e:
        logger.error(f"Transcription Error: {e}")
        print(f"\n[Error] {e}")
        sys.exit(1)
    except TranslationError as e:
        logger.error(f"Translation Error: {e}")
        print(f"\n[Error] {e}")
        sys.exit(1)
    except TTSError as e:
        logger.error(f"TTS Generation Error: {e}")
        print(f"\n[Error] {e}")
        sys.exit(1)
    except MergerError as e:
        logger.error(f"Merger Error: {e}")
        print(f"\n[Error] {e}")
        sys.exit(1)
    except Exception as e:
        logger.exception("An unexpected error occurred in the main orchestrator.")
        print(f"\n[Unexpected Error] {e}")
        sys.exit(1)
    finally:
        # Cleanup temporary files
        print_progress("Cleaning up temporary files...")
        cleanup_files(downloaded_video, extracted_audio, dubbed_audio)
        logger.info("Application finished.")

if __name__ == "__main__":
    main()
