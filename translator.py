"""
Module for handling text translation using the official AI4Bharat IndicTrans2 model
via Hugging Face Transformers and IndicTransToolkit.
"""

from typing import Dict, List, Any
import time
import sys
import types
import torch
import unicodedata
import re
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from IndicTransToolkit.processor import IndicProcessor
from utils import format_timestamp

from config import config
from logger import get_logger

# AI4Bharat's remote code imports 'transformers.onnx', which was removed in recent transformers versions.
# We must mock the module if it's missing to allow the model to load successfully.
try:
    import transformers.onnx
except ImportError:
    sys.modules['transformers.onnx'] = types.ModuleType('transformers.onnx')

logger = get_logger(__name__)


class TranslationError(Exception):
    """Custom exception for translation-related errors."""
    pass


class Translator:
    """
    Handles text translation using IndicTrans2.
    Translates segments in batches while preserving segment metadata.
    """

    def __init__(self) -> None:
        """
        Initializes the Translator instance.
        Lazy initialization is used for the model and tokenizer to save resources.
        """
        self.model_name: str = config.TRANSLATION_MODEL
        self.batch_size: int = config.TRANSLATION_BATCH_SIZE
        # GPU Optimization: Use CUDA automatically when available, use CPU fallback automatically.
        self.device: str = config.DEVICE
        self.language_mapping: Dict[str, str] = config.LANGUAGE_MAPPING

        # Performance: Keep the model loaded once. Never reload.
        self.tokenizer = None
        self.model = None
        self.processor = None
        self.is_initialized: bool = False

    def _initialize_model(self) -> None:
        """
        Lazy initialization of the translation model and tokenizer.
        Ensures the model and tokenizer are only loaded once.
        """
        if self.is_initialized:
            return

        logger.info(f"Loading IndicProcessor for preprocessing/postprocessing...")
        try:
            # Performance: Reuse IndicProcessor
            self.processor = IndicProcessor(inference=True)
        except Exception as e:
            logger.error(f"Failed to initialize IndicProcessor: {e}")
            raise TranslationError(f"IndicProcessor initialization failed: {e}")

        logger.info(f"Loading tokenizer from {self.model_name}...")
        try:
            # Performance: Never reload the tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                trust_remote_code=True,
                token=config.HF_TOKEN
            )
        except Exception as e:
            logger.error(f"Failed to load tokenizer: {e}")
            raise TranslationError(f"Tokenizer loading failed: {e}")

        logger.info(f"Loading model from {self.model_name}...")
        try:
            # Performance: Never reload the model after initialization
            # FIX: Load natively in FP16 to prevent 4GB VRAM crash during transfer
            self.model = AutoModelForSeq2SeqLM.from_pretrained(
                self.model_name,
                trust_remote_code=True,
                token=config.HF_TOKEN,
                torch_dtype=config.INDIC_DTYPE
            )
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise TranslationError(f"Model loading failed: {e}")

        # Logging: GPU/CPU selection
        if self.device == "cuda":
            gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "Unknown GPU"
            dtype_str = str(config.INDIC_DTYPE).split('.')[-1]
            logger.info(f"Using IndicTrans2 on CUDA\nGPU: {gpu_name}\ndtype: {dtype_str}")
        else:
            dtype_str = str(config.INDIC_DTYPE).split('.')[-1]
            logger.info(f"Using IndicTrans2 on CPU\ndtype: {dtype_str}")
        
        try:
            self.model = self.model.to(self.device)
            self.model.eval()
            self.is_initialized = True
            logger.info("Model initialization complete.")
        except Exception as e:
            logger.error(f"Failed to configure model on {self.device}: {e}")
            raise TranslationError(f"Model configuration failed: {e}")

    def _preprocess_text(self, text: str) -> str:
        """
        Improve preprocessing: Normalize Unicode and remove unnecessary spaces.
        Preserves punctuation.
        """
        if not text:
            return text
        # Normalize Unicode to ensure consistent character representation
        text = unicodedata.normalize('NFC', text)
        # Remove multiple spaces, tabs, newlines
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    def _postprocess_text(self, text: str) -> str:
        """
        Improve postprocessing: Capitalization, remove duplicates, fix spacing, restore quotes.
        """
        if not text:
            return text
            
        # Proper English capitalization for the first letter
        text = text[0].upper() + text[1:]
        
        # Remove duplicated consecutive words to produce natural English
        words = text.split()
        dedup_words = []
        for w in words:
            if not dedup_words or w.lower() != dedup_words[-1].lower():
                dedup_words.append(w)
        text = " ".join(dedup_words)
        
        # Fix spacing around punctuation (e.g. "hello ," -> "hello,")
        text = re.sub(r'\s+([.,!?])', r'\1', text)
        
        # Restore quotation marks if imbalanced
        if text.count('"') % 2 != 0:
            text += '"'
            
        return text

    def translate_segments(self, segments: List[Dict[str, Any]], src_lang: str) -> List[Dict[str, Any]]:
        """
        Translates a list of complete sentences into English in batches.

        Args:
            segments: A list of dictionaries containing 'sentence_id', 'start', 'end', and 'original_text'.
            src_lang: The ISO 639-1 language code detected from audio (e.g., 'hi').

        Returns:
            A list of translated sentences with exact ordering and metadata preserved.
        """
        if not segments:
            logger.info("Empty segments list provided. Skipping translation.")
            return []

        if src_lang not in self.language_mapping:
            error_msg = f"Unsupported source language: '{src_lang}'"
            logger.error(error_msg)
            raise TranslationError(error_msg)

        src_lang_flores = self.language_mapping[src_lang]
        tgt_lang_flores = "eng_Latn"

        logger.info(f"Preparing to translate {len(segments)} sentences from {src_lang_flores} to {tgt_lang_flores}")
        logger.info(f"Inference Device: {self.device}")
        
        print("\nStep 3 — Verify Translator Input")
        for s in segments:
            sid = s.get("sentence_id")
            start = s.get("start")
            end = s.get("end")
            orig = s.get("original_text", "")
            print(f"\nSentence {sid}")
            print(f"{start:.2f} → {end:.2f}")
            print(f"{orig}")

        self._initialize_model()

        # Input is now complete sentences
        texts_to_translate = [self._preprocess_text(s.get("original_text", "")) for s in segments]
        translated_texts = []
        total_batches = (len(texts_to_translate) + self.batch_size - 1) // self.batch_size

        logger.info(f"Translation batch size: {self.batch_size}. Total batches: {total_batches}")

        start_time = time.time()

        for batch_num, i in enumerate(range(0, len(texts_to_translate), self.batch_size), start=1):
            batch_texts = texts_to_translate[i : i + self.batch_size]
            logger.info(f"Processing Batch number {batch_num}/{total_batches} ({len(batch_texts)} sentences)")

            batch_start_time = time.time()
            try:
                processed_batch = self.processor.preprocess_batch(
                    batch_texts,
                    src_lang=src_lang_flores,
                    tgt_lang=tgt_lang_flores
                )

                tokenized = self.tokenizer(
                    processed_batch,
                    return_tensors="pt",
                    padding="longest",
                    truncation=True,
                    max_length=256,
                ).to(self.device)

                with torch.no_grad():
                    outputs = self.model.generate(
                        **tokenized,
                        num_beams=5,
                        max_new_tokens=256,
                        length_penalty=1.0,
                        repetition_penalty=1.2,
                        no_repeat_ngram_size=3,
                        early_stopping=True,
                    )

                decoded = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)
                
                postprocessed_batch = self.processor.postprocess_batch(
                    decoded,
                    lang=tgt_lang_flores
                )
                
                for t in postprocessed_batch:
                    translated_texts.append(self._postprocess_text(t))
                    
                batch_time = time.time() - batch_start_time
                logger.info(f"Batch {batch_num} completed in {batch_time:.2f} seconds.")
                
            except torch.cuda.OutOfMemoryError as e:
                logger.error("CUDA Out Of Memory during translation batch.")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                logger.info(f"Retrying batch {batch_num} on CPU due to OOM.")
                try:
                    self.model.to("cpu")
                    self.model.float() 
                    tokenized_cpu = {k: v.to("cpu") for k, v in tokenized.items()}
                    with torch.no_grad():
                        outputs = self.model.generate(
                            **tokenized_cpu,
                            num_beams=5,
                            max_new_tokens=256,
                            length_penalty=1.0,
                            repetition_penalty=1.2,
                            no_repeat_ngram_size=3,
                            early_stopping=True,
                        )
                    decoded = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)
                    postprocessed_batch = self.processor.postprocess_batch(decoded, lang=tgt_lang_flores)
                    for t in postprocessed_batch:
                        translated_texts.append(self._postprocess_text(t))
                except Exception as cpu_e:
                    logger.error(f"CPU retry also failed: {cpu_e}")
                    for idx_in_batch in range(len(batch_texts)):
                        orig_s = segments[i + idx_in_batch]
                        print(f"\nSentence {orig_s.get('sentence_id')} Failed")
                        print(f"Original Text:\n{orig_s.get('original_text')}")
                        print(f"Exception:\n{cpu_e}")
                    translated_texts.extend(batch_texts)
                finally:
                    self.model.to(self.device)
                    if self.device == "cuda":
                        self.model.to(config.INDIC_DTYPE)
            except Exception as e:
                logger.error(f"Failed to generate translation for batch {batch_num}: {e}")
                failed_ids = []
                for idx_in_batch in range(len(batch_texts)):
                    orig_s = segments[i + idx_in_batch]
                    print(f"\nSentence {orig_s.get('sentence_id')} Failed")
                    print(f"Original Text:\n{orig_s.get('original_text')}")
                    print(f"Exception:\n{e}")
                    failed_ids.append(orig_s.get("sentence_id"))
                logger.error(f"Failed sentence IDs in batch: {failed_ids}")
                translated_texts.extend(batch_texts)

        total_time = time.time() - start_time
        logger.info(f"Translation progress: 100%. Total translation time: {total_time:.2f} seconds.")
        logger.info(f"Number of translated sentences: {len(translated_texts)}")

        translated_segments = []
        for idx, segment in enumerate(segments):
            trans_text = translated_texts[idx]
            
            translated_segments.append({
                "sentence_id": segment.get("sentence_id", idx),
                "start": segment["start"],
                "end": segment["end"],
                "original_text": segment["original_text"],
                "translated_text": trans_text,
                "text": trans_text, # For TTS compatibility
                "segment_ids": segment.get("segment_ids", [])
            })

        if self.device == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
            
        total_chars_orig = sum(len(s.get("original_text", "")) for s in segments)
        total_chars_trans = sum(len(t) for t in translated_texts)
        print("\nStep 4 — Verify Translator Output")
        for seg in translated_segments:
            orig_text = seg["original_text"]
            trans_text = seg["translated_text"]
            print(f"\n{orig_text}\n↓\n{trans_text}")

        avg_time = total_time / len(segments) if segments else 0
        print("====================================================")
        print("Translation Statistics:")
        print(f"Total Sentences: {len(segments)}")
        print(f"Total Characters (Original): {total_chars_orig}")
        print(f"Total Characters (Translated): {total_chars_trans}")
        print(f"Translation Time: {total_time:.2f} seconds")
        print(f"Average Time Per Sentence: {avg_time:.2f} seconds\n")

        return translated_segments
