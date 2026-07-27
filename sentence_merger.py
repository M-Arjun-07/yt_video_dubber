import re
from typing import List, Dict, Any
from logger import get_logger

logger = get_logger(__name__)

class SentenceMerger:
    """Intelligently combines multiple Whisper segments into complete sentences."""

    def __init__(self):
        self.max_silence = 0.8
        self.max_words = 20
        self.max_duration = 12.0
        self.punctuation = ('.', '?', '!', '।', '॥')

    def merge(self, segments: List[Dict[str, Any]], language: str) -> List[Dict[str, Any]]:
        if not segments:
            return []

        merged_sentences = []
        current_sentence = None
        sentence_id = 0

        for segment in segments:
            text = segment.get("text", "").strip()
            if not text:
                continue

            segment_words = text.split()
            
            # If no current sentence, start a new one
            if not current_sentence:
                current_sentence = {
                    "start": segment["start"],
                    "end": segment["end"],
                    "original_text": text,
                    "segment_ids": [segment["id"]]
                }
                continue

            # Check rules to decide if we need to close current_sentence and start a new one before adding this segment
            
            # Rule 1: Silence > 0.8s
            silence_duration = segment["start"] - current_sentence["end"]
            start_new_by_silence = silence_duration > self.max_silence

            # Rule 2: Punctuation (Did the PREVIOUS segment end with punctuation?)
            # Wait, it's better to check if the current_sentence already ends with punctuation
            clean_current_text = re.sub(r'\s+', ' ', current_sentence["original_text"]).strip()
            start_new_by_punctuation = clean_current_text.endswith(self.punctuation)

            # Rule 3: Sentence exceeds 20 words (if we added this segment)
            current_words_count = len(current_sentence["original_text"].split())
            start_new_by_length = (current_words_count + len(segment_words)) > self.max_words

            # Rule 4: Sentence duration exceeds 12 seconds (if we added this segment)
            start_new_by_duration = (segment["end"] - current_sentence["start"]) > self.max_duration

            if start_new_by_silence or start_new_by_punctuation or start_new_by_length or start_new_by_duration:
                # Close current sentence
                current_sentence["sentence_id"] = sentence_id
                merged_sentences.append(current_sentence)
                
                print(f"\nSentence {sentence_id}")
                print("Whisper IDs:")
                for wid in current_sentence["segment_ids"]:
                    print(wid)
                print("Merged Text:")
                print(current_sentence["original_text"])
                
                sentence_id += 1
                
                # Start new sentence with current segment
                current_sentence = {
                    "start": segment["start"],
                    "end": segment["end"],
                    "original_text": text,
                    "segment_ids": [segment["id"]]
                }
            else:
                # Add to current sentence
                current_sentence["end"] = segment["end"]
                current_sentence["original_text"] += " " + text
                current_sentence["segment_ids"].append(segment["id"])

        # Add the last sentence
        if current_sentence:
            current_sentence["sentence_id"] = sentence_id
            merged_sentences.append(current_sentence)
            
            print(f"\nSentence {sentence_id}")
            print("Whisper IDs:")
            for wid in current_sentence["segment_ids"]:
                print(wid)
            print("Merged Text:")
            print(current_sentence["original_text"])

        logger.info(f"Merged {len(segments)} segments into {len(merged_sentences)} sentences.")
        return merged_sentences
