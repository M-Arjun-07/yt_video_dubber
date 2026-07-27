import sys
from typing import List, Dict, Any

class PipelineVerifier:
    @staticmethod
    def abort(message: str):
        print("\n================================================================================")
        print("PIPELINE INTEGRITY ERROR")
        print("================================================================================")
        print(message)
        print("================================================================================")
        print("Execution aborted due to data loss or integrity failure.")
        sys.exit(1)

    @staticmethod
    def verify_whisper_coverage(original_segments: List[Dict[str, Any]], merged_sentences: List[Dict[str, Any]]):
        original_ids = set(seg["id"] for seg in original_segments)
        
        assigned_ids = []
        for sentence in merged_sentences:
            assigned_ids.extend(sentence.get("segment_ids", []))
            
        assigned_ids_set = set(assigned_ids)
        
        if len(assigned_ids) != len(assigned_ids_set):
            PipelineVerifier.abort("Error: A Whisper segment was assigned to multiple merged sentences.")
            
        if original_ids != assigned_ids_set:
            missing = original_ids - assigned_ids_set
            extra = assigned_ids_set - original_ids
            error_msg = ""
            if missing:
                error_msg += f"Missing Whisper segment IDs in merged output: {missing}\n"
            if extra:
                error_msg += f"Unknown Whisper segment IDs found in merged output: {extra}\n"
            PipelineVerifier.abort(f"Error: Whisper segments not correctly assigned to sentences.\n{error_msg}")

    @staticmethod
    def detect_missing_sentences(merged_sentences: List[Dict], translated_sentences: List[Dict]):
        merged_ids = [s["sentence_id"] for s in merged_sentences]
        translated_ids = [s["sentence_id"] for s in translated_sentences]
        
        for mid in merged_ids:
            if mid not in translated_ids:
                # Find the sentence details
                orig = next((s for s in merged_sentences if s["sentence_id"] == mid), None)
                prev_orig = next((s for s in merged_sentences if s["sentence_id"] == mid - 1), None)
                next_orig = next((s for s in merged_sentences if s["sentence_id"] == mid + 1), None)
                
                error_msg = (
                    "ERROR\n"
                    "Sentence Lost\n"
                    f"Sentence ID : {mid}\n\n"
                    f"Original :\n{orig['original_text'] if orig else 'N/A'}\n\n"
                    f"Previous Sentence :\n{prev_orig['original_text'] if prev_orig else 'N/A'}\n\n"
                    f"Next Sentence :\n{next_orig['original_text'] if next_orig else 'N/A'}"
                )
                PipelineVerifier.abort(error_msg)

    @staticmethod
    def verify_timestamps(sentences: List[Dict]):
        for i, sentence in enumerate(sentences):
            start = sentence.get("start")
            end = sentence.get("end")
            
            if start is None or end is None:
                PipelineVerifier.abort(f"Error: Sentence ID {sentence.get('sentence_id')} has missing timestamps.")
                
            duration = end - start
            if duration <= 0:
                PipelineVerifier.abort(f"Error: Sentence ID {sentence.get('sentence_id')} has duration <= 0 ({duration}).")
                
            if start > end:
                PipelineVerifier.abort(f"Error: Sentence ID {sentence.get('sentence_id')} has start > end ({start} > {end}).")
                
            if i > 0:
                prev_end = sentences[i-1]["end"]
                # Assuming exact overlap check: start < previous end
                # Floating point precision might cause slight overlap, so we check strictly <
                if start < prev_end - 0.001: 
                    PipelineVerifier.abort(
                        f"Error: Timestamp overlap detected between Sentence ID {sentences[i-1].get('sentence_id')} "
                        f"and Sentence ID {sentence.get('sentence_id')} ({start} < {prev_end})."
                    )

    @staticmethod
    def final_integrity_check(translated_sentences: List[Dict], expected_count: int):
        if len(translated_sentences) != expected_count:
            PipelineVerifier.abort(f"Final integrity check failed: sentence count mismatch (Expected {expected_count}, got {len(translated_sentences)}).")
            
        expected_ids = list(range(expected_count))
        actual_ids = [s.get("sentence_id") for s in translated_sentences]
        
        if expected_ids != actual_ids:
            PipelineVerifier.abort("Final integrity check failed: Sentence IDs are not continuous or missing.")
            
        for s in translated_sentences:
            if not str(s.get("original_text", "")).strip():
                PipelineVerifier.abort(f"Final integrity check failed: Sentence ID {s.get('sentence_id')} has empty original text.")
            
            if not str(s.get("translated_text", "")).strip():
                PipelineVerifier.abort(f"Final integrity check failed: Sentence ID {s.get('sentence_id')} has empty translated text.")
                
            if "start" not in s or "end" not in s:
                PipelineVerifier.abort(f"Final integrity check failed: Sentence ID {s.get('sentence_id')} missing timestamps.")
