"""
Gujarati ASR Transcription Service
Transcribes filtered speaker segments using faster-whisper large-v3.

These transcripts become the labels for XTTS-v2 fine-tuning.
Model loads ONCE and stays loaded — never reloaded per call.

IMPORTANT: After transcription, you MUST manually review the transcripts
and correct obvious errors. Bad transcripts = poorly fine-tuned model.
"""

import os
import csv
import logging
from typing import Dict, List, Optional

import librosa
from faster_whisper import WhisperModel

logger = logging.getLogger(__name__)


class GujaratiTranscriber:
    """
    Loads faster-whisper large-v3 once on GPU (float16) and transcribes
    audio segments in Gujarati.
    """

    def __init__(
        self,
        model_size: str = "large-v3",
        device: str = "cuda",
        compute_type: str = "float16",
    ):
        """
        Load the faster-whisper model.

        Args:
            model_size: Whisper model size (default "large-v3").
            device: "cuda" or "cpu".
            compute_type: "float16" for GPU, "int8" for CPU.

        Raises:
            RuntimeError: If CUDA is requested but unavailable.
        """
        logger.info(f"[ASR] Loading faster-whisper {model_size} on {device} ({compute_type})...")

        try:
            self.model = WhisperModel(
                model_size,
                device=device,
                compute_type=compute_type,
            )
        except Exception as e:
            error_msg = str(e).lower()
            if "cuda" in error_msg or "gpu" in error_msg or "out of memory" in error_msg:
                raise RuntimeError(
                    f"\n{'='*60}\n"
                    f"CUDA OUT OF MEMORY\n"
                    f"{'='*60}\n"
                    f"faster-whisper large-v3 requires ~5GB VRAM in float16.\n"
                    f"Make sure no other models are loaded, or restart the kernel\n"
                    f"to free GPU memory.\n\n"
                    f"DO NOT fall back to CPU — large-v3 on CPU is extremely slow\n"
                    f"and will time out on Kaggle.\n"
                    f"{'='*60}"
                ) from e
            raise

        logger.info(f"[ASR] Model loaded successfully.")

    def transcribe(self, audio_path: str) -> Dict:
        """
        Transcribe a single audio file in Gujarati.

        Args:
            audio_path: Path to a WAV file.

        Returns:
            Dict with keys: "text", "segments", "language".
        """
        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        try:
            segments_gen, info = self.model.transcribe(
                audio_path,
                language="gu",
                word_timestamps=True,
                beam_size=5,
                vad_filter=True,
            )
        except Exception as e:
            error_msg = str(e).lower()
            if "cuda" in error_msg or "out of memory" in error_msg:
                raise RuntimeError(
                    f"\n{'='*60}\n"
                    f"CUDA OOM during transcription of: {audio_path}\n"
                    f"{'='*60}\n"
                    f"Restart the Kaggle kernel and try again.\n"
                    f"Do NOT fall back to CPU for large-v3.\n"
                    f"{'='*60}"
                ) from e
            raise

        # Collect all segments
        segment_list = []
        full_text_parts = []

        for seg in segments_gen:
            segment_list.append({
                "start": round(seg.start, 3),
                "end": round(seg.end, 3),
                "text": seg.text.strip(),
                "words": [
                    {"word": w.word, "start": w.start, "end": w.end, "probability": w.probability}
                    for w in (seg.words or [])
                ],
            })
            full_text_parts.append(seg.text.strip())

        full_text = " ".join(full_text_parts).strip()

        return {
            "text": full_text,
            "segments": segment_list,
            "language": info.language,
        }


def transcribe_all_filtered(
    filtered_dir: str,
    transcripts_dir: str,
    model_size: str = "large-v3",
    device: str = "cuda",
    compute_type: str = "float16",
) -> List[Dict]:
    """
    Transcribe every WAV in filtered_dir, save transcripts and build metadata.csv.

    Args:
        filtered_dir: Directory containing filtered speaker audio (data/filtered/audio/).
        transcripts_dir: Directory to save .txt transcripts (data/filtered/transcripts/).
        model_size: Whisper model size.
        device: "cuda" or "cpu".
        compute_type: "float16" for GPU.

    Returns:
        List of dicts: [{"audio_file", "transcript", "duration"}]
    """
    audio_dir = filtered_dir
    os.makedirs(transcripts_dir, exist_ok=True)

    # --- Find all WAV files ---
    wav_files = sorted([
        f for f in os.listdir(audio_dir)
        if f.endswith(".wav")
    ])

    if not wav_files:
        logger.warning(f"No WAV files found in {audio_dir}")
        return []

    # --- Load model once ---
    transcriber = GujaratiTranscriber(
        model_size=model_size,
        device=device,
        compute_type=compute_type,
    )

    # --- Transcribe each file ---
    metadata = []
    skipped = 0
    failed = 0
    total = len(wav_files)

    logger.info(f"\n[ASR] Transcribing {total} segments in Gujarati...")
    logger.info(f"{'='*60}")

    for i, filename in enumerate(wav_files, 1):
        audio_path = os.path.join(audio_dir, filename)
        basename = os.path.splitext(filename)[0]
        txt_path = os.path.join(transcripts_dir, f"{basename}.txt")

        # --- Skip if already transcribed ---
        if os.path.exists(txt_path) and os.path.getsize(txt_path) > 0:
            # Read existing transcript for metadata
            with open(txt_path, "r", encoding="utf-8") as f:
                existing_text = f.read().strip()

            duration = librosa.get_duration(filename=audio_path)
            metadata.append({
                "audio_file": os.path.abspath(audio_path),
                "transcript": existing_text,
                "duration": round(duration, 3),
            })
            skipped += 1
            continue

        # --- Transcribe ---
        try:
            result = transcriber.transcribe(audio_path)
            text = result["text"]

            if not text:
                logger.warning(f"  [{i}/{total}] {filename}: empty transcript — skipping")
                failed += 1
                continue

            # Save transcript
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write(text)

            # Get duration
            duration = librosa.get_duration(filename=audio_path)

            metadata.append({
                "audio_file": os.path.abspath(audio_path),
                "transcript": text,
                "duration": round(duration, 3),
            })

            logger.info(f"  [{i}/{total}] {filename} -> {text[:80]}...")

        except RuntimeError:
            # CUDA OOM — re-raise, don't continue
            raise
        except Exception as e:
            logger.error(f"  [{i}/{total}] {filename}: FAILED — {e}")
            failed += 1
            continue

    # --- Write metadata.csv (pipe-separated) ---
    metadata_path = os.path.join(transcripts_dir, "metadata.csv")
    with open(metadata_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="|")
        writer.writerow(["audio_file", "transcript", "duration"])
        for entry in metadata:
            writer.writerow([entry["audio_file"], entry["transcript"], entry["duration"]])

    # --- Summary ---
    logger.info(f"\n{'='*60}")
    logger.info(f"TRANSCRIPTION COMPLETE")
    logger.info(f"{'='*60}")
    logger.info(f"  Total files:       {total}")
    logger.info(f"  Transcribed:       {len(metadata) - skipped}")
    logger.info(f"  Skipped (cached):  {skipped}")
    logger.info(f"  Failed:            {failed}")
    logger.info(f"  Metadata saved:    {metadata_path}")
    logger.info(f"{'='*60}")

    # --- Print sample for manual review ---
    _print_review_sample(metadata)

    return metadata


def _print_review_sample(metadata: List[Dict], sample_size: int = 10):
    """
    Print a sample of transcripts for manual review.
    """
    sample = metadata[:sample_size]

    logger.info(f"\n{'='*60}")
    logger.info(f"MANUAL REVIEW — SAMPLE OF {len(sample)} TRANSCRIPTS")
    logger.info(f"{'='*60}")
    logger.info("")
    logger.info(
        "⚠️  YOU MUST review these transcripts and correct obvious errors\n"
        "   in the .txt files BEFORE running fine-tuning.\n"
        "   Bad transcripts = poorly fine-tuned model.\n"
        "   Transcripts are in: data/filtered/transcripts/*.txt\n"
    )

    header = f"{'#':>3}  {'File':25s}  {'Duration':>8}  {'Transcript'}"
    sep = "-" * 100
    logger.info(header)
    logger.info(sep)

    for i, entry in enumerate(sample, 1):
        filename = os.path.basename(entry["audio_file"])
        dur = f"{entry['duration']:.1f}s"
        text = entry["transcript"]
        # Truncate very long transcripts for display
        display_text = text if len(text) <= 60 else text[:57] + "..."
        logger.info(f"{i:3d}  {filename:25s}  {dur:>8}  {display_text}")

    logger.info(sep)
    logger.info(f"\nTotal transcripts to review: {len(metadata)}")
    logger.info("Edit the .txt files directly, then re-run metadata generation if needed.\n")
