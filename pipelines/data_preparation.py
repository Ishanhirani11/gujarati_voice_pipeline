"""
Phase 1 — Data Preparation Pipeline
Downloads YouTube videos, separates vocals, segments them, and filters by speaker.

Usage on Kaggle:
    1. run_download_and_separate(urls) — download + Demucs vocal separation
    2. run_segmentation() — Silero VAD segmentation of all vocals in data/separated/
    3. run_speaker_filter() — ECAPA-TDNN speaker verification to discard crowd singing
    4. run_transcription() — faster-whisper Gujarati ASR + metadata.csv generation
"""

import os
import sys
from typing import List, Dict
import logging

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.settings import config
from services.downloader import download_audio
from services.separator import separate_vocals
from services.vad import segment_audio
from services.speaker_filter import filter_segments
from services.transcriber import transcribe_all_filtered


def run_download_and_separate(urls: list[str]):
    """
    Downloads audio from each YouTube URL, then separates vocals using Demucs.

    Args:
        urls: List of YouTube video URLs.
    """
    total = len(urls)
    results = {"downloaded": [], "separated": [], "failed": []}

    for i, url in enumerate(urls, 1):
        logger.info(f"\n{'='*60}")
        logger.info(f"[{i}/{total}] Processing: {url}")
        logger.info(f"{'='*60}")

        try:
            # Step 1: Download audio
            logger.info("[STEP 1/2] Downloading audio...")
            audio_path = download_audio(url, config.raw_audio_dir)
            results["downloaded"].append(audio_path)
            logger.info(f"  -> {audio_path}")

            # Step 2: Separate vocals
            logger.info("[STEP 2/2] Separating vocals with Demucs...")
            vocals_path = separate_vocals(audio_path, config.separated_dir)
            results["separated"].append(vocals_path)
            logger.info(f"  -> {vocals_path}")

        except Exception as e:
            logger.error(f"[FAILED] {url}\n  Error: {e}")
            results["failed"].append({"url": url, "error": str(e)})
            continue  # Move on to the next video

    # --- Print summary ---
    logger.info(f"\n{'='*60}")
    logger.info("SUMMARY")
    logger.info(f"{'='*60}")
    logger.info(f"  Downloaded:  {len(results['downloaded'])}/{total}")
    logger.info(f"  Separated:   {len(results['separated'])}/{total}")
    logger.info(f"  Failed:      {len(results['failed'])}/{total}")

    if results["failed"]:
        logger.info("\nFailed URLs:")
        for f in results["failed"]:
            logger.info(f"  - {f['url']}: {f['error'][:100]}")

    return results


def run_segmentation():
    """
    Loops through all vocal files in data/separated/ and segments them
    into 2–10 second chunks using Silero VAD.
    Output goes to data/segments/audio/<video_id>/seg_0001.wav, ...
    """
    separated_dir = config.separated_dir
    segments_audio_dir = os.path.join(config.segments_dir, "audio")

    # Find all vocal WAV files
    vocal_files = sorted([
        f for f in os.listdir(separated_dir)
        if f.endswith(".wav")
    ])

    if not vocal_files:
        logger.warning(f"No vocal files found in {separated_dir}")
        return []

    all_segments = []
    total = len(vocal_files)

    for i, filename in enumerate(vocal_files, 1):
        logger.info(f"\n{'='*60}")
        logger.info(f"[{i}/{total}] Segmenting: {filename}")
        logger.info(f"{'='*60}")

        audio_path = os.path.join(separated_dir, filename)
        # Create a subdirectory per source file to keep segments organized
        basename = os.path.splitext(filename)[0]
        seg_output_dir = os.path.join(segments_audio_dir, basename)

        try:
            segments = segment_audio(
                audio_path=audio_path,
                output_dir=seg_output_dir,
                min_segment_sec=config.min_segment_sec,
                max_segment_sec=config.max_segment_sec,
                target_sr=config.sample_rate,
            )
            all_segments.extend(segments)
            logger.info(f"  -> {len(segments)} segments saved to {seg_output_dir}")
        except Exception as e:
            logger.error(f"[FAILED] {filename}: {e}")
            continue

    logger.info(f"\n{'='*60}")
    logger.info(f"SEGMENTATION COMPLETE: {len(all_segments)} total segments")
    logger.info(f"{'='*60}")
    return all_segments


def run_speaker_filter(
    segments: List[Dict] = None,
    reference_path: str = None,
):
    """
    Run speaker verification on all segments. Keeps only the target speaker.
    Discards crowd singing and other voices.

    PREREQUISITE: Place a clean reference clip of the speaker at:
        data/reference/speaker_reference.wav

    Args:
        segments: Optional list of segment dicts from run_segmentation().
                  If None, auto-discovers all WAVs in data/segments/audio/.
        reference_path: Path to reference audio. Defaults to data/reference/speaker_reference.wav.

    Returns:
        Tuple of (kept_list, discarded_list).
    """
    if reference_path is None:
        reference_path = os.path.join(config.reference_dir, "speaker_reference.wav")

    filtered_audio_dir = os.path.join(config.filtered_dir, "audio")

    # --- Auto-discover segments if not passed in ---
    if segments is None:
        segments_audio_dir = os.path.join(config.segments_dir, "audio")
        segments = []

        if not os.path.exists(segments_audio_dir):
            logger.error(f"Segments directory not found: {segments_audio_dir}")
            logger.error("Run run_segmentation() first.")
            return [], []

        for root, dirs, files in os.walk(segments_audio_dir):
            for f in sorted(files):
                if f.endswith(".wav"):
                    segments.append({"path": os.path.join(root, f)})

        if not segments:
            logger.warning(f"No segment WAV files found in {segments_audio_dir}")
            return [], []

        logger.info(f"[FILTER] Auto-discovered {len(segments)} segments.")

    # --- Run the filter ---
    kept, discarded = filter_segments(
        segments=segments,
        reference_path=reference_path,
        output_dir=filtered_audio_dir,
        threshold=config.speaker_threshold,
        device=config.device,
    )

    return kept, discarded


def run_transcription():
    """
    Transcribe every filtered segment in Gujarati using faster-whisper large-v3.
    Saves .txt transcripts and a pipe-separated metadata.csv.

    IMPORTANT: After this runs, you MUST manually review the transcripts
    in data/filtered/transcripts/ and correct errors before fine-tuning.
    """
    filtered_audio_dir = os.path.join(config.filtered_dir, "audio")
    transcripts_dir = os.path.join(config.filtered_dir, "transcripts")

    metadata = transcribe_all_filtered(
        filtered_dir=filtered_audio_dir,
        transcripts_dir=transcripts_dir,
        model_size=config.whisper_model,
        device=config.device,
        compute_type="float16",
    )

    return metadata


# ============================================================
#  PASTE YOUR YOUTUBE URLs BELOW
# ============================================================
if __name__ == "__main__":
    urls = [
        # Paste your YouTube URLs here, one per line:
        # "https://youtube.com/watch?v=VIDEO_ID_1",
        # "https://youtube.com/watch?v=VIDEO_ID_2",
    ]

    if not urls:
        print("⚠️  No URLs provided. Edit this file and add YouTube URLs to the `urls` list.")
        sys.exit(1)

    run_download_and_separate(urls)
