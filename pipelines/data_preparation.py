"""
Phase 1 — Data Preparation Pipeline
Segments manually-placed audio files, filters by speaker, and transcribes.

YouTube download and Demucs separation have been REMOVED.
Instead, place your audio files directly in data/manual_audio/.

Usage on Kaggle:
    1. Place audio files in data/manual_audio/ (WAV, MP3, M4A, OGG, FLAC)
    2. run_segmentation() — converts to WAV if needed, then Silero VAD segmentation
    3. run_speaker_filter() — ECAPA-TDNN speaker verification to discard non-speaker audio
    4. run_transcription() — faster-whisper Gujarati ASR + metadata.csv generation
"""

import os
import sys
import subprocess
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
from services.vad import segment_audio
from services.speaker_filter import filter_segments
from services.transcriber import transcribe_all_filtered


# Supported input formats (will be converted to WAV if not already)
_SUPPORTED_FORMATS = (".wav", ".mp3", ".m4a", ".ogg", ".flac")


def _convert_to_wav(input_path: str, output_path: str, target_sr: int = 22050) -> str:
    """
    Convert any supported audio format to WAV (22050 Hz mono) using ffmpeg.

    Args:
        input_path: Path to the input audio file.
        output_path: Path to save the converted WAV file.
        target_sr: Target sample rate (default 22050 Hz).

    Returns:
        Absolute path to the converted WAV file.
    """
    if os.path.exists(output_path) and os.path.getsize(output_path) > 0:
        logger.info(f"  [SKIP] Already converted: {os.path.basename(output_path)}")
        return os.path.abspath(output_path)

    cmd = [
        "ffmpeg", "-y",
        "-i", input_path,
        "-ar", str(target_sr),
        "-ac", "1",  # mono
        "-acodec", "pcm_s16le",
        output_path,
    ]

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if result.returncode != 0:
            raise RuntimeError(f"ffmpeg failed: {result.stderr[:300]}")
    except FileNotFoundError:
        raise RuntimeError(
            "ffmpeg not found. Install with: apt-get install ffmpeg"
        )

    logger.info(f"  [CONVERTED] {os.path.basename(input_path)} → {os.path.basename(output_path)}")
    return os.path.abspath(output_path)


def run_segmentation():
    """
    Reads audio files from data/manual_audio/, converts non-WAV files to
    WAV (22050 Hz mono), then segments them into 2–10 second chunks using Silero VAD.

    Output goes to data/segments/audio/<source_name>/
    """
    manual_dir = config.manual_audio_dir
    segments_audio_dir = os.path.join(config.segments_dir, "audio")

    # Find all supported audio files
    if not os.path.exists(manual_dir):
        logger.error(f"Manual audio directory not found: {manual_dir}")
        logger.error("Create it and place your audio files there.")
        return []

    audio_files = sorted([
        f for f in os.listdir(manual_dir)
        if f.lower().endswith(_SUPPORTED_FORMATS)
    ])

    if not audio_files:
        logger.warning(f"No audio files found in {manual_dir}")
        logger.warning(f"Supported formats: {', '.join(_SUPPORTED_FORMATS)}")
        return []

    all_segments = []
    total = len(audio_files)

    for i, filename in enumerate(audio_files, 1):
        logger.info(f"\n{'='*60}")
        logger.info(f"[{i}/{total}] Processing: {filename}")
        logger.info(f"{'='*60}")

        input_path = os.path.join(manual_dir, filename)
        basename = os.path.splitext(filename)[0]
        ext = os.path.splitext(filename)[1].lower()

        # Convert to WAV if not already WAV
        if ext != ".wav":
            converted_dir = os.path.join("data", "converted_audio")
            os.makedirs(converted_dir, exist_ok=True)
            wav_path = os.path.join(converted_dir, f"{basename}.wav")
            try:
                input_path = _convert_to_wav(input_path, wav_path, config.sample_rate)
            except Exception as e:
                logger.error(f"  [FAILED] Conversion failed for {filename}: {e}")
                continue
        else:
            input_path = os.path.abspath(input_path)

        # Segment with Silero VAD
        seg_output_dir = os.path.join(segments_audio_dir, basename)

        try:
            segments = segment_audio(
                audio_path=input_path,
                output_dir=seg_output_dir,
                min_segment_sec=config.min_segment_sec,
                max_segment_sec=config.max_segment_sec,
                target_sr=config.sample_rate,
            )
            all_segments.extend(segments)
            logger.info(f"  → {len(segments)} segments saved to {seg_output_dir}")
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
