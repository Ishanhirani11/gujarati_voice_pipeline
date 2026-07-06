"""
Phase 2 — Translation Pipeline
This is the everyday-use tool. YouTube has NOTHING to do with this.

I give it a Gujarati audio file.
It gives me back Hindi and English audio in the same speaker's voice.

Steps:
    1. Validate input audio
    2. Transcribe (faster-whisper → Gujarati with timestamps)
    3. Print transcript
    4. Translate (Helsinki-NLP → Hindi or English)
    5. Print translation
    6. Synthesize (fine-tuned XTTS-v2 → speaker's voice)
    7. Match duration (librosa time-stretch)
    8. Assemble final audio (concatenate with pauses)
    9. Return results dict

Output files: output.wav AND output.mp3 (128kbps)
"""

import os
import sys
import time
import subprocess
import logging
from typing import Dict

logger = logging.getLogger(__name__)

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.settings import config
from services.transcriber import GujaratiTranscriber
from services.translator import TextTranslator
from services.tts import VoiceCloningTTS
from services.audio_utils import match_duration, normalize_loudness, assemble_final_audio


# ---- Module-level model cache (load once, reuse across calls) ----
_transcriber = None
_translator_hi = None
_translator_en = None
_tts = None


def _get_transcriber() -> GujaratiTranscriber:
    """Load transcriber once, reuse."""
    global _transcriber
    if _transcriber is None:
        _transcriber = GujaratiTranscriber(
            model_size=config.whisper_model,
            device=config.device,
            compute_type="float16",
        )
    return _transcriber


def _get_translator(target_language: str) -> TextTranslator:
    """Load translator once per language, reuse."""
    global _translator_hi, _translator_en
    if target_language == "hi":
        if _translator_hi is None:
            _translator_hi = TextTranslator("hi", device=config.device)
        return _translator_hi
    elif target_language == "en":
        if _translator_en is None:
            _translator_en = TextTranslator("en", device=config.device)
        return _translator_en
    else:
        raise ValueError(f"Unsupported target language: {target_language}")


def _get_tts() -> VoiceCloningTTS:
    """Load TTS model once, reuse."""
    global _tts
    if _tts is None:
        _tts = VoiceCloningTTS(
            model_path=config.fine_tuned_model_dir,
            device=config.device,
        )
    return _tts


def translate_audio(
    input_path: str,
    target_language: str,
    output_dir: str = None,
) -> Dict:
    """
    Translate a Gujarati audio file to Hindi or English in the speaker's voice.

    Args:
        input_path: Path to the input Gujarati audio file.
        target_language: 'hi' (Hindi) or 'en' (English).
        output_dir: Directory for output files. Defaults to config.outputs_dir.

    Returns:
        Dict with keys:
            - input_path: original audio path
            - target_language: 'hi' or 'en'
            - gujarati_transcript: full Gujarati text
            - translated_text: full translated text
            - segments: list of segment dicts with all details
            - output_wav: path to final WAV
            - output_mp3: path to final MP3
            - timings: dict of step durations in seconds
    """
    total_start = time.time()
    timings = {}

    lang_label = "Hindi" if target_language == "hi" else "English"

    if output_dir is None:
        output_dir = config.outputs_dir

    os.makedirs(output_dir, exist_ok=True)

    # Create a subdirectory for this translation
    input_basename = os.path.splitext(os.path.basename(input_path))[0]
    job_dir = os.path.join(output_dir, f"{input_basename}_{target_language}")
    synth_dir = os.path.join(job_dir, "segments")
    os.makedirs(synth_dir, exist_ok=True)

    logger.info(f"\n{'='*60}")
    logger.info(f"GUJARATI → {lang_label.upper()} TRANSLATION")
    logger.info(f"{'='*60}")
    logger.info(f"  Input:    {input_path}")
    logger.info(f"  Output:   {job_dir}")
    logger.info(f"{'='*60}\n")

    # ========================================
    #  STEP 1: Validate input audio
    # ========================================
    t = time.time()

    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input audio not found: {input_path}")

    supported = (".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".wma")
    ext = os.path.splitext(input_path)[1].lower()
    if ext not in supported:
        raise ValueError(
            f"Unsupported audio format: {ext}\n"
            f"Supported: {', '.join(supported)}"
        )

    timings["1_validate"] = round(time.time() - t, 2)
    logger.info(f"[STEP 1/8] ✓ Input validated ({ext})")

    # ========================================
    #  STEP 2: Transcribe → Gujarati
    # ========================================
    t = time.time()
    logger.info("[STEP 2/8] Transcribing in Gujarati...")

    transcriber = _get_transcriber()
    asr_result = transcriber.transcribe(input_path)

    segments = []
    for seg in asr_result["segments"]:
        segments.append({
            "start_time": seg["start"],
            "end_time": seg["end"],
            "text": seg["text"],
            "duration": round(seg["end"] - seg["start"], 3),
        })

    gujarati_full = asr_result["text"]
    timings["2_transcribe"] = round(time.time() - t, 2)

    # ========================================
    #  STEP 3: Print transcript
    # ========================================
    logger.info(f"\n{'─'*60}")
    logger.info(f"GUJARATI TRANSCRIPT")
    logger.info(f"{'─'*60}")
    for i, seg in enumerate(segments, 1):
        logger.info(f"  [{seg['start_time']:.1f}s – {seg['end_time']:.1f}s] {seg['text']}")
    logger.info(f"{'─'*60}")
    logger.info(f"  Full: {gujarati_full}")
    logger.info(f"{'─'*60}\n")

    # ========================================
    #  STEP 4: Translate → target language
    # ========================================
    t = time.time()
    logger.info(f"[STEP 4/8] Translating to {lang_label}...")

    translator = _get_translator(target_language)
    segments = translator.translate_segments(segments)

    translated_full = " ".join(seg["translated_text"] for seg in segments).strip()
    timings["4_translate"] = round(time.time() - t, 2)

    # ========================================
    #  STEP 5: Print translation
    # ========================================
    logger.info(f"\n{'─'*60}")
    logger.info(f"{lang_label.upper()} TRANSLATION")
    logger.info(f"{'─'*60}")
    for i, seg in enumerate(segments, 1):
        logger.info(
            f"  [{seg['start_time']:.1f}s – {seg['end_time']:.1f}s] "
            f"{seg['text'][:30]}... → {seg['translated_text']}"
        )
    logger.info(f"{'─'*60}")
    logger.info(f"  Full: {translated_full}")
    logger.info(f"{'─'*60}\n")

    # ========================================
    #  STEP 6: Synthesize with XTTS-v2
    # ========================================
    t = time.time()
    logger.info(f"[STEP 6/8] Synthesizing in speaker's voice ({lang_label})...")

    tts = _get_tts()
    segments = tts.synthesize_segments(segments, synth_dir, target_language)

    timings["6_synthesize"] = round(time.time() - t, 2)

    # ========================================
    #  STEP 7: Match duration
    # ========================================
    t = time.time()
    logger.info("[STEP 7/8] Matching segment durations...")

    for seg in segments:
        synth_path = seg.get("synthesized_path", "")
        if synth_path and os.path.exists(synth_path):
            target_dur = seg.get("duration", 0)
            if target_dur > 0:
                match_duration(synth_path, target_dur)

    timings["7_duration_match"] = round(time.time() - t, 2)

    # ========================================
    #  STEP 8: Assemble final audio
    # ========================================
    t = time.time()
    logger.info("[STEP 8/8] Assembling final audio...")

    output_wav = os.path.join(job_dir, "output.wav")
    assemble_final_audio(segments, output_wav, sample_rate=22050)

    # Normalize loudness against the original input
    normalize_loudness(output_wav, input_path)

    # Convert to MP3 (128kbps)
    output_mp3 = os.path.join(job_dir, "output.mp3")
    _convert_to_mp3(output_wav, output_mp3)

    timings["8_assemble"] = round(time.time() - t, 2)

    # ========================================
    #  FINAL SUMMARY
    # ========================================
    total_time = round(time.time() - total_start, 2)
    timings["total"] = total_time

    logger.info(f"\n{'='*60}")
    logger.info(f"TRANSLATION COMPLETE")
    logger.info(f"{'='*60}")
    logger.info(f"  Language:    Gujarati → {lang_label}")
    logger.info(f"  Output WAV:  {output_wav}")
    logger.info(f"  Output MP3:  {output_mp3}")
    logger.info(f"  Total time:  {total_time:.1f}s")
    logger.info(f"{'─'*60}")
    logger.info(f"  Step timings:")
    for step, dur in timings.items():
        if step != "total":
            logger.info(f"    {step:25s} {dur:6.1f}s")
    logger.info(f"{'='*60}\n")

    return {
        "input_path": os.path.abspath(input_path),
        "target_language": target_language,
        "gujarati_transcript": gujarati_full,
        "translated_text": translated_full,
        "segments": segments,
        "output_wav": os.path.abspath(output_wav),
        "output_mp3": os.path.abspath(output_mp3),
        "timings": timings,
    }


def _convert_to_mp3(wav_path: str, mp3_path: str, bitrate: str = "128k"):
    """Convert WAV to MP3 using ffmpeg."""
    try:
        cmd = [
            "ffmpeg", "-y",
            "-i", wav_path,
            "-codec:a", "libmp3lame",
            "-b:a", bitrate,
            mp3_path,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if result.returncode == 0:
            logger.info(f"[MP3] Saved: {mp3_path}")
        else:
            logger.warning(f"[MP3] ffmpeg failed: {result.stderr[:200]}")
    except FileNotFoundError:
        logger.warning(
            "[MP3] ffmpeg not found. Skipping MP3 conversion. "
            "Install with: apt-get install ffmpeg"
        )
    except subprocess.TimeoutExpired:
        logger.warning("[MP3] ffmpeg timed out.")
