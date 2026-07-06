"""
Audio Processing Utilities
Helpers for duration matching, loudness normalization, and final assembly.

Used in Phase 2 (translation pipeline) to produce polished output audio.
"""

import os
import logging
from typing import List, Dict

import numpy as np
import librosa
import soundfile as sf

logger = logging.getLogger(__name__)

# Maximum time-stretch ratio to avoid robotic artifacts
_MAX_STRETCH_RATIO = 1.3


def clean_audio_noise(input_path: str, output_path: str):
    """
    Clean background noise using noisereduce.

    Args:
        input_path: Path to noisy audio.
        output_path: Path to save cleaned audio.
    """
    import noisereduce as nr

    data, rate = librosa.load(input_path, sr=None)
    reduced_noise = nr.reduce_noise(y=data, sr=rate)
    sf.write(output_path, reduced_noise, rate)


def resample_audio(input_path: str, output_path: str, target_sr: int = 22050):
    """
    Resample audio file to target sample rate.

    Args:
        input_path: Path to input audio.
        output_path: Path to save resampled audio.
        target_sr: Target sample rate (default 22050).
    """
    data, rate = librosa.load(input_path, sr=target_sr)
    sf.write(output_path, data, target_sr)


def match_duration(
    synthesized_path: str,
    target_duration: float,
    output_path: str = None,
) -> str:
    """
    Adjust the speaking rate of synthesized audio to match a target duration.

    Uses librosa's time-stretch. If the required stretch ratio exceeds
    _MAX_STRETCH_RATIO (1.3x), we leave a silence gap at the end rather
    than over-stretching (which causes robotic artifacts).

    Args:
        synthesized_path: Path to the synthesized WAV file.
        target_duration: Desired duration in seconds.
        output_path: Where to save. If None, overwrites the input file.

    Returns:
        Path to the duration-matched audio file.
    """
    if output_path is None:
        output_path = synthesized_path

    audio, sr = librosa.load(synthesized_path, sr=None)
    current_duration = len(audio) / sr

    if current_duration <= 0 or target_duration <= 0:
        return synthesized_path

    # stretch_ratio > 1 = slow down (make longer), < 1 = speed up (make shorter)
    stretch_ratio = current_duration / target_duration

    if abs(stretch_ratio - 1.0) < 0.05:
        # Already close enough (within 5%), no adjustment needed
        if output_path != synthesized_path:
            sf.write(output_path, audio, sr)
        return output_path

    # Clamp stretch ratio to avoid artifacts
    if stretch_ratio > _MAX_STRETCH_RATIO:
        logger.info(
            f"  [DURATION] Stretch ratio {stretch_ratio:.2f} exceeds {_MAX_STRETCH_RATIO}x. "
            f"Padding with silence instead."
        )
        # Time-stretch to max ratio, then pad with silence
        stretched = librosa.effects.time_stretch(audio, rate=_MAX_STRETCH_RATIO)
        stretched_duration = len(stretched) / sr
        gap_duration = max(0, target_duration - stretched_duration)
        gap_samples = int(gap_duration * sr)
        audio_out = np.concatenate([stretched, np.zeros(gap_samples)])

    elif stretch_ratio < (1.0 / _MAX_STRETCH_RATIO):
        logger.info(
            f"  [DURATION] Speed-up ratio {stretch_ratio:.2f} exceeds limit. "
            f"Clamping to {1/_MAX_STRETCH_RATIO:.2f}x."
        )
        audio_out = librosa.effects.time_stretch(audio, rate=1.0 / _MAX_STRETCH_RATIO)
        # Trim to target duration
        target_samples = int(target_duration * sr)
        audio_out = audio_out[:target_samples]

    else:
        # Normal stretch
        audio_out = librosa.effects.time_stretch(audio, rate=stretch_ratio)

    # Trim or pad to exact target duration
    target_samples = int(target_duration * sr)
    if len(audio_out) > target_samples:
        audio_out = audio_out[:target_samples]
    elif len(audio_out) < target_samples:
        pad = np.zeros(target_samples - len(audio_out))
        audio_out = np.concatenate([audio_out, pad])

    sf.write(output_path, audio_out, sr)
    return output_path


def normalize_loudness(
    audio_path: str,
    reference_path: str,
    output_path: str = None,
) -> str:
    """
    Normalize the loudness of audio to match a reference file using RMS normalization.

    Args:
        audio_path: Path to the audio to normalize.
        reference_path: Path to the reference audio (original input).
        output_path: Where to save. If None, overwrites audio_path.

    Returns:
        Path to the normalized audio file.
    """
    if output_path is None:
        output_path = audio_path

    audio, sr = librosa.load(audio_path, sr=None)
    reference, ref_sr = librosa.load(reference_path, sr=sr)

    # Calculate RMS of both
    rms_audio = np.sqrt(np.mean(audio ** 2))
    rms_ref = np.sqrt(np.mean(reference ** 2))

    if rms_audio <= 0:
        logger.warning("[LOUDNESS] Audio RMS is zero, skipping normalization.")
        return audio_path

    # Scale audio to match reference RMS
    scale_factor = rms_ref / rms_audio
    normalized = audio * scale_factor

    # Clip to prevent distortion
    normalized = np.clip(normalized, -1.0, 1.0)

    sf.write(output_path, normalized, sr)
    return output_path


def assemble_final_audio(
    segments: List[Dict],
    output_path: str,
    sample_rate: int = 22050,
    gap_seconds: float = 0.15,
) -> str:
    """
    Concatenate all synthesized segment audio files into a single final output,
    inserting correct pause gaps between segments.

    Args:
        segments: List of dicts, each with 'synthesized_path' (and optionally
                  'start_time'/'end_time' for computing inter-segment gaps).
        output_path: Path to save the final assembled WAV.
        sample_rate: Output sample rate (default 22050).
        gap_seconds: Default gap between segments if timestamps are unavailable.

    Returns:
        Absolute path to the assembled audio file.
    """
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    all_chunks = []

    for i, seg in enumerate(segments):
        synth_path = seg.get("synthesized_path", "")
        if not synth_path or not os.path.exists(synth_path):
            continue

        # Load segment audio
        audio, sr = librosa.load(synth_path, sr=sample_rate)
        all_chunks.append(audio)

        # Compute gap to next segment
        if i < len(segments) - 1:
            next_seg = segments[i + 1]
            current_end = seg.get("end_time", None)
            next_start = next_seg.get("start_time", None)

            if current_end is not None and next_start is not None:
                gap = max(0, next_start - current_end)
                gap = min(gap, 3.0)  # Cap gaps at 3 seconds
            else:
                gap = gap_seconds

            gap_samples = int(gap * sample_rate)
            if gap_samples > 0:
                all_chunks.append(np.zeros(gap_samples))

    if not all_chunks:
        logger.warning("[ASSEMBLE] No audio segments to assemble.")
        return ""

    final = np.concatenate(all_chunks)

    # Clip to prevent distortion
    final = np.clip(final, -1.0, 1.0)

    sf.write(output_path, final, sample_rate)

    duration = len(final) / sample_rate
    logger.info(f"[ASSEMBLE] Final audio: {duration:.1f}s → {output_path}")

    return os.path.abspath(output_path)
