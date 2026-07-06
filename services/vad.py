"""
Silero VAD Segmentation Service
Splits long vocal audio into short 2–10 second speech segments for XTTS-v2 fine-tuning.

All output segments are resampled to 22050 Hz mono.
XTTS-v2 fine-tuning will FAIL SILENTLY if audio is the wrong sample rate or stereo.
"""

import os
import logging
from typing import List, Dict

import torch
import librosa
import soundfile as sf
import numpy as np

logger = logging.getLogger(__name__)

# Silero VAD operates at 16 kHz internally
_SILERO_SAMPLE_RATE = 16000


class VADSegmenter:
    """
    Loads Silero VAD once and reuses it across calls.
    Call segment_audio() for each vocal file.
    """

    def __init__(self):
        logger.info("[VAD] Loading Silero VAD model...")
        self.model, self.utils = torch.hub.load(
            repo_or_dir="snakers4/silero-vad",
            model="silero_vad",
            force_reload=False,
            onnx=False,
        )
        (
            self.get_speech_timestamps,
            self.save_audio,
            self.read_audio,
            self.VADIterator,
            self.collect_chunks,
        ) = self.utils
        logger.info("[VAD] Silero VAD loaded successfully.")

    def segment_audio(
        self,
        audio_path: str,
        output_dir: str,
        min_segment_sec: float = 2.0,
        max_segment_sec: float = 10.0,
        target_sr: int = 22050,
    ) -> List[Dict]:
        """
        Detect speech boundaries and split audio into individual segments.

        Args:
            audio_path: Path to the input vocal WAV file.
            output_dir: Directory to save the segment WAV files.
            min_segment_sec: Minimum segment duration in seconds (default 2.0).
            max_segment_sec: Maximum segment duration in seconds (default 10.0).
            target_sr: Output sample rate (default 22050 Hz, required by XTTS-v2).

        Returns:
            List of dicts: [{"path": str, "start_time": float, "end_time": float, "duration": float}]
        """
        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        os.makedirs(output_dir, exist_ok=True)

        # --- Load audio at Silero's native 16 kHz for VAD detection ---
        logger.info(f"[VAD] Loading audio for VAD: {audio_path}")
        wav_16k, _ = librosa.load(audio_path, sr=_SILERO_SAMPLE_RATE, mono=True)
        wav_16k_tensor = torch.from_numpy(wav_16k).float()

        # --- Detect speech timestamps ---
        logger.info("[VAD] Detecting speech timestamps...")
        speech_timestamps = self.get_speech_timestamps(
            wav_16k_tensor,
            self.model,
            sampling_rate=_SILERO_SAMPLE_RATE,
            min_speech_duration_ms=500,       # Ignore speech shorter than 500ms
            min_silence_duration_ms=300,       # Allow 300ms gaps within a segment
            speech_pad_ms=150,                 # Pad each segment by 150ms on each side
            return_seconds=False,              # Return sample indices
        )

        if not speech_timestamps:
            logger.warning(f"[VAD] No speech detected in: {audio_path} — skipping.")
            return []

        logger.info(f"[VAD] Found {len(speech_timestamps)} raw speech regions.")

        # --- Also load audio at target sample rate (22050 Hz mono) for saving ---
        wav_target, _ = librosa.load(audio_path, sr=target_sr, mono=True)

        # --- Merge short adjacent segments / split long ones ---
        merged_regions = self._merge_and_split(
            speech_timestamps,
            min_segment_sec=min_segment_sec,
            max_segment_sec=max_segment_sec,
            source_sr=_SILERO_SAMPLE_RATE,
        )

        if not merged_regions:
            logger.warning(
                f"[VAD] All segments fell outside {min_segment_sec}–{max_segment_sec}s range. "
                f"Skipping: {audio_path}"
            )
            return []

        # --- Extract and save each segment ---
        segments = []
        for idx, region in enumerate(merged_regions):
            seg_filename = f"seg_{idx + 1:04d}.wav"
            seg_path = os.path.join(output_dir, seg_filename)

            # Convert sample indices from 16 kHz to target sample rate
            start_sample = int(region["start"] * target_sr / _SILERO_SAMPLE_RATE)
            end_sample = int(region["end"] * target_sr / _SILERO_SAMPLE_RATE)

            # Clamp to valid range
            start_sample = max(0, start_sample)
            end_sample = min(len(wav_target), end_sample)

            segment_audio = wav_target[start_sample:end_sample]
            duration = len(segment_audio) / target_sr

            # Final duration check
            if duration < min_segment_sec or duration > max_segment_sec:
                continue

            # Save as 22050 Hz mono WAV
            sf.write(seg_path, segment_audio, target_sr)

            start_time = round(region["start"] / _SILERO_SAMPLE_RATE, 3)
            end_time = round(region["end"] / _SILERO_SAMPLE_RATE, 3)

            segments.append({
                "path": os.path.abspath(seg_path),
                "start_time": start_time,
                "end_time": end_time,
                "duration": round(duration, 3),
            })

        logger.info(
            f"[VAD] Saved {len(segments)} segments "
            f"({min_segment_sec}–{max_segment_sec}s) to: {output_dir}"
        )
        return segments

    def _merge_and_split(
        self,
        timestamps: List[Dict],
        min_segment_sec: float,
        max_segment_sec: float,
        source_sr: int,
    ) -> List[Dict]:
        """
        Merge short adjacent speech regions into segments of at least min_segment_sec.
        Split any region longer than max_segment_sec into sub-segments.
        """
        min_samples = int(min_segment_sec * source_sr)
        max_samples = int(max_segment_sec * source_sr)
        merge_gap_samples = int(0.5 * source_sr)  # Merge if gap < 500ms

        # --- Step 1: Merge adjacent short regions ---
        merged = []
        current = {"start": timestamps[0]["start"], "end": timestamps[0]["end"]}

        for ts in timestamps[1:]:
            gap = ts["start"] - current["end"]
            combined_len = ts["end"] - current["start"]

            # Merge if the gap is small AND the combined length doesn't exceed max
            if gap <= merge_gap_samples and combined_len <= max_samples:
                current["end"] = ts["end"]
            else:
                merged.append(dict(current))
                current = {"start": ts["start"], "end": ts["end"]}

        merged.append(dict(current))

        # --- Step 2: Split regions that are too long ---
        final = []
        for region in merged:
            length = region["end"] - region["start"]

            if length <= max_samples:
                if length >= min_samples:
                    final.append(region)
                # else: discard — too short even after merging
            else:
                # Split into chunks of max_segment_sec
                start = region["start"]
                while start < region["end"]:
                    end = min(start + max_samples, region["end"])
                    chunk_len = end - start
                    if chunk_len >= min_samples:
                        final.append({"start": start, "end": end})
                    start = end

        return final


# ---- Module-level convenience function ----

_segmenter_instance = None


def segment_audio(
    audio_path: str,
    output_dir: str,
    min_segment_sec: float = 2.0,
    max_segment_sec: float = 10.0,
    target_sr: int = 22050,
) -> List[Dict]:
    """
    Convenience wrapper. Loads VAD model once and reuses it.

    Args:
        audio_path: Path to input vocal WAV file.
        output_dir: Directory to save segment WAV files.
        min_segment_sec: Minimum segment duration (default 2.0s).
        max_segment_sec: Maximum segment duration (default 10.0s).
        target_sr: Output sample rate (default 22050 Hz).

    Returns:
        List of dicts: [{"path", "start_time", "end_time", "duration"}]
    """
    global _segmenter_instance
    if _segmenter_instance is None:
        _segmenter_instance = VADSegmenter()

    return _segmenter_instance.segment_audio(
        audio_path=audio_path,
        output_dir=output_dir,
        min_segment_sec=min_segment_sec,
        max_segment_sec=max_segment_sec,
        target_sr=target_sr,
    )
