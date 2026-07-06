"""
Speaker Verification Filter
Compares every audio segment against a clean reference clip of the target speaker
using SpeechBrain's ECAPA-TDNN model. Discards crowd singing / non-target voices.

PREREQUISITE: You must place a clean recording of the target speaker at:
    data/reference/speaker_reference.wav
    - Minimum 20 seconds of ONLY the speaker talking (no music, no crowd).
    - If this file is missing or under 5 seconds, the script will raise a clear error.

THRESHOLD TUNING (config/settings.py → speaker_threshold):
    Default = 0.75
    - If crowd singing is being KEPT:  raise to 0.80
    - If real speech is being DROPPED: lower to 0.70
"""

import os
import shutil
import logging
from typing import List, Dict, Tuple

import torch
import torchaudio
from speechbrain.inference.speaker import EncoderClassifier

logger = logging.getLogger(__name__)

# ECAPA-TDNN operates at 16 kHz
_ECAPA_SAMPLE_RATE = 16000
_MIN_REFERENCE_SECONDS = 5.0


class SpeakerFilter:
    """
    Loads SpeechBrain ECAPA-TDNN once, extracts a reference embedding,
    and scores every segment against it.
    """

    def __init__(self, reference_audio_path: str, device: str = "cuda"):
        """
        Load the ECAPA-TDNN model and compute the reference speaker embedding.

        Args:
            reference_audio_path: Path to a clean WAV of the target speaker (≥20s recommended).
            device: 'cuda' or 'cpu'.

        Raises:
            FileNotFoundError: If the reference file does not exist.
            ValueError: If the reference file is shorter than 5 seconds.
        """
        # --- Validate reference file ---
        if not os.path.exists(reference_audio_path):
            raise FileNotFoundError(
                f"\n{'='*60}\n"
                f"REFERENCE FILE NOT FOUND\n"
                f"{'='*60}\n"
                f"Expected file at: {reference_audio_path}\n\n"
                f"Before running the speaker filter, you MUST place a clean\n"
                f"recording of ONLY the target speaker (no music, no crowd)\n"
                f"at that path. Minimum 20 seconds recommended.\n"
                f"{'='*60}"
            )

        # Check duration
        info = torchaudio.info(reference_audio_path)
        duration_sec = info.num_frames / info.sample_rate
        if duration_sec < _MIN_REFERENCE_SECONDS:
            raise ValueError(
                f"\n{'='*60}\n"
                f"REFERENCE FILE TOO SHORT\n"
                f"{'='*60}\n"
                f"File: {reference_audio_path}\n"
                f"Duration: {duration_sec:.1f}s (minimum required: {_MIN_REFERENCE_SECONDS}s)\n\n"
                f"Please provide a clean recording of at least 20 seconds\n"
                f"of ONLY the target speaker talking.\n"
                f"{'='*60}"
            )

        # --- Load model ---
        run_on = "cuda" if device == "cuda" and torch.cuda.is_available() else "cpu"
        logger.info(f"[SPEAKER] Loading ECAPA-TDNN on {run_on}...")

        self.classifier = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            run_opts={"device": run_on},
        )
        logger.info("[SPEAKER] ECAPA-TDNN loaded.")

        # --- Compute reference embedding ---
        logger.info(f"[SPEAKER] Computing reference embedding from: {reference_audio_path}")
        self.reference_embedding = self.get_embedding(reference_audio_path)
        logger.info(
            f"[SPEAKER] Reference embedding ready. "
            f"(source duration: {duration_sec:.1f}s)"
        )

    def get_embedding(self, audio_path: str) -> torch.Tensor:
        """
        Load audio at 16 kHz and return the speaker embedding vector.

        Args:
            audio_path: Path to a WAV file.

        Returns:
            Speaker embedding tensor (1, embedding_dim).
        """
        waveform, sr = torchaudio.load(audio_path)

        # Convert to mono if stereo
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        # Resample to 16 kHz if needed
        if sr != _ECAPA_SAMPLE_RATE:
            resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=_ECAPA_SAMPLE_RATE)
            waveform = resampler(waveform)

        # Get embedding — speechbrain expects (batch, time)
        embedding = self.classifier.encode_batch(waveform)
        return embedding.squeeze(0)  # (1, dim)

    def similarity_score(self, audio_path: str) -> float:
        """
        Compute cosine similarity between the audio and the reference speaker.

        Args:
            audio_path: Path to a WAV file.

        Returns:
            Cosine similarity score (float, range roughly -1 to 1, typically 0 to 1).
        """
        segment_embedding = self.get_embedding(audio_path)

        # Cosine similarity
        cos_sim = torch.nn.functional.cosine_similarity(
            self.reference_embedding.unsqueeze(0),
            segment_embedding.unsqueeze(0),
        )
        return cos_sim.item()

    def is_target_speaker(self, audio_path: str, threshold: float = 0.75) -> Tuple[bool, float]:
        """
        Determine if the audio is from the target speaker.

        Args:
            audio_path: Path to a WAV file.
            threshold: Minimum cosine similarity to accept.

        Returns:
            Tuple of (is_match: bool, score: float).
        """
        score = self.similarity_score(audio_path)
        return (score >= threshold, score)


def filter_segments(
    segments: List[Dict],
    reference_path: str,
    output_dir: str,
    threshold: float = 0.75,
    device: str = "cuda",
) -> Tuple[List[Dict], List[Dict]]:
    """
    Run speaker verification on every segment. Copy passing segments to output_dir.

    Args:
        segments: List of dicts with at least a "path" key (from VAD output).
        reference_path: Path to the clean reference audio of the target speaker.
        output_dir: Directory to copy accepted segments into.
        threshold: Cosine similarity threshold (default 0.75).
        device: 'cuda' or 'cpu'.

    Returns:
        Tuple of (kept_list, discarded_list). Each is a list of dicts with
        {"path": str, "score": float, "decision": "KEEP"/"DROP"}.
    """
    os.makedirs(output_dir, exist_ok=True)

    # --- Load model and reference ---
    speaker_filter = SpeakerFilter(
        reference_audio_path=reference_path,
        device=device,
    )

    kept = []
    discarded = []

    total = len(segments)
    logger.info(f"\n[FILTER] Evaluating {total} segments against reference speaker...")
    logger.info(f"[FILTER] Threshold: {threshold}")
    logger.info("")

    # --- Table header ---
    header = f"{'#':>4}  {'Segment':30s}  {'Score':>6}  {'Decision'}"
    separator = "-" * len(header)
    logger.info(header)
    logger.info(separator)

    for i, seg in enumerate(segments, 1):
        seg_path = seg["path"]
        filename = os.path.basename(seg_path)

        try:
            is_match, score = speaker_filter.is_target_speaker(seg_path, threshold)
        except Exception as e:
            logger.warning(f"  [ERROR] Could not process {filename}: {e}")
            discarded.append({"path": seg_path, "score": 0.0, "decision": "ERROR"})
            continue

        if is_match:
            decision = "KEEP"
            # Copy to filtered output directory
            dest_path = os.path.join(output_dir, filename)
            shutil.copy2(seg_path, dest_path)
            kept.append({
                "path": os.path.abspath(dest_path),
                "original_path": seg_path,
                "score": round(score, 4),
                "decision": decision,
            })
        else:
            decision = "DROP"
            discarded.append({
                "path": seg_path,
                "score": round(score, 4),
                "decision": decision,
            })

        # Print table row
        marker = "✓" if is_match else "✗"
        logger.info(f"{i:4d}  {filename:30s}  {score:6.4f}  {marker} {decision}")

    # --- Summary ---
    logger.info(separator)
    logger.info("")
    logger.info(f"{'='*60}")
    logger.info(f"SPEAKER FILTER SUMMARY")
    logger.info(f"{'='*60}")
    logger.info(f"  Total segments:    {total}")
    logger.info(f"  KEPT (speaker):    {len(kept)}")
    logger.info(f"  DROPPED (other):   {len(discarded)}")
    logger.info(f"  Threshold used:    {threshold}")
    logger.info(f"  Output directory:  {output_dir}")
    logger.info(f"{'='*60}")
    logger.info("")
    logger.info("THRESHOLD TUNING GUIDE:")
    logger.info("  If crowd singing is being KEPT  → raise threshold (e.g. 0.80)")
    logger.info("  If real speech is being DROPPED → lower threshold (e.g. 0.70)")
    logger.info("  Edit: config/settings.py → speaker_threshold")
    logger.info("")

    return kept, discarded
