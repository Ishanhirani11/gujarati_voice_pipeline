"""
Demucs Vocal Separator
Separates vocals from background music/instruments using the htdemucs_ft model.

IMPORTANT: Demucs removes instruments (guitar, drums, etc.) perfectly.
It CANNOT remove singing voices — crowd singing will still be in the vocals track.
That problem is solved later in Prompt 4 (Speaker Verification Filter).
"""

import os
import subprocess
import shutil
import logging
import torch

logger = logging.getLogger(__name__)


def separate_vocals(audio_path: str, output_dir: str) -> str:
    """
    Separate vocals from background music using Demucs (htdemucs_ft, two-stem mode).

    Args:
        audio_path: Path to the input audio file (WAV).
        output_dir: Directory to save the separated vocals.

    Returns:
        Absolute path to the extracted vocals.wav file.

    Raises:
        FileNotFoundError: If the input audio file does not exist.
        RuntimeError: If Demucs fails to process the audio.
    """
    # --- Validate input ---
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"Input audio file not found: {audio_path}")

    os.makedirs(output_dir, exist_ok=True)

    # --- Determine output filename ---
    basename = os.path.splitext(os.path.basename(audio_path))[0]
    final_vocals_path = os.path.join(output_dir, f"{basename}_vocals.wav")

    # --- Skip if already separated ---
    if os.path.exists(final_vocals_path) and os.path.getsize(final_vocals_path) > 0:
        logger.info(f"[SKIP] Vocals already exist: {final_vocals_path}")
        return os.path.abspath(final_vocals_path)

    # --- Choose device ---
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"[DEMUCS] Processing: {audio_path} on {device}")

    # --- Run Demucs ---
    success = _run_demucs(audio_path, output_dir, device)

    # --- CUDA OOM fallback to CPU ---
    if not success and device == "cuda":
        logger.warning(
            "[WARNING] CUDA out of memory. Falling back to CPU. "
            "This will be slower but will still work."
        )
        success = _run_demucs(audio_path, output_dir, "cpu")

    if not success:
        raise RuntimeError(f"Demucs failed to process: {audio_path}")

    # --- Locate the vocals file produced by Demucs ---
    # Demucs outputs to: <output_dir>/htdemucs_ft/<basename>/vocals.wav
    demucs_vocals = os.path.join(output_dir, "htdemucs_ft", basename, "vocals.wav")

    if not os.path.exists(demucs_vocals):
        # Sometimes the path structure can vary; search for it
        for root, dirs, files in os.walk(output_dir):
            if "vocals.wav" in files and "htdemucs" in root:
                demucs_vocals = os.path.join(root, "vocals.wav")
                break
        else:
            raise RuntimeError(
                f"Demucs completed but vocals.wav not found in {output_dir}"
            )

    # --- Move vocals to final location ---
    shutil.move(demucs_vocals, final_vocals_path)
    logger.info(f"[DONE] Vocals saved: {final_vocals_path}")

    # --- Clean up Demucs temp directories ---
    demucs_temp = os.path.join(output_dir, "htdemucs_ft")
    if os.path.exists(demucs_temp):
        shutil.rmtree(demucs_temp, ignore_errors=True)

    return os.path.abspath(final_vocals_path)


def _run_demucs(audio_path: str, output_dir: str, device: str) -> bool:
    """
    Run the Demucs command. Returns True on success, False on failure.
    """
    cmd = [
        "python", "-m", "demucs",
        "--two-stems", "vocals",
        "-n", "htdemucs_ft",
        "--device", device,
        "-o", output_dir,
        audio_path,
    ]

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=1800,  # 30-minute timeout
        )
    except FileNotFoundError:
        raise RuntimeError(
            "Demucs is not installed. Install it with: pip install demucs"
        )
    except subprocess.TimeoutExpired:
        logger.error(f"[TIMEOUT] Demucs timed out after 30 minutes for: {audio_path}")
        return False

    if result.returncode != 0:
        stderr = result.stderr.strip()
        if "CUDA" in stderr or "out of memory" in stderr.lower():
            logger.warning(f"[OOM] CUDA out of memory:\n{stderr[-300:]}")
            return False
        logger.error(f"[ERROR] Demucs failed:\n{stderr[-500:]}")
        return False

    return True
