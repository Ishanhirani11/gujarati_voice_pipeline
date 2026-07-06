"""
YouTube Audio Downloader
Downloads audio from YouTube videos using yt-dlp.
Used ONLY for Phase 1 (fine-tuning data collection).
Phase 2 (translation) takes audio files directly — no YouTube involved.
"""

import os
import subprocess
import re
import logging

logger = logging.getLogger(__name__)


def _is_valid_youtube_url(url: str) -> bool:
    """Check if the URL looks like a valid YouTube URL."""
    patterns = [
        r'(https?://)?(www\.)?youtube\.com/watch\?v=[\w-]+',
        r'(https?://)?(www\.)?youtu\.be/[\w-]+',
        r'(https?://)?(www\.)?youtube\.com/shorts/[\w-]+',
    ]
    return any(re.match(p, url) for p in patterns)


def _extract_video_id(url: str) -> str:
    """Extract the video ID from a YouTube URL for use as filename."""
    patterns = [
        r'(?:v=|youtu\.be/|shorts/)([\w-]+)',
    ]
    for p in patterns:
        match = re.search(p, url)
        if match:
            return match.group(1)
    return "unknown"


def download_audio(url: str, output_dir: str) -> str:
    """
    Download audio from a YouTube video as WAV (44100 Hz, stereo).

    Args:
        url: YouTube video URL.
        output_dir: Directory to save the downloaded WAV file.

    Returns:
        Absolute path to the downloaded WAV file.

    Raises:
        ValueError: If the URL is not a valid YouTube URL.
        RuntimeError: If the download fails (private video, network error, etc.).
    """
    # --- Validate URL ---
    if not url or not isinstance(url, str):
        raise ValueError(f"Invalid URL provided: {url}")
    if not _is_valid_youtube_url(url.strip()):
        raise ValueError(
            f"Not a valid YouTube URL: {url}\n"
            "Expected format: https://youtube.com/watch?v=VIDEO_ID "
            "or https://youtu.be/VIDEO_ID"
        )

    # --- Prepare output path ---
    os.makedirs(output_dir, exist_ok=True)
    video_id = _extract_video_id(url)
    output_path = os.path.join(output_dir, f"{video_id}.wav")

    # --- Skip if already downloaded ---
    if os.path.exists(output_path) and os.path.getsize(output_path) > 0:
        logger.info(f"[SKIP] Already exists: {output_path}")
        return os.path.abspath(output_path)

    # --- Download with yt-dlp ---
    logger.info(f"[DOWNLOAD] {url} -> {output_path}")
    cmd = [
        "yt-dlp",
        "--extract-audio",
        "--audio-format", "wav",
        "--postprocessor-args", "ffmpeg:-ar 44100 -ac 2",
        "--no-playlist",
        "--output", output_path,
        url.strip(),
    ]

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=600,  # 10-minute timeout per video
        )
    except FileNotFoundError:
        raise RuntimeError(
            "yt-dlp is not installed. Install it with: pip install yt-dlp"
        )
    except subprocess.TimeoutExpired:
        raise RuntimeError(
            f"Download timed out after 10 minutes for: {url}"
        )

    if result.returncode != 0:
        stderr = result.stderr.strip()
        # Provide clear error messages for common failures
        if "Private video" in stderr or "Sign in" in stderr:
            raise RuntimeError(f"Video is private or requires sign-in: {url}")
        elif "not a valid URL" in stderr or "Unsupported URL" in stderr:
            raise RuntimeError(f"yt-dlp could not process this URL: {url}")
        elif "Unable to download" in stderr or "HTTP Error" in stderr:
            raise RuntimeError(
                f"Network error downloading {url}. Check your connection.\n"
                f"Details: {stderr[-500:]}"
            )
        else:
            raise RuntimeError(
                f"yt-dlp failed for {url}.\n"
                f"Exit code: {result.returncode}\n"
                f"stderr: {stderr[-500:]}"
            )

    # yt-dlp may append extra extensions — find the actual output file
    if not os.path.exists(output_path):
        # Check for common yt-dlp naming quirks
        possible = output_path.replace(".wav", ".wav.wav")
        if os.path.exists(possible):
            os.rename(possible, output_path)
        else:
            # Search directory for the video ID
            for f in os.listdir(output_dir):
                if video_id in f and f.endswith(".wav"):
                    actual = os.path.join(output_dir, f)
                    os.rename(actual, output_path)
                    break
            else:
                raise RuntimeError(
                    f"Download appeared to succeed but output file not found at: {output_path}"
                )

    logger.info(f"[DONE] Downloaded: {output_path}")
    return os.path.abspath(output_path)
