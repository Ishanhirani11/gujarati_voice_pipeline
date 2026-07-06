"""
Voice Cloning TTS Service
Synthesizes translated text into speech using the fine-tuned XTTS-v2 model.

After fine-tuning, the model does NOT need a reference clip.
It already knows the speaker's voice completely.

Max 200 characters per synthesis call. Longer text is split at sentence
boundaries and the resulting audio chunks are concatenated.
"""

import os
import re
import logging
from typing import List, Dict

import torch
import numpy as np
import soundfile as sf
from TTS.tts.configs.xtts_config import XttsConfig
from TTS.tts.models.xtts import Xtts

logger = logging.getLogger(__name__)

# XTTS-v2 max input length per call
_MAX_CHARS_PER_CALL = 200

# Language codes that XTTS-v2 understands
_XTTS_LANG_MAP = {
    "hi": "hi",
    "en": "en",
    "gu": "gu",
}


class VoiceCloningTTS:
    """
    Loads the fine-tuned XTTS-v2 model once and synthesizes speech
    in the speaker's cloned voice.
    """

    def __init__(self, model_path: str, device: str = "cuda"):
        """
        Load the fine-tuned XTTS-v2 model.

        Args:
            model_path: Path to the fine-tuned model directory.
            device: 'cuda' or 'cpu'.

        Raises:
            FileNotFoundError: If the model directory or config is missing.
        """
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"\n{'='*60}\n"
                f"FINE-TUNED MODEL NOT FOUND\n"
                f"{'='*60}\n"
                f"Expected model at: {model_path}\n\n"
                f"Run the fine-tuning pipeline first (Prompt 6).\n"
                f"{'='*60}"
            )

        self.device = device if torch.cuda.is_available() and device == "cuda" else "cpu"

        logger.info(f"[TTS] Loading fine-tuned XTTS-v2 from: {model_path}")

        # Load config
        config_path = os.path.join(model_path, "config.json")
        if not os.path.exists(config_path):
            # Search for config in subdirectories
            for root, dirs, files in os.walk(model_path):
                if "config.json" in files:
                    config_path = os.path.join(root, "config.json")
                    model_path = root
                    break
            else:
                raise FileNotFoundError(
                    f"config.json not found in {model_path}. "
                    f"Is the fine-tuning complete?"
                )

        config = XttsConfig()
        config.load_json(config_path)

        self.model = Xtts.init_from_config(config)
        self.model.load_checkpoint(config, checkpoint_dir=model_path, eval=True)
        self.model = self.model.to(self.device)

        logger.info(f"[TTS] Model loaded on {self.device}.")

    def synthesize(
        self,
        text: str,
        output_path: str,
        target_language: str = "hi",
    ) -> str:
        """
        Synthesize text into speech in the target language.

        If text > 200 chars, it is split at sentence boundaries and
        the audio chunks are concatenated.

        Args:
            text: Text to synthesize.
            output_path: Path to save the output WAV file.
            target_language: 'hi' or 'en'.

        Returns:
            Absolute path to the synthesized WAV file.
        """
        if not text or not text.strip():
            logger.warning("[TTS] Empty text, skipping synthesis.")
            return ""

        text = text.strip()
        xtts_lang = _XTTS_LANG_MAP.get(target_language, target_language)

        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

        # Split long text into chunks under 200 chars
        chunks = _split_text_for_tts(text, max_chars=_MAX_CHARS_PER_CALL)

        all_audio = []
        for chunk in chunks:
            chunk = chunk.strip()
            if not chunk:
                continue

            with torch.no_grad():
                outputs = self.model.synthesize(
                    chunk,
                    config=self.model.config,
                    speaker_wav=None,  # No reference needed — model is fine-tuned
                    language=xtts_lang,
                    gpt_cond_len=6,
                )

            # Extract waveform
            wav = outputs.get("wav", None)
            if wav is None:
                wav = outputs.get("waveform", None)

            if wav is not None:
                if isinstance(wav, torch.Tensor):
                    wav = wav.cpu().numpy()
                if wav.ndim > 1:
                    wav = wav.squeeze()
                all_audio.append(wav)

        if not all_audio:
            logger.warning(f"[TTS] No audio generated for: {text[:50]}...")
            return ""

        # Concatenate all chunks
        final_audio = np.concatenate(all_audio)

        # Save as WAV (22050 Hz, the XTTS-v2 default)
        sf.write(output_path, final_audio, 22050)

        return os.path.abspath(output_path)

    def synthesize_segments(
        self,
        segments: List[Dict],
        output_dir: str,
        target_language: str = "hi",
    ) -> List[Dict]:
        """
        Synthesize translated text for each segment.

        Args:
            segments: List of dicts with 'translated_text' key.
            output_dir: Directory to save individual segment WAVs.
            target_language: 'hi' or 'en'.

        Returns:
            Same list with 'synthesized_path' added to each segment.
        """
        os.makedirs(output_dir, exist_ok=True)
        total = len(segments)

        lang_label = "Hindi" if target_language == "hi" else "English"
        logger.info(f"\n[TTS] Synthesizing {total} segments in {lang_label}...")

        for i, seg in enumerate(segments, 1):
            text = seg.get("translated_text", "")
            if not text:
                seg["synthesized_path"] = ""
                continue

            output_path = os.path.join(output_dir, f"synth_{i:04d}.wav")

            try:
                path = self.synthesize(text, output_path, target_language)
                seg["synthesized_path"] = path
                logger.info(f"  [{i}/{total}] {text[:40]}... → {os.path.basename(path)}")
            except Exception as e:
                logger.error(f"  [{i}/{total}] FAILED: {e}")
                seg["synthesized_path"] = ""

        logger.info(f"[TTS] Done. {total} segments synthesized.\n")
        return segments


def _split_text_for_tts(text: str, max_chars: int = 200) -> List[str]:
    """
    Split text into chunks of at most max_chars, breaking at sentence boundaries.
    """
    if len(text) <= max_chars:
        return [text]

    # Try splitting at sentence boundaries
    sentences = re.split(r'(?<=[.!?।|,;])\s+', text)

    chunks = []
    current_chunk = ""

    for sentence in sentences:
        if len(current_chunk) + len(sentence) + 1 <= max_chars:
            current_chunk = f"{current_chunk} {sentence}".strip()
        else:
            if current_chunk:
                chunks.append(current_chunk)
            # If a single sentence is longer than max_chars, force-split it
            if len(sentence) > max_chars:
                words = sentence.split()
                current_chunk = ""
                for word in words:
                    if len(current_chunk) + len(word) + 1 <= max_chars:
                        current_chunk = f"{current_chunk} {word}".strip()
                    else:
                        if current_chunk:
                            chunks.append(current_chunk)
                        current_chunk = word
            else:
                current_chunk = sentence

    if current_chunk:
        chunks.append(current_chunk)

    return chunks
