"""
Text Translation Service
Translates Gujarati text to Hindi or English using Helsinki-NLP/opus-mt models.

Models load ONCE and stay loaded — never reloaded per call.

Supported translation pairs:
    Gujarati → Hindi:   Helsinki-NLP/opus-mt-gu-hi
    Gujarati → English: Helsinki-NLP/opus-mt-gu-en
"""

import re
import logging
from typing import List, Dict

import torch
from transformers import MarianMTModel, MarianTokenizer

logger = logging.getLogger(__name__)

# Model names for each target language
_MODEL_MAP = {
    "hi": "Helsinki-NLP/opus-mt-gu-hi",
    "en": "Helsinki-NLP/opus-mt-gu-en",
}


class TextTranslator:
    """
    Loads a Helsinki-NLP opus-mt model once for a specific target language
    and translates Gujarati text.
    """

    def __init__(self, target_language: str, device: str = "cuda"):
        """
        Load the translation model for the specified target language.

        Args:
            target_language: 'hi' (Hindi) or 'en' (English).
            device: 'cuda' or 'cpu'.

        Raises:
            ValueError: If target_language is not 'hi' or 'en'.
        """
        if target_language not in _MODEL_MAP:
            raise ValueError(
                f"Unsupported target language: '{target_language}'. "
                f"Use 'hi' (Hindi) or 'en' (English)."
            )

        self.target_language = target_language
        model_name = _MODEL_MAP[target_language]
        lang_label = "Hindi" if target_language == "hi" else "English"

        logger.info(f"[TRANSLATE] Loading {model_name} (Gujarati → {lang_label})...")

        self.tokenizer = MarianTokenizer.from_pretrained(model_name)
        self.model = MarianMTModel.from_pretrained(model_name)

        self.device = device if torch.cuda.is_available() and device == "cuda" else "cpu"
        self.model = self.model.to(self.device)
        self.model.eval()

        logger.info(f"[TRANSLATE] Model loaded on {self.device}.")

    def translate(self, text: str) -> str:
        """
        Translate Gujarati text to the target language.
        Splits long text at sentence boundaries to avoid truncation,
        translates each chunk, and rejoins.

        Args:
            text: Gujarati text string.

        Returns:
            Translated text string.
        """
        if not text or not text.strip():
            return ""

        text = text.strip()

        # Split into sentences at Gujarati/common punctuation boundaries
        sentences = _split_sentences(text)

        translated_parts = []
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue

            translated = self._translate_chunk(sentence)
            translated_parts.append(translated)

        # Rejoin with spaces
        return " ".join(translated_parts).strip()

    def _translate_chunk(self, text: str) -> str:
        """Translate a single chunk of text."""
        with torch.no_grad():
            inputs = self.tokenizer(
                text,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            ).to(self.device)

            translated_ids = self.model.generate(
                **inputs,
                max_length=512,
                num_beams=4,
            )

            result = self.tokenizer.decode(
                translated_ids[0],
                skip_special_tokens=True,
            )

        return result.strip()

    def translate_segments(self, segments: List[Dict]) -> List[Dict]:
        """
        Translate a list of segment dicts. Adds 'translated_text' key to each.

        Args:
            segments: List of dicts, each with at least a 'text' key.

        Returns:
            Same list with 'translated_text' added to each segment.
        """
        total = len(segments)
        lang_label = "Hindi" if self.target_language == "hi" else "English"

        logger.info(f"\n[TRANSLATE] Translating {total} segments to {lang_label}...")

        for i, seg in enumerate(segments, 1):
            source_text = seg.get("text", "")
            translated = self.translate(source_text)
            seg["translated_text"] = translated

            if i <= 5 or i % 20 == 0:
                logger.info(
                    f"  [{i}/{total}] {source_text[:40]}... → {translated[:40]}..."
                )

        logger.info(f"[TRANSLATE] Done. {total} segments translated.\n")
        return segments


def _split_sentences(text: str) -> List[str]:
    """
    Split text into sentences at Gujarati and common punctuation boundaries.
    Handles: . ! ? | । (Devanagari danda)
    """
    # Split at sentence-ending punctuation, keeping the delimiter
    parts = re.split(r'(?<=[.!?।|])\s*', text)
    
    # If no splits happened (no punctuation), return as single chunk
    if len(parts) <= 1:
        return [text]

    return [p for p in parts if p.strip()]
