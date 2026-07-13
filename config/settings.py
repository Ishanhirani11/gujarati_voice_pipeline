from dataclasses import dataclass
from dotenv import load_dotenv
import os

load_dotenv()

@dataclass
class PipelineConfig:
    raw_audio_dir: str = "data/raw_audio"
    manual_audio_dir: str = "data/manual_audio"
    separated_dir: str = "data/separated"
    segments_dir: str = "data/segments"
    filtered_dir: str = "data/filtered"
    reference_dir: str = "data/reference"
    fine_tuned_model_dir: str = "fine_tuned_model"
    outputs_dir: str = "outputs"
    speaker_threshold: float = 0.75
    min_segment_sec: float = 2.0
    max_segment_sec: float = 10.0
    sample_rate: int = 22050
    whisper_model: str = "large-v3"
    asr_language: str = "gu"
    batch_size: int = 2
    epochs: int = 100
    learning_rate: float = 5e-6
    device: str = "cuda"

config = PipelineConfig()
