"""
XTTS-v2 Fine-Tuning Pipeline
Fine-tunes the XTTS-v2 TTS model on a specific speaker's voice.

WHY FINE-TUNING MATTERS:
    Zero-shot voice cloning (giving a 10-sec reference clip) produces an
    APPROXIMATE result — the voice sounds similar but not identical.

    Fine-tuning on 500+ real segments means the model DEEPLY LEARNS this
    specific voice — its tone, rhythm, pitch, pronunciation, breathing
    patterns, and speaking style.

    After fine-tuning, the model does NOT need a reference clip anymore.
    It already knows this person's voice completely. The result is
    dramatically better than zero-shot cloning.

CHECKPOINT RESUME (CRITICAL FOR KAGGLE):
    Kaggle free GPU sessions can disconnect at any time (usually after
    ~9 hours). Without checkpoint resume, ALL training progress is lost.
    This script:
      - Saves a checkpoint every 500 steps
      - On restart, auto-detects the latest checkpoint and resumes
      - You lose at most 500 steps of training, not everything

PLATFORM: Kaggle T4 GPU, 16GB VRAM, Python 3.10
"""

import os
import sys
import csv
import glob
import shutil
import random
import logging
from typing import Tuple, List, Dict

logger = logging.getLogger(__name__)

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.settings import config


# ================================================================
#  FUNCTION 1: DATASET PREPARATION
# ================================================================

def prepare_dataset(
    filtered_dir: str = None,
    output_dir: str = None,
    train_split: float = 0.95,
) -> Tuple[str, str]:
    """
    Prepare train.csv and eval.csv from filtered audio + transcripts
    for XTTS-v2 fine-tuning.

    Format (pipe-separated, no header):
        wavs/seg_0001.wav|gujarati transcript text|speaker

    Args:
        filtered_dir: Path to data/filtered/ (contains audio/ and transcripts/).
        output_dir: Where to write train.csv, eval.csv, and copy wavs/.
        train_split: Fraction for training (default 0.95 = 95% train, 5% eval).

    Returns:
        Tuple of (train_csv_path, eval_csv_path).

    Raises:
        ValueError: If fewer than 50 valid segments are found.
    """
    if filtered_dir is None:
        filtered_dir = config.filtered_dir
    if output_dir is None:
        output_dir = config.fine_tuned_model_dir

    audio_dir = os.path.join(filtered_dir, "audio")
    transcripts_dir = os.path.join(filtered_dir, "transcripts")
    wavs_dir = os.path.join(output_dir, "wavs")

    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(wavs_dir, exist_ok=True)

    # --- Collect valid pairs (audio + non-empty transcript) ---
    valid_pairs = []
    skipped = 0

    wav_files = sorted([f for f in os.listdir(audio_dir) if f.endswith(".wav")])

    for wav_name in wav_files:
        basename = os.path.splitext(wav_name)[0]
        wav_path = os.path.join(audio_dir, wav_name)
        txt_path = os.path.join(transcripts_dir, f"{basename}.txt")

        # Check transcript exists and is not empty
        if not os.path.exists(txt_path):
            logger.warning(f"  [SKIP] No transcript for: {wav_name}")
            skipped += 1
            continue

        with open(txt_path, "r", encoding="utf-8") as f:
            transcript = f.read().strip()

        if not transcript:
            logger.warning(f"  [SKIP] Empty transcript for: {wav_name}")
            skipped += 1
            continue

        # Copy wav to wavs/ directory (XTTS trainer expects relative paths)
        dest_wav = os.path.join(wavs_dir, wav_name)
        if not os.path.exists(dest_wav):
            shutil.copy2(wav_path, dest_wav)

        valid_pairs.append({
            "wav_relative": f"wavs/{wav_name}",
            "transcript": transcript,
            "speaker": "speaker",
        })

    # --- Minimum segment checks ---
    total_valid = len(valid_pairs)
    logger.info(f"\n[DATASET] Valid audio-transcript pairs: {total_valid}")
    logger.info(f"[DATASET] Skipped (missing/empty transcript): {skipped}")

    if total_valid < 50:
        raise ValueError(
            f"\n{'='*60}\n"
            f"NOT ENOUGH DATA FOR FINE-TUNING\n"
            f"{'='*60}\n"
            f"Found only {total_valid} valid segments. Minimum required: 50.\n"
            f"Recommended: 500+ segments for good voice quality.\n\n"
            f"Go back and process more YouTube videos (Prompts 2-5).\n"
            f"{'='*60}"
        )

    if total_valid < 200:
        logger.warning(
            f"\n⚠️  WARNING: Only {total_valid} segments found.\n"
            f"   Fine-tuning may work but quality will be limited.\n"
            f"   Recommended: 500+ segments for best results.\n"
        )

    # --- Shuffle and split ---
    random.seed(42)
    random.shuffle(valid_pairs)

    split_idx = int(len(valid_pairs) * train_split)
    train_pairs = valid_pairs[:split_idx]
    eval_pairs = valid_pairs[split_idx:]

    # Ensure at least 1 eval sample
    if not eval_pairs and len(train_pairs) > 1:
        eval_pairs = [train_pairs.pop()]

    # --- Write CSVs (pipe-separated, NO header) ---
    train_csv_path = os.path.join(output_dir, "train.csv")
    eval_csv_path = os.path.join(output_dir, "eval.csv")

    _write_csv(train_csv_path, train_pairs)
    _write_csv(eval_csv_path, eval_pairs)

    logger.info(f"\n{'='*60}")
    logger.info(f"DATASET PREPARED")
    logger.info(f"{'='*60}")
    logger.info(f"  Train samples:  {len(train_pairs)}")
    logger.info(f"  Eval samples:   {len(eval_pairs)}")
    logger.info(f"  Train CSV:      {train_csv_path}")
    logger.info(f"  Eval CSV:       {eval_csv_path}")
    logger.info(f"  Wavs directory: {wavs_dir}")
    logger.info(f"{'='*60}\n")

    return train_csv_path, eval_csv_path


def _write_csv(path: str, pairs: List[Dict]):
    """Write pipe-separated CSV with no header."""
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="|")
        for p in pairs:
            writer.writerow([p["wav_relative"], p["transcript"], p["speaker"]])


# ================================================================
#  FUNCTION 2: FINE-TUNING
# ================================================================

def run_fine_tuning(
    train_csv: str = None,
    eval_csv: str = None,
    output_path: str = None,
):
    """
    Fine-tune XTTS-v2 on the prepared dataset.

    T4 GPU settings (16GB VRAM):
        batch_size = 2
        grad_accumulation = 8  (effective batch = 16)
        mixed_precision = True (float16)
        optimizer = AdamW
        learning_rate = 5e-6
        epochs = 100
        save_checkpoint_every = 500 steps
        eval_every = 100 steps

    Auto-resumes from the latest checkpoint if a previous session was interrupted.

    Args:
        train_csv: Path to train.csv. Defaults to fine_tuned_model/train.csv.
        eval_csv: Path to eval.csv. Defaults to fine_tuned_model/eval.csv.
        output_path: Directory to save checkpoints and final model.

    Raises:
        RuntimeError: On persistent CUDA OOM (after retry with batch_size=1).
    """
    import torch
    from trainer import Trainer, TrainerArgs
    from TTS.tts.configs.xtts_config import XttsConfig
    from TTS.tts.models.xtts import XttsArgs, Xtts
    from TTS.config.shared_configs import BaseDatasetConfig
    from TTS.tts.datasets import load_tts_samples

    if output_path is None:
        output_path = config.fine_tuned_model_dir
    if train_csv is None:
        train_csv = os.path.join(output_path, "train.csv")
    if eval_csv is None:
        eval_csv = os.path.join(output_path, "eval.csv")

    os.makedirs(output_path, exist_ok=True)

    # --- Validate inputs ---
    if not os.path.exists(train_csv):
        raise FileNotFoundError(
            f"train.csv not found at {train_csv}. Run prepare_dataset() first."
        )
    if not os.path.exists(eval_csv):
        raise FileNotFoundError(
            f"eval.csv not found at {eval_csv}. Run prepare_dataset() first."
        )

    # --- Try training, fall back to batch_size=1 on OOM ---
    try:
        _execute_training(
            train_csv=train_csv,
            eval_csv=eval_csv,
            output_path=output_path,
            batch_size=config.batch_size,  # 2
        )
    except RuntimeError as e:
        if "out of memory" in str(e).lower() or "CUDA" in str(e):
            logger.warning(
                "\n⚠️  CUDA OOM with batch_size=2. Retrying with batch_size=1...\n"
                "   (grad_accumulation will increase to 16 to keep effective batch=16)\n"
            )
            # Clear GPU memory
            torch.cuda.empty_cache()

            try:
                _execute_training(
                    train_csv=train_csv,
                    eval_csv=eval_csv,
                    output_path=output_path,
                    batch_size=1,
                )
            except RuntimeError as e2:
                if "out of memory" in str(e2).lower() or "CUDA" in str(e2):
                    raise RuntimeError(
                        f"\n{'='*60}\n"
                        f"CUDA OUT OF MEMORY — CANNOT TRAIN\n"
                        f"{'='*60}\n"
                        f"Failed with both batch_size=2 and batch_size=1.\n"
                        f"Possible fixes:\n"
                        f"  1. Restart the Kaggle kernel to free GPU memory\n"
                        f"  2. Make sure no other models are loaded\n"
                        f"  3. Reduce max_segment_sec to create shorter segments\n"
                        f"{'='*60}"
                    ) from e2
                raise
        else:
            raise


def _execute_training(
    train_csv: str,
    eval_csv: str,
    output_path: str,
    batch_size: int,
):
    """
    Internal function that sets up and runs the XTTS-v2 trainer.
    Separated so we can retry with different batch sizes.
    """
    from trainer import Trainer, TrainerArgs
    from TTS.tts.configs.xtts_config import XttsConfig
    from TTS.tts.models.xtts import Xtts
    from TTS.config.shared_configs import BaseDatasetConfig
    from TTS.tts.datasets import load_tts_samples

    # Adjust grad accumulation to keep effective batch = 16
    grad_accumulation = max(1, 16 // batch_size)

    logger.info(f"\n{'='*60}")
    logger.info(f"XTTS-v2 FINE-TUNING")
    logger.info(f"{'='*60}")
    logger.info(f"  batch_size:         {batch_size}")
    logger.info(f"  grad_accumulation:  {grad_accumulation}")
    logger.info(f"  effective_batch:    {batch_size * grad_accumulation}")
    logger.info(f"  learning_rate:      {config.learning_rate}")
    logger.info(f"  epochs:             {config.epochs}")
    logger.info(f"  mixed_precision:    True (float16)")
    logger.info(f"  optimizer:          AdamW")
    logger.info(f"  checkpoint_every:   500 steps")
    logger.info(f"  eval_every:         100 steps")
    logger.info(f"  output:             {output_path}")
    logger.info(f"{'='*60}\n")

    # --- Check for existing checkpoint to resume from ---
    checkpoint_path = _find_latest_checkpoint(output_path)
    if checkpoint_path:
        logger.info(f"[RESUME] Found checkpoint: {checkpoint_path}")
        logger.info(f"[RESUME] Training will resume from this checkpoint.\n")
    else:
        logger.info("[START] No checkpoint found. Starting training from scratch.\n")

    # --- Dataset config ---
    dataset_config = BaseDatasetConfig(
        formatter="ljspeech",
        meta_file_train=os.path.abspath(train_csv),
        meta_file_val=os.path.abspath(eval_csv),
        path=os.path.abspath(output_path),
        language="gu",
    )

    # --- Model config ---
    model_config = XttsConfig(
        batch_size=batch_size,
        eval_batch_size=batch_size,
        num_loader_workers=2,
        num_eval_loader_workers=1,
        run_eval=True,
        test_delay_epochs=0,
        epochs=config.epochs,
        output_path=output_path,
        datasets=[dataset_config],
        lr=config.learning_rate,
        optimizer="AdamW",
        optimizer_wd_only_on_weights=True,
        mixed_precision=True,
        save_step=500,
        save_n_checkpoints=3,
        save_best_after=100,
        eval_split_size=0.05,
        print_step=50,
        log_model_step=100,
    )

    # --- Initialize model ---
    model = Xtts.init_from_config(model_config)
    model.load_checkpoint(model_config, checkpoint_dir=None, eval=False)

    # --- Load datasets ---
    train_samples, eval_samples = load_tts_samples(
        dataset_config,
        eval_split=True,
        eval_split_size=0.05,
    )

    # --- Trainer args ---
    trainer_args = TrainerArgs(
        restore_path=checkpoint_path,
        grad_accum_steps=grad_accumulation,
    )

    # --- Create trainer and start ---
    trainer = Trainer(
        trainer_args,
        model_config,
        output_path=output_path,
        model=model,
        train_samples=train_samples,
        eval_samples=eval_samples,
    )

    logger.info("[TRAIN] Starting fine-tuning... This will take several hours.")
    logger.info("[TRAIN] Checkpoints saved every 500 steps. Safe to disconnect.\n")

    trainer.fit()

    logger.info(f"\n{'='*60}")
    logger.info(f"FINE-TUNING COMPLETE")
    logger.info(f"{'='*60}")
    logger.info(f"  Model saved to: {output_path}")
    logger.info(f"  You can now use this model for voice synthesis in Phase 2.")
    logger.info(f"{'='*60}\n")


def _find_latest_checkpoint(output_path: str) -> str:
    """
    Search for the latest training checkpoint in the output directory.
    Returns the path to the checkpoint file, or None if not found.

    Checkpoints are typically saved as:
        checkpoint_XXXXX.pth or best_model.pth
    """
    if not os.path.exists(output_path):
        return None

    # Search for checkpoint files recursively
    patterns = [
        os.path.join(output_path, "**", "checkpoint_*.pth"),
        os.path.join(output_path, "**", "best_model.pth"),
    ]

    all_checkpoints = []
    for pattern in patterns:
        all_checkpoints.extend(glob.glob(pattern, recursive=True))

    if not all_checkpoints:
        return None

    # Sort by modification time, return newest
    all_checkpoints.sort(key=os.path.getmtime)
    latest = all_checkpoints[-1]

    logger.info(f"[CHECKPOINT] Found {len(all_checkpoints)} checkpoint(s).")
    return latest


# ================================================================
#  MAIN — RUN FROM NOTEBOOK
# ================================================================

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    # Step 1: Prepare the dataset
    logger.info("Step 1: Preparing dataset...")
    train_csv, eval_csv = prepare_dataset()

    # Step 2: Run fine-tuning
    logger.info("Step 2: Starting fine-tuning...")
    run_fine_tuning(train_csv, eval_csv)
