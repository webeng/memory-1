"""Gemma model setup, LoRA fine-tuning."""

import os

import keras
import keras_nlp

from memory_1.config import (
    GEMMA_PRESET,
    LORA_RANK,
    MAX_SEQUENCE_LENGTH,
)


def _setup_env():
    if "KERAS_BACKEND" not in os.environ:
        os.environ["KERAS_BACKEND"] = "torch"
    if "XLA_PYTHON_CLIENT_MEM_FRACTION" not in os.environ:
        os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "1.00"


def load_gemma(
    preset: str | None = None,
    max_sequence_length: int | None = None,
    lora_rank: int | None = None,
):
    """Load Gemma model with LoRA enabled."""
    _setup_env()
    preset = preset or GEMMA_PRESET
    max_seq = max_sequence_length or MAX_SEQUENCE_LENGTH
    rank = lora_rank or LORA_RANK

    gemma_lm = keras_nlp.models.GemmaCausalLM.from_preset(preset)
    gemma_lm.backbone.enable_lora(rank=rank)
    gemma_lm.preprocessor.sequence_length = max_seq
    return gemma_lm


def build_and_compile_gemma(
    preset: str | None = None,
    max_sequence_length: int | None = None,
    lora_rank: int | None = None,
):
    """Load, configure, and compile Gemma with AdamW."""
    gemma_lm = load_gemma(preset, max_sequence_length, lora_rank)
    max_seq = max_sequence_length or MAX_SEQUENCE_LENGTH

    optimizer = keras.optimizers.AdamW(
        learning_rate=5e-6,
        weight_decay=0.01,
    )
    optimizer.exclude_from_weight_decay(var_names=["bias", "scale"])

    gemma_lm.compile(
        loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
        optimizer=optimizer,
        weighted_metrics=[keras.metrics.SparseCategoricalAccuracy()],
    )
    return gemma_lm


def fit_gemma(
    gemma_lm,
    data: list[str],
    epochs: int = 1,
    batch_size: int = 2,
):
    """Fine-tune Gemma on instruction data."""
    return gemma_lm.fit(data, epochs=epochs, batch_size=batch_size)
