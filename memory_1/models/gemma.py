"""Gemma model setup, LoRA fine-tuning. Supports Gemma 2 (keras_nlp) and Gemma 3 (keras_hub)."""

import os

import keras

from memory_1.config import (
    GEMMA_3_PRESETS,
    GEMMA_PRESET,
    LORA_RANK,
    MAX_SEQUENCE_LENGTH,
)


def _setup_env():
    if "KERAS_BACKEND" not in os.environ:
        os.environ["KERAS_BACKEND"] = "torch"
    if "XLA_PYTHON_CLIENT_MEM_FRACTION" not in os.environ:
        os.environ["XLA_PYTHON_CLIENT_MEM_FRACTION"] = "1.00"


def _is_gemma3_preset(preset: str) -> bool:
    """True if preset is a Gemma 3 model (uses keras_hub)."""
    return preset.strip() in GEMMA_3_PRESETS


def load_gemma(
    preset: str | None = None,
    max_sequence_length: int | None = None,
    lora_rank: int | None = None,
):
    """Load Gemma model with LoRA enabled. Uses keras_nlp for Gemma 2, keras_hub for Gemma 3."""
    _setup_env()
    preset = preset or GEMMA_PRESET
    max_seq = max_sequence_length or MAX_SEQUENCE_LENGTH
    rank = lora_rank or LORA_RANK

    if _is_gemma3_preset(preset):
        import keras_hub
        gemma_lm = keras_hub.models.Gemma3CausalLM.from_preset(preset)
        gemma_lm.backbone.enable_lora(rank=rank)
        if hasattr(gemma_lm, "preprocessor") and gemma_lm.preprocessor is not None:
            if hasattr(gemma_lm.preprocessor, "sequence_length"):
                gemma_lm.preprocessor.sequence_length = max_seq
    else:
        import keras_nlp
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
