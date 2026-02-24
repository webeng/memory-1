"""Configuration with Kaggle environment detection."""

import os
from pathlib import Path

# Default constants
MAX_SEQUENCE_LENGTH = 128
TEXT_TO_TOKEN_FACTOR = 4
GEMMA_PRESET = "gemma_instruct_2b_en"
LORA_RANK = 4
SCRAPED_DOCS_FILENAME = "spider_name_www.kaggle.com_1709943915_1.json"
QA_PAIRS_FILENAME = "kaggle_qa_pairs.json"

# Memory-settling experiment (Pandi user memories)
MEMORY_LOGS_FILENAME = "memory_logs.jsonl"
EVAL_QA_FILENAME = "eval_qa.json"
CONTROL_QA_FILENAME = "control_qa.json"

# Kaggle standard dataset slugs (used when auto-detecting)
KAGGLE_SCRAPED_DOCS_SLUG = "kaggledocs"
KAGGLE_QA_PAIRS_SLUG = "kaggle-ka-pairs"
KAGGLE_GEMMA_SLUG = "gemma"


def _is_kaggle_env() -> bool:
    """Detect if running in Kaggle notebook environment."""
    return Path("/kaggle/input").exists()


def _get_data_dir() -> Path:
    """Get data directory (Kaggle or local)."""
    # Explicit DATA_DIR (e.g. from notebook) always wins
    env_data_dir = os.environ.get("DATA_DIR")
    if env_data_dir:
        return Path(env_data_dir).resolve()
    if _is_kaggle_env():
        # Newer Kaggle mounts datasets at /kaggle/input/datasets/<user>/<slug>
        datasets_dir = Path("/kaggle/input/datasets")
        if datasets_dir.exists():
            return datasets_dir
        return Path("/kaggle/input")
    return Path("data").resolve()


def _get_output_dir() -> Path:
    """Get output directory (Kaggle or local)."""
    if _is_kaggle_env():
        return Path("/kaggle/working")
    return Path(os.environ.get("OUTPUT_DIR", "output")).resolve()


def _find_path(base: Path, *candidates: str) -> Path | None:
    """Return first existing path among candidates under base."""
    for c in candidates:
        p = base / c
        if p.exists():
            return p
    return None


def get_scraped_docs_path() -> Path:
    """Path to scraped Kaggle docs JSON."""
    data_dir = _get_data_dir()
    if _is_kaggle_env():
        # Search known slugs and then all subdirs (recursively up to 3 levels)
        for slug in (KAGGLE_SCRAPED_DOCS_SLUG, "kaggledocs"):
            for base in data_dir.glob(f"**/{slug}"):
                if base.is_dir():
                    found = _find_path(base, SCRAPED_DOCS_FILENAME)
                    if found:
                        return found
        # Fallback: search all dirs under data_dir
        for path in data_dir.rglob(SCRAPED_DOCS_FILENAME):
            return path
    # Local: DATA_DIR / SCRAPED_DOCS_FILENAME or explicit path
    explicit = os.environ.get("SCRAPED_DOCS_PATH")
    if explicit:
        return Path(explicit).resolve()
    return (data_dir / SCRAPED_DOCS_FILENAME).resolve()


def get_qa_pairs_path() -> Path:
    """Path to QA pairs JSON."""
    data_dir = _get_data_dir()
    if _is_kaggle_env():
        for slug in (KAGGLE_QA_PAIRS_SLUG, "kaggle-ka-pairs"):
            for base in data_dir.glob(f"**/{slug}"):
                if base.is_dir():
                    found = _find_path(base, QA_PAIRS_FILENAME)
                    if found:
                        return found
        # Fallback: search all dirs under data_dir
        for path in data_dir.rglob(QA_PAIRS_FILENAME):
            return path
    explicit = os.environ.get("QA_PAIRS_PATH")
    if explicit:
        return Path(explicit).resolve()
    return (data_dir / QA_PAIRS_FILENAME).resolve()


def get_memory_logs_path() -> Path:
    """Path to memory logs JSONL (training data for memory experiment)."""
    data_dir = _get_data_dir()
    explicit = os.environ.get("MEMORY_LOGS_PATH")
    if explicit:
        return Path(explicit).resolve()
    return (data_dir / MEMORY_LOGS_FILENAME).resolve()


def get_eval_qa_path() -> Path:
    """Path to eval QA JSON (recall benchmark, not for training)."""
    data_dir = _get_data_dir()
    explicit = os.environ.get("EVAL_QA_PATH")
    if explicit:
        return Path(explicit).resolve()
    return (data_dir / EVAL_QA_FILENAME).resolve()


def get_control_qa_path() -> Path:
    """Path to control QA JSON (general knowledge, for forgetting index)."""
    data_dir = _get_data_dir()
    explicit = os.environ.get("CONTROL_QA_PATH")
    if explicit:
        return Path(explicit).resolve()
    return (data_dir / CONTROL_QA_FILENAME).resolve()


# Export paths and flags (evaluated at import)
DATA_DIR = _get_data_dir()
OUTPUT_DIR = _get_output_dir()
IS_KAGGLE = _is_kaggle_env()
