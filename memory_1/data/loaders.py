"""Data loaders using config paths."""

import json
from pathlib import Path

from memory_1.config import (
    MAX_SEQUENCE_LENGTH,
    TEXT_TO_TOKEN_FACTOR,
    get_qa_pairs_path,
    get_scraped_docs_path,
)


def load_scrapped_data_pretraining(
    scraped_docs_path: Path | None = None,
    max_sequence_length: int | None = None,
    text_to_token_factor: int | None = None,
) -> list[str]:
    """Load scraped Kaggle docs and chunk for pretraining.

    Chunks each document into sequences of max_sequence_length * text_to_token_factor chars.
    """
    path = scraped_docs_path or get_scraped_docs_path()
    max_seq = max_sequence_length or MAX_SEQUENCE_LENGTH
    factor = text_to_token_factor or TEXT_TO_TOKEN_FACTOR

    with open(path, encoding="utf-8") as f:
        kaggle_data = json.load(f)

    data = []
    for i, wp in enumerate(kaggle_data):
        if wp.get("text"):
            chunk_size = max_seq * factor
            for j in range(0, len(wp["text"]), chunk_size):
                data.append(wp["text"][j : j + chunk_size])

    print(f"There are {len(data)} sequences of max_sequence_length tokens in the kaggle data")
    return data


def load_qa_pairs(qa_pairs_path: Path | None = None) -> list[dict]:
    """Load QA pairs from JSON file."""
    path = qa_pairs_path or get_qa_pairs_path()
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_kaggle_data(scraped_docs_path: Path | None = None) -> list[str]:
    """Load full text from each scraped Kaggle doc page."""
    path = scraped_docs_path or get_scraped_docs_path()
    with open(path, encoding="utf-8") as f:
        kaggle_data = json.load(f)

    data = []
    for wp in kaggle_data:
        if wp.get("text"):
            data.append(wp["text"])
    return data
