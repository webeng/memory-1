"""Loaders for Pandi memory experiment: memory logs (training) and eval/control QA."""

import json
from pathlib import Path

from memory_1.config import (
    get_control_qa_path,
    get_eval_qa_path,
    get_memory_logs_path,
)


def load_memory_logs(memory_logs_path: Path | None = None) -> list[str]:
    """Load memory logs JSONL and return list of training strings for fit_gemma.

    Each line is JSON with keys user_id, memory_id, training_text.
    Returns only the training_text strings.
    """
    path = memory_logs_path or get_memory_logs_path()
    if not path.exists():
        return []
    training_texts = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            text = obj.get("training_text")
            if text:
                training_texts.append(text)
    return training_texts


def load_eval_qa(eval_qa_path: Path | None = None) -> list[dict]:
    """Load eval QA JSON (recall benchmark). Same shape as load_qa_pairs: [{question, answers}, ...]."""
    path = eval_qa_path or get_eval_qa_path()
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        return []
    # Normalise: ensure each item has "question" and "answers" (list)
    out = []
    for item in data:
        q = item.get("question")
        a = item.get("answers")
        if q is not None:
            if a is None:
                a = []
            elif isinstance(a, str):
                a = [a]
            elif not isinstance(a, list):
                a = [a]
            out.append({"question": q, "answers": a})
    return out


def load_control_qa(control_qa_path: Path | None = None) -> list[dict]:
    """Load control QA JSON (general knowledge). Same shape as load_qa_pairs: [{question, answers}, ...]."""
    path = control_qa_path or get_control_qa_path()
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        return []
    out = []
    for item in data:
        q = item.get("question")
        a = item.get("answers")
        if q is not None:
            if a is None:
                a = []
            elif isinstance(a, str):
                a = [a]
            elif not isinstance(a, list):
                a = [a]
            out.append({"question": q, "answers": a})
    return out
