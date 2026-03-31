#!/usr/bin/env python3
"""
Generate synthetic memory_logs.jsonl and eval_qa.json for the memory-settling experiment.

Use this when you don't have DB access (e.g. to build a Kaggle dataset or test locally).
Same format as askpandi export_memory_experiment_data.py output.
Eval QA uses short answers (max 4 words) unique per memory for easier exact/contains evaluation.

Usage:
  cd memory-1 && python scripts/generate_demo_memory_data.py
  python scripts/generate_demo_memory_data.py --output-dir ./data --num-memories 50
"""
import argparse
import json
import sys
from pathlib import Path

MAX_ANSWER_WORDS = 4

# Allow running from project root or memory-1
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

# Demo memories: user-like activities (quiz, interests, etc.)
# Key facts MUST appear verbatim in content for fill-in-the-blank QA generation.
DEMO_MEMORIES = [
    {
        "user_id": 1,
        "display_name": "Juan",
        "content": "Juan played an Artificial Intelligence quiz for 15 minutes and scored 9 out of 10.",
        "key_facts": ["Artificial Intelligence", "15 minutes", "9 out of 10"],
    },
    {
        "user_id": 1,
        "display_name": "Juan",
        "content": "Juan is interested in electric vehicles and compared LFP vs NMC batteries for cold-weather range.",
        "key_facts": ["electric vehicles", "LFP vs NMC batteries", "cold-weather range"],
    },
    {
        "user_id": 1,
        "display_name": "Juan",
        "content": "Juan bookmarked an article about Python async programming and shared it with a colleague.",
        "key_facts": ["Python", "async programming", "bookmarked", "shared"],
    },
    {
        "user_id": 2,
        "display_name": "Maria",
        "content": "Maria spent 20 minutes on a climate change quiz and scored 8 out of 10.",
        "key_facts": ["climate change", "20 minutes", "8 out of 10"],
    },
    {
        "user_id": 2,
        "display_name": "Maria",
        "content": "Maria asked about remote work best practices for team stand-ups and liked the answer.",
        "key_facts": ["remote work", "stand-ups", "liked the answer"],
    },
]


def _training_text(display_name: str, content: str, key_facts: list | None) -> str:
    memory_part = f"{display_name}. {content}"
    if key_facts:
        facts_str = "; ".join(k for k in key_facts if isinstance(k, str))[:500]
        if facts_str:
            memory_part += f" Key facts: {facts_str}."
    return f"Instruction: Store the following user memory.\nMemory: {memory_part}"


def _first_n_words(text: str, n: int) -> str:
    words = text.strip().split()
    return " ".join(words[:n]) if words else ""


def _short_answers(content: str, key_facts: list | None) -> list[str]:
    """Short answers (max MAX_ANSWER_WORDS words); prefer key_facts, else first n words of content."""
    seen = set()
    out = []

    def add(s: str) -> None:
        s = _first_n_words(s, MAX_ANSWER_WORDS)
        if s and s not in seen:
            seen.add(s)
            out.append(s)

    for fact in (key_facts or []):
        if isinstance(fact, str) and fact.strip():
            add(fact.strip())
    if not out and content:
        add(content)
    return out


def _question_hint(content: str, key_facts: list[str], answer: str) -> str:
    """Pick a short context hint that is not the target answer."""
    answer_norm = answer.strip().lower()
    for fact in key_facts:
        if not isinstance(fact, str):
            continue
        short = _first_n_words(fact.strip(), MAX_ANSWER_WORDS)
        if short and short.lower() != answer_norm:
            return short

    content_words = _first_n_words(content, MAX_ANSWER_WORDS)
    if content_words and content_words.lower() != answer_norm:
        return content_words
    return "their recent activity"


def _make_simple_question(display_name: str, hint: str, answer: str) -> str:
    """Create a simple question that does not reveal the target answer."""
    question = f"What specific detail is remembered about {display_name} related to {hint}?"
    if answer.strip().lower() in question.lower():
        return f"What specific detail is remembered about {display_name} from this memory context?"
    return question


def _build_eval_qa(memory_info_list: list[dict]) -> list[dict]:
    """Build eval QA with simple unique questions.

    Two types:
    - single: answer found in exactly one memory
    - multi: same answer found across multiple memories
    Each question is unique; memory_id is always a list.
    """
    # Map: (display_name, answer) -> {memory_ids, hint}
    answer_info: dict[tuple[str, str], dict] = {}

    for mi in memory_info_list:
        for ans in mi["short_answers"]:
            key = (mi["display_name"], ans)
            if key not in answer_info:
                hint = _question_hint(mi["content"], mi["key_facts"], ans)
                answer_info[key] = {
                    "memory_ids": [],
                    "hint": hint,
                }
            answer_info[key]["memory_ids"].append(mi["memory_id"])

    qa_pairs: list[dict] = []
    seen_questions: set[str] = set()

    for (display_name, answer), info in answer_info.items():
        question = _make_simple_question(display_name, info["hint"], answer)

        # Ensure question uniqueness (collision unlikely but handle it)
        base_question = question
        suffix = 2
        while question in seen_questions:
            question = f"{base_question} (variant {suffix})"
            suffix += 1
        seen_questions.add(question)

        unique_ids = sorted(set(info["memory_ids"]))
        qa_type = "single" if len(unique_ids) == 1 else "multi"

        qa_pairs.append({
            "question": question,
            "answers": [answer],
            "memory_id": unique_ids,
            "type": qa_type,
        })

    return qa_pairs


def generate(output_dir: Path, num_memories: int) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Cycle through demo memories to reach num_memories
    memories = []
    for i in range(num_memories):
        m = DEMO_MEMORIES[i % len(DEMO_MEMORIES)].copy()
        m["memory_id"] = i + 1
        memories.append(m)

    # Build memory info with short answers
    memory_info: list[dict] = []
    for m in memories:
        short = _short_answers(m["content"], m.get("key_facts"))
        memory_info.append({
            "user_id": m["user_id"],
            "display_name": m["display_name"],
            "content": m["content"],
            "key_facts": m.get("key_facts") or [],
            "memory_id": m["memory_id"],
            "short_answers": short,
        })

    # Build unique QA pairs (single-memory and multi-memory)
    all_qa = _build_eval_qa(memory_info)

    with open(output_dir / "memory_logs.jsonl", "w", encoding="utf-8") as f_logs:
        for mi in memory_info:
            training_text = _training_text(
                mi["display_name"], mi["content"], mi["key_facts"]
            )
            f_logs.write(json.dumps({
                "user_id": mi["user_id"],
                "memory_id": mi["memory_id"],
                "training_text": training_text,
            }, ensure_ascii=False) + "\n")

    with open(output_dir / "eval_qa.json", "w", encoding="utf-8") as f_qa:
        json.dump(all_qa, f_qa, indent=2, ensure_ascii=False)

    print(f"Wrote {len(memories)} memory logs to {output_dir / 'memory_logs.jsonl'}")
    n_single = sum(1 for q in all_qa if q["type"] == "single")
    n_multi = sum(1 for q in all_qa if q["type"] == "multi")
    print(f"Wrote {len(all_qa)} eval QA pairs ({n_single} single-memory, {n_multi} multi-memory, max {MAX_ANSWER_WORDS} words) to {output_dir / 'eval_qa.json'}")


def main():
    p = argparse.ArgumentParser(description="Generate demo memory experiment data")
    p.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_DIR / "data",
        help="Output directory (default: memory-1/data)",
    )
    p.add_argument(
        "--num-memories",
        type=int,
        default=50,
        help="Number of memory log entries (default: 50)",
    )
    args = p.parse_args()
    generate(args.output_dir, args.num_memories)


if __name__ == "__main__":
    main()
