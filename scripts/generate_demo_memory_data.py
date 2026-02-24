#!/usr/bin/env python3
"""
Generate synthetic memory_logs.jsonl and eval_qa.json for the memory-settling experiment.

Use this when you don't have DB access (e.g. to build a Kaggle dataset or test locally).
Same format as askpandi export_memory_experiment_data.py output.

Usage:
  cd memory-1 && python scripts/generate_demo_memory_data.py
  python scripts/generate_demo_memory_data.py --output-dir ./data --num-memories 20
"""
import argparse
import json
import sys
from pathlib import Path

# Allow running from project root or memory-1
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

# Demo memories: user-like activities (quiz, interests, etc.)
DEMO_MEMORIES = [
    {
        "user_id": 1,
        "display_name": "Juan",
        "content": "Juan played an AI quiz for 15 minutes and scored 9/10.",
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
        "content": "Maria spent 20 minutes on a climate change quiz and scored 8/10.",
        "key_facts": ["climate change", "20 minutes", "8 out of 10"],
    },
    {
        "user_id": 2,
        "display_name": "Maria",
        "content": "Maria asked about best practices for remote team stand-ups and liked the answer.",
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


def _qa_pairs(display_name: str, memory_id: int, content: str, key_facts: list | None):
    pairs = [
        {
            "question": f"What do we know about {display_name} from their recent activity?",
            "answers": [content],
            "memory_id": memory_id,
        }
    ]
    for fact in (key_facts or []):
        if isinstance(fact, str) and fact.strip():
            pairs.append({
                "question": f"Name one specific fact about {display_name}.",
                "answers": [fact.strip()],
                "memory_id": memory_id,
            })
    return pairs


def generate(output_dir: Path, num_memories: int) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Cycle through demo memories to reach num_memories
    memories = []
    for i in range(num_memories):
        m = DEMO_MEMORIES[i % len(DEMO_MEMORIES)].copy()
        m["memory_id"] = i + 1
        memories.append(m)

    all_qa = []
    with open(output_dir / "memory_logs.jsonl", "w", encoding="utf-8") as f_logs:
        for m in memories:
            training_text = _training_text(
                m["display_name"], m["content"], m.get("key_facts")
            )
            f_logs.write(json.dumps({
                "user_id": m["user_id"],
                "memory_id": m["memory_id"],
                "training_text": training_text,
            }, ensure_ascii=False) + "\n")
            for qa in _qa_pairs(
                m["display_name"], m["memory_id"], m["content"], m.get("key_facts")
            ):
                all_qa.append(qa)

    with open(output_dir / "eval_qa.json", "w", encoding="utf-8") as f_qa:
        json.dump(all_qa, f_qa, indent=2, ensure_ascii=False)

    print(f"Wrote {len(memories)} memory logs to {output_dir / 'memory_logs.jsonl'}")
    print(f"Wrote {len(all_qa)} eval QA pairs to {output_dir / 'eval_qa.json'}")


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
        default=10,
        help="Number of memory log entries (default: 10)",
    )
    args = p.parse_args()
    generate(args.output_dir, args.num_memories)


if __name__ == "__main__":
    main()
