"""Dataset utilities: QA pairs to instructions format."""

from memory_1.data.loaders import load_qa_pairs


def load_qa_pairs_and_make_instructions(qa_pairs: list[dict] | None = None) -> list[str]:
    """Convert QA pairs to instruction/response format.

    Each item: "Instruction:\\n{question}\\n\\nResponse:\\n{answer}"
    """
    kaggle_qa_pairs = qa_pairs or load_qa_pairs()

    data = []
    for qa in kaggle_qa_pairs:
        if "question" in qa and "answers" in qa:
            for answer in qa["answers"]:
                data.append(f"Instruction:\n{qa['question']}\n\nResponse:\n{answer}")
        else:
            print(qa)
            print("-----------------------------------------------------------------------------------------------------------------------")

    print(f"There are {len(data)} qa pairs")
    return data
