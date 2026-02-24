"""Inference and ColBERT similarity evaluation."""

import json
from pathlib import Path

from memory_1.config import OUTPUT_DIR
from memory_1.data.loaders import load_kaggle_data, load_qa_pairs
from memory_1.retrieval.embeddings import get_bert_embeddings
from memory_1.retrieval.colbert import colbert_reranker
from memory_1.retrieval.retriever import retriever


INVALID_ANSWER_CUES = ["the passage does not", "i cannot", "context does not", "cannot be"]


def inference(
    method: str,
    experiment_id: int = 0,
    gemma_lm=None,
    retriever_similarity_algorithm: str = "colbert_reranker",
    max_samples: int = 10,
) -> list[dict]:
    """Run inference: raw or RAG-then-raw.

    method: 'raw' | 'rag_then_raw'
    Returns list of {question, ground_truths, predicted_answer}
    """
    evaluation_data = load_qa_pairs()
    evaluation_data = [s for s in evaluation_data if "question" in s and "answers" in s]
    evaluation_data = evaluation_data[:max_samples]

    if not gemma_lm:
        import keras_nlp
        gemma_lm = keras_nlp.models.GemmaCausalLM.from_preset("gemma_instruct_2b_en")
        output_dir = OUTPUT_DIR
        checkpoint = Path(output_dir) / "version_finetuned.keras"
        if checkpoint.exists():
            gemma_lm.load(str(checkpoint))

    kaggle_data = load_kaggle_data()
    predictions = []

    for eval_sample in evaluation_data:
        x_instruction_rag = None
        if method == "rag_then_raw":
            passages = retriever(
                [eval_sample["question"]],
                kaggle_data,
                similarity_algorithm=retriever_similarity_algorithm,
                num_passages=5,
                debug=False,
            )
            retrieved_str = "\n".join(f"{k+1}. {rp}" for k, rp in enumerate(passages))
            x_instruction_rag = (
                f"Based on the following passages:\n{retrieved_str}\n\n"
                f"Answer this question: '{eval_sample['question']}'\n\n"
                "- Be concise with the answer\n"
                "- If the answer is not in the passages, use your internal knowledge."
            )

        x_instruction_raw = f"'{eval_sample['question']}' - Be concise with the answer. Ideally one sentence."
        x_instruction = x_instruction_rag if method == "rag_then_raw" else x_instruction_raw

        prompt = f"Instruction:\n{x_instruction}\n\nResponse:\n"
        gemma_response = gemma_lm.generate(prompt, max_length=1024)

        if "Response:" not in gemma_response:
            print("Gemma model failed to provide an answer formatted as 'Response:'. Skipping.")
            continue

        y_predicted = gemma_response.split("Response:")[-1].strip()

        if method == "rag_then_raw":
            invalid = any(cue in y_predicted.lower() for cue in INVALID_ANSWER_CUES)
            if invalid:
                prompt_raw = f"Instruction:\n{x_instruction_raw}\n\nResponse:\n"
                gemma_response = gemma_lm.generate(prompt_raw, max_length=1024)
                if "Response:" in gemma_response:
                    y_predicted = gemma_response.split("Response:")[-1].strip()

        pred = {
            "question": eval_sample["question"],
            "ground_truths": list(eval_sample["answers"]),
            "predicted_answer": y_predicted,
        }
        predictions.append(pred)

    output_path = Path(OUTPUT_DIR) / f"evaluations_exp_{experiment_id}.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(predictions, f, indent=2)

    return predictions


def evaluation_similarity(
    predictions: list[dict] | None = None,
    experiment_id: int = 0,
    sim_algo: str = "colbert_reranker",
) -> list[dict]:
    """Score predictions using ColBERT similarity between predicted and ground-truth answers."""
    if not predictions:
        path = Path(OUTPUT_DIR) / f"evaluations_exp_{experiment_id}.json"
        with open(path) as f:
            predictions = json.load(f)

    aggregated = 0.0
    for pred in predictions:
        gt_embs = [get_bert_embeddings(a) for a in pred["ground_truths"]]
        pred_emb = get_bert_embeddings(pred["predicted_answer"])
        gt_lists = [
            [e[k].cpu().numpy() if hasattr(e[k], "cpu") else e[k] for k in range(e.shape[0])]
            for e in gt_embs
        ]
        pred_list = [
            pred_emb[k].cpu().numpy() if hasattr(pred_emb[k], "cpu") else pred_emb[k]
            for k in range(pred_emb.shape[0])
        ]
        sims = colbert_reranker(gt_lists, [pred_list])
        scores = [s[2] for s in sims if s[1] == 0]
        score = sum(scores) / len(scores) if scores else 0.0
        pred["colbert_similarity"] = score
        aggregated += score

    print(f"Aggregated Similarity: {aggregated}")

    path = Path(OUTPUT_DIR) / f"evaluations_exp_{experiment_id}.json"
    with open(path, "w") as f:
        json.dump(predictions, f, indent=2)

    return predictions
