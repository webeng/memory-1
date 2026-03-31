"""Inference and ColBERT similarity evaluation."""

import json
from pathlib import Path
from typing import Any

from memory_1.config import GEMMA_3_PRESETS, GEMMA_PRESET, OUTPUT_DIR
from memory_1.data.loaders import load_kaggle_data, load_qa_pairs
from memory_1.retrieval.embeddings import get_bert_embeddings
from memory_1.retrieval.colbert import colbert_reranker
from memory_1.retrieval.retriever import retriever


INVALID_ANSWER_CUES = ["the passage does not", "i cannot", "context does not", "cannot be"]


def _is_gemma3_preset(preset: str) -> bool:
    """True if preset is a Gemma 3 model (uses keras_hub)."""
    return preset.strip() in GEMMA_3_PRESETS


def _load_gemma(
    base_only: bool = False,
    checkpoint_path: Path | str | None = None,
    *,
    preset: str | None = None,
    dtype: str = "bfloat16",
    enable_lora: bool = True,
    lora_rank: int = 4,
) -> Any:
    """Load Gemma: base preset, optionally load fine-tuned checkpoint.

    Uses config.GEMMA_PRESET (or env GEMMA_PRESET). Supports Gemma 2 (keras_nlp)
    and Gemma 3 (keras_hub, e.g. gemma3_instruct_4b_text). Uses bfloat16 by default.
    """
    import os
    os.environ["KERAS_BACKEND"] = "torch"
    os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "1.00")
    preset = preset or GEMMA_PRESET

    if _is_gemma3_preset(preset):
        import keras_hub
        gemma_lm = keras_hub.models.Gemma3CausalLM.from_preset(preset, dtype=dtype)
        if enable_lora:
            gemma_lm.backbone.enable_lora(rank=lora_rank)
    else:
        import keras_nlp
        gemma_lm = keras_nlp.models.GemmaCausalLM.from_preset(preset, dtype=dtype)
        if enable_lora:
            gemma_lm.backbone.enable_lora(rank=lora_rank)

    if not base_only and checkpoint_path:
        path = Path(checkpoint_path)
        if path.exists():
            gemma_lm.load_weights(str(path))
    return gemma_lm


def _trunc(s: str, max_len: int = 60) -> str:
    s = (s or "").strip()
    if len(s) <= max_len:
        return s
    return s[: max_len - 3].rstrip() + "..."


def run_qa_inference(
    qa_data: list[dict],
    gemma_lm: Any = None,
    checkpoint_path: Path | str | None = None,
    max_samples: int | None = None,
    *,
    verbose: bool = True,
) -> list[dict]:
    """Run Gemma on QA pairs (no RAG). For memory recall and control set evaluation.

    qa_data: list of {question, answers: list[str]}.
    gemma_lm: optional pre-loaded model; if None, loads base or checkpoint_path.
    checkpoint_path: if set and gemma_lm is None, load this checkpoint after base.
    max_samples: cap number of samples (None = all).
    verbose: if True, log one line per sample (question, prediction, refs, exact/contains).

    Returns list of {question, ground_truths, predicted_answer}.
    """
    from memory_1.evaluation.metrics import contains_match, exact_match

    data = [s for s in qa_data if "question" in s and "answers" in s]
    if max_samples is not None:
        data = data[:max_samples]
    if not data:
        return []

    if gemma_lm is None:
        gemma_lm = _load_gemma(base_only=(checkpoint_path is None), checkpoint_path=checkpoint_path)

    n = len(data)
    predictions = []
    for i, eval_sample in enumerate(data):
        x_instruction = (
            f"'{eval_sample['question']}' - Be concise with the answer. Ideally one sentence."
        )
        prompt = f"Instruction:\n{x_instruction}\n\nResponse:\n"
        gemma_response = gemma_lm.generate(prompt, max_length=1024)

        if "Response:" not in gemma_response:
            if verbose:
                print(f"  [{i+1}/{n}] (no Response in output) Q: {_trunc(eval_sample['question'])}")
            continue
        y_predicted = gemma_response.split("Response:")[-1].strip()

        refs = list(eval_sample["answers"])
        pred_dict = {
            "question": eval_sample["question"],
            "ground_truths": refs,
            "predicted_answer": y_predicted,
        }
        predictions.append(pred_dict)

        if verbose:
            em = exact_match(y_predicted, refs)
            cont = contains_match(y_predicted, refs)
            ref_str = ", ".join(refs[:3]) if refs else "—"
            if len(refs) > 3:
                ref_str += "..."
            q_short = _trunc(eval_sample["question"], 50)
            pred_short = _trunc(y_predicted, 50)
            ref_short = _trunc(ref_str, 35)
            print(f"  [{i+1}/{n}] Q: {q_short}")
            print(f"         → Pred: {pred_short}")
            print(f"         Refs: {ref_short}  |  exact={'Y' if em else 'N'}  contains={'Y' if cont else 'N'}")

    if verbose and predictions:
        print(f"  Done: {len(predictions)} predictions.")
    return predictions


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
        gemma_lm = _load_gemma(base_only=False, checkpoint_path=Path(OUTPUT_DIR) / "version_finetuned.keras")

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
