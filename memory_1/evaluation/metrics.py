"""Metrics for QA predictions.

Provided metrics:
- exact_match: normalized prediction equals any ground truth (strict).
- contains_match: any ground truth appears in the prediction (good for single-word
  control answers, e.g. 'Paris' in 'Paris is the capital of France.').
- token_f1: token-overlap F1 (max over ground truths).
- llm_judge_accuracy: when gemma_lm is passed, use Gemma to score correct/incorrect.

Other metrics you could add for evaluation:
- BLEU / chrF: n-gram overlap (e.g. nltk.translate.bleu_score, pycorrector).
- ROUGE-1/2/L: recall-oriented (rouge-score package).
- BERTScore: semantic similarity (bertscore package).
- MoverScore: embedding-based (moverscore package).
"""

import re
from typing import Any


def _normalize(s: str) -> str:
    """Lowercase, strip, collapse whitespace."""
    if not isinstance(s, str):
        s = str(s).strip()
    return re.sub(r"\s+", " ", s.lower().strip())


def _tokenize(s: str) -> list[str]:
    """Simple whitespace tokenization; normalize tokens."""
    return _normalize(s).split()


def _token_f1(pred_tokens: list[str], ref_tokens: list[str]) -> float:
    """Token-level F1: overlap / pred_len (precision), overlap / ref_len (recall)."""
    if not pred_tokens or not ref_tokens:
        return 0.0
    common = sum(1 for t in pred_tokens if t in ref_tokens)
    precision = common / len(pred_tokens) if pred_tokens else 0.0
    recall = common / len(ref_tokens) if ref_tokens else 0.0
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def exact_match(predicted: str, ground_truths: list[str]) -> bool:
    """True if normalized predicted equals any normalized ground truth."""
    p = _normalize(predicted)
    for g in ground_truths:
        if _normalize(g) == p:
            return True
    return False


def contains_match(predicted: str, ground_truths: list[str]) -> bool:
    """True if any ground truth (normalized) appears as a substring of the prediction.

    Good for control QA where answers are single words (e.g. 'Paris') and the model
    replies with a sentence ('Paris is the capital of France.').
    """
    if not predicted or not ground_truths:
        return False
    p = _normalize(predicted)
    for g in ground_truths:
        ref = _normalize(g)
        if ref and ref in p:
            return True
    return False


def token_f1(predicted: str, ground_truths: list[str]) -> float:
    """Max token F1 between predicted and any ground truth."""
    if not ground_truths:
        return 0.0
    pt = _tokenize(predicted)
    best = 0.0
    for g in ground_truths:
        f = _token_f1(pt, _tokenize(g))
        if f > best:
            best = f
    return best


def _gemma_judge_correct(
    gemma_lm: Any,
    question: str,
    response: str,
    ground_truths: list[str],
    *,
    log_prompt_and_output: bool = False,
) -> bool:
    """Use Gemma to decide if the response correctly answers the question. Returns True for Yes.

    Uses the same Instruction/Response format as run_qa_inference so Gemma generates
    only the answer (Yes/No) after "Response:", instead of echoing the prompt.
    """
    gt_str = "; ".join(ground_truths[:3])  # cap to avoid long prompt
    # Minimal prompt: question + expected + predicted, then one clear criterion.
    instruction = (
        "You are evaluating whether a model's answer is correct.\n\n"
        f"Question: {question}\n"
        f"Expected answer(s): {gt_str}\n"
        f"Predicted answer: {response}\n\n"
        "Does the predicted answer contain or state any of the expected answers? Reply with one word: Yes or No."
    )
    # Same format as QA inference: Instruction:\n...\n\nResponse:\n so Gemma generates after Response:
    prompt = f"Instruction:\n{instruction}\n\nResponse:\n"
    out = gemma_lm.generate(prompt, max_length=500)
    if log_prompt_and_output:
        print("  --- judge input ---")
        print(prompt)
        print("  --- judge output ---")
        print(out)
        print("  ---")
    # Take only what the model generated after "Response:" (same as in inference.run_qa_inference)
    if "Response:" in out:
        answer_part = out.split("Response:")[-1].strip()
    else:
        answer_part = out.strip()
    answer_upper = answer_part.upper()
    matches = list(re.finditer(r"\b(YES|NO)\b", answer_upper))
    if matches:
        return matches[-1].group() == "YES"
    return answer_upper.startswith("YES")


def compute_metrics(
    predictions: list[dict],
    *,
    gemma_lm: Any = None,
    use_llm_judge: bool = True,
    verbose: bool = True,
) -> dict[str, float]:
    """Compute metrics over predictions.

    Each prediction: {question, ground_truths: list[str], predicted_answer: str}.

    Metrics:
    - accuracy / exact_match: strict equality (normalized).
    - contains_accuracy: any ground truth appears in prediction (good for single-word refs).
    - token_f1: mean token F1.
    - llm_judge_accuracy: when gemma_lm is provided and use_llm_judge=True, use Gemma as judge.
    verbose: if True, print a short summary of counts and final metrics.
    """
    if not predictions:
        if verbose:
            print("  [metrics] No predictions to evaluate.")
        out = {
            "accuracy": 0.0,
            "exact_match": 0.0,
            "contains_accuracy": 0.0,
            "token_f1": 0.0,
        }
        if gemma_lm and use_llm_judge:
            out["llm_judge_accuracy"] = 0.0
        return out

    n = len(predictions)
    if verbose:
        print(f"  [metrics] Evaluating {n} predictions (exact, contains, token_f1)...")
    em_count = 0
    contains_count = 0
    f1_sum = 0.0
    for p in predictions:
        pred = p.get("predicted_answer") or ""
        refs = p.get("ground_truths") or []
        if exact_match(pred, refs):
            em_count += 1
        if contains_match(pred, refs):
            contains_count += 1
        f1_sum += token_f1(pred, refs)

    out = {
        "accuracy": em_count / n,
        "exact_match": em_count / n,
        "contains_accuracy": contains_count / n,
        "token_f1": f1_sum / n,
    }
    if verbose:
        print(f"  [metrics] exact={em_count}/{n} ({out['accuracy']:.4f})  contains={contains_count}/{n} ({out['contains_accuracy']:.4f})  token_f1={out['token_f1']:.4f}")

    if gemma_lm and use_llm_judge:
        if verbose:
            print(f"  [metrics] Running LLM judge on {n} samples...")
        judge_ok = 0
        for i, p in enumerate(predictions):
            correct = _gemma_judge_correct(
                gemma_lm,
                p.get("question") or "",
                p.get("predicted_answer") or "",
                p.get("ground_truths") or [],
                log_prompt_and_output=verbose,
            )
            if correct:
                judge_ok += 1
            if verbose:
                q_short = (p.get("question") or "")[:45].rstrip()
                if len((p.get("question") or "")) > 45:
                    q_short += "..."
                print(f"  [{i+1}/{n}] LLM judge: {'Yes' if correct else 'No'}  (Q: {q_short})")
        out["llm_judge_accuracy"] = judge_ok / n
        if verbose:
            print(f"  [metrics] LLM judge total: {judge_ok}/{n} ({out['llm_judge_accuracy']:.4f})")

    if verbose:
        print(f"  [metrics] Done: exact={out['accuracy']:.4f}  contains={out['contains_accuracy']:.4f}  token_f1={out['token_f1']:.4f}" + (f"  llm_judge={out.get('llm_judge_accuracy', 0):.4f}" if "llm_judge_accuracy" in out else ""))
    return out
