"""Optional LLM judge via Vertex AI Gemini."""

import json
import os
from pathlib import Path
from time import sleep

from memory_1.config import OUTPUT_DIR


def llm_evaluator(
    question: str,
    predicted_answer: str,
    ground_truths: list[str],
    project: str | None = None,
    location: str | None = None,
) -> str:
    """Evaluate predicted answer vs ground truths using Gemini. Returns score 0-10 as string."""
    try:
        import vertexai
        from vertexai.preview.generative_models import GenerativeModel
        import vertexai.preview.generative_models as generative_models
    except ImportError:
        raise ImportError(
            "Vertex AI support requires: pip install google-cloud-aiplatform"
        ) from None

    project = project or os.environ.get("GCP_PROJECT")
    location = location or os.environ.get("GCP_LOCATION", "northamerica-northeast1")
    if not project:
        raise ValueError("Set GCP_PROJECT env or pass project=...")

    vertexai.init(project=project, location=location)
    model = GenerativeModel("gemini-1.0-pro-001")

    gt_str = "\n".join(f"- '{gt}'" for gt in ground_truths)
    prompt = (
        f"Given this question: '{question}', this predicted answer: '{predicted_answer}' "
        f"and the ground truths:\n{gt_str}\n\n"
        "Follow these instructions:\n"
        "- Evaluate the predicted answer based on the ground truths.\n"
        "- The feedback should be a value between 0 and 10.\n"
        "- You should strictly only return a number between 0 and 10."
    )

    responses = model.generate_content(
        prompt,
        generation_config={"max_output_tokens": 2048, "temperature": 0.9, "top_p": 1},
        safety_settings={
            generative_models.HarmCategory.HARM_CATEGORY_HATE_SPEECH: (
                generative_models.HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE
            ),
            generative_models.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: (
                generative_models.HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE
            ),
            generative_models.HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: (
                generative_models.HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE
            ),
            generative_models.HarmCategory.HARM_CATEGORY_HARASSMENT: (
                generative_models.HarmBlockThreshold.BLOCK_MEDIUM_AND_ABOVE
            ),
        },
        stream=False,
    )
    return responses.candidates[0].content.parts[0].text


def evaluation_llm_judge(
    predictions: list[dict] | None = None,
    experiment_id: int = 0,
) -> list[dict]:
    """Run LLM judge on predictions and save scores."""
    if not predictions:
        path = Path(OUTPUT_DIR) / f"evaluations_exp_{experiment_id}.json"
        with open(path) as f:
            predictions = json.load(f)

    aggregated = 0
    for i, pred in enumerate(predictions):
        score = llm_evaluator(
            pred["question"],
            pred["predicted_answer"],
            pred["ground_truths"],
        )
        predictions[i]["score"] = score
        try:
            aggregated += int(score)
        except ValueError:
            pass
        sleep(3)

    path = Path(OUTPUT_DIR) / f"evaluations_exp_{experiment_id}.json"
    with open(path, "w") as f:
        json.dump(predictions, f, indent=2)

    print(f"Aggregated Score: {aggregated}")
    return predictions
