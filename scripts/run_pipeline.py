#!/usr/bin/env python3
"""CLI entry point for memory-1 pipeline."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def cmd_data(args):
    """Load and print dataset stats."""
    from memory_1.data import load_qa_pairs_and_make_instructions, load_scrapped_data_pretraining

    data_pretrain = load_scrapped_data_pretraining()
    data_qa = load_qa_pairs_and_make_instructions()
    data = data_qa + data_pretrain
    print(f"There are {len(data)} samples total")
    return 0


def cmd_train(args):
    """Fine-tune Gemma on instruction data."""
    from memory_1.data import load_qa_pairs_and_make_instructions, load_scrapped_data_pretraining
    from memory_1.models import build_and_compile_gemma, fit_gemma

    data_pretrain = load_scrapped_data_pretraining()
    data_qa = load_qa_pairs_and_make_instructions()
    data = data_qa + data_pretrain

    gemma = build_and_compile_gemma()
    fit_gemma(gemma, data, epochs=args.epochs, batch_size=args.batch_size)

    from memory_1.config import OUTPUT_DIR
    out_path = Path(OUTPUT_DIR) / "version_finetuned.keras"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    gemma.save(str(out_path))
    print(f"Saved to {out_path}")
    return 0


def cmd_retrieve(args):
    """Run retriever demo."""
    from memory_1.data import load_kaggle_data
    from memory_1.retrieval import retriever

    kaggle_data = load_kaggle_data()
    a = [args.query or "What file formats does Kaggle recommend for sharing data?"]
    passages = retriever(a, kaggle_data, similarity_algorithm=args.algo, num_passages=args.num_passages)
    for i, p in enumerate(passages, 1):
        print(f"{i}. {p[:200]}...")
    return 0


def cmd_eval(args):
    """Run inference and ColBERT evaluation."""
    from memory_1.evaluation import inference, evaluation_similarity

    predictions = inference(
        method=args.method,
        experiment_id=args.experiment_id,
        gemma_lm=None,
        retriever_similarity_algorithm=args.retriever_algo,
        max_samples=args.max_samples,
    )
    evaluation_similarity(predictions, experiment_id=args.experiment_id)
    return 0


def main():
    parser = argparse.ArgumentParser(description="memory-1 pipeline")
    sub = parser.add_subparsers(dest="step", required=True)

    p_data = sub.add_parser("data", help="Load data and print stats")
    p_data.set_defaults(func=cmd_data)

    p_train = sub.add_parser("train", help="Fine-tune Gemma")
    p_train.add_argument("--epochs", type=int, default=1)
    p_train.add_argument("--batch-size", type=int, default=2)
    p_train.set_defaults(func=cmd_train)

    p_retrieve = sub.add_parser("retrieve", help="Retrieve passages for a query")
    p_retrieve.add_argument("--query", type=str, default=None)
    p_retrieve.add_argument("--algo", type=str, default="levenshtein", choices=["levenshtein", "tfidf", "bert_cosine", "colbert_reranker"])
    p_retrieve.add_argument("--num-passages", type=int, default=5)
    p_retrieve.set_defaults(func=cmd_retrieve)

    p_eval = sub.add_parser("eval", help="Run inference and evaluation")
    p_eval.add_argument("--method", type=str, default="rag_then_raw", choices=["raw", "rag_then_raw"])
    p_eval.add_argument("--experiment-id", type=int, default=0)
    p_eval.add_argument("--retriever-algo", type=str, default="colbert_reranker")
    p_eval.add_argument("--max-samples", type=int, default=10)
    p_eval.set_defaults(func=cmd_eval)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
