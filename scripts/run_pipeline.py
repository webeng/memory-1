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
    """Fine-tune Gemma on instruction data (Kaggle QA + pretrain)."""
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


def cmd_train_memory(args):
    """Fine-tune Gemma on memory logs only (no QA, no Kaggle data). Memory-settling experiment."""
    from memory_1.config import OUTPUT_DIR
    from memory_1.data import load_memory_logs
    from memory_1.models import build_and_compile_gemma, fit_gemma

    data = load_memory_logs()
    if not data:
        print("No memory logs found. Export from askpandi first (scripts/export_memory_experiment_data.py).")
        return 1
    print(f"Training on {len(data)} memory log(s)")

    gemma = build_and_compile_gemma()
    fit_gemma(
        gemma,
        data,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )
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


def cmd_baseline(args):
    """Run base Gemma (no fine-tune) on eval QA and control QA. Record metrics for later Forgetting Index."""
    from memory_1.config import OUTPUT_DIR
    from memory_1.data import load_control_qa, load_eval_qa
    from memory_1.evaluation import compute_metrics, run_qa_inference
    from memory_1.evaluation.inference import _load_gemma
    import json

    eval_qa = load_eval_qa()
    control_qa = load_control_qa()
    if not eval_qa and not control_qa:
        print("No eval or control QA found. Export data and ensure data/ has eval_qa.json and control_qa.json.")
        return 1

    max_samples = getattr(args, "max_samples", None)
    gemma_lm = _load_gemma(base_only=True, checkpoint_path=None)
    pred_eval = run_qa_inference(eval_qa, gemma_lm=gemma_lm, max_samples=max_samples)
    pred_control = run_qa_inference(control_qa, gemma_lm=gemma_lm, max_samples=max_samples)

    metrics_eval = compute_metrics(pred_eval, gemma_lm=gemma_lm) if pred_eval else {}
    metrics_control = compute_metrics(pred_control, gemma_lm=gemma_lm) if pred_control else {}

    out = {
        "eval": metrics_eval,
        "control": metrics_control,
    }
    out_path = Path(OUTPUT_DIR) / "baseline_metrics.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print("Baseline (no FT)")
    if pred_eval:
        print(f"  Eval QA:    exact={metrics_eval.get('accuracy', 0):.4f}  contains={metrics_eval.get('contains_accuracy', 0):.4f}  token_f1={metrics_eval.get('token_f1', 0):.4f}  llm_judge={metrics_eval.get('llm_judge_accuracy', 0):.4f}")
    if pred_control:
        print(f"  Control QA: exact={metrics_control.get('accuracy', 0):.4f}  contains={metrics_control.get('contains_accuracy', 0):.4f}  token_f1={metrics_control.get('token_f1', 0):.4f}  llm_judge={metrics_control.get('llm_judge_accuracy', 0):.4f}")
    print(f"  Saved to {out_path}")
    return 0


def cmd_eval_recall(args):
    """Run fine-tuned Gemma on eval QA and control QA. Report Memory Recall Score and Forgetting Index."""
    from memory_1.config import OUTPUT_DIR
    from memory_1.data import load_control_qa, load_eval_qa
    from memory_1.evaluation import compute_metrics, run_qa_inference
    import json

    checkpoint = Path(OUTPUT_DIR) / "version_finetuned.keras"
    if not checkpoint.exists():
        print(f"Checkpoint not found: {checkpoint}. Run train-memory first.")
        return 1

    eval_qa = load_eval_qa()
    control_qa = load_control_qa()
    if not eval_qa and not control_qa:
        print("No eval or control QA found.")
        return 1

    max_samples = getattr(args, "max_samples", None)
    from memory_1.evaluation.inference import _load_gemma
    gemma_lm = _load_gemma(base_only=False, checkpoint_path=checkpoint)
    pred_eval = run_qa_inference(eval_qa, gemma_lm=gemma_lm, max_samples=max_samples)
    pred_control = run_qa_inference(control_qa, gemma_lm=gemma_lm, max_samples=max_samples)

    metrics_eval = compute_metrics(pred_eval, gemma_lm=gemma_lm) if pred_eval else {}
    metrics_control = compute_metrics(pred_control, gemma_lm=gemma_lm) if pred_control else {}

    # Forgetting Index = control accuracy before FT - control accuracy after FT
    baseline_path = Path(OUTPUT_DIR) / "baseline_metrics.json"
    forgetting_index = None
    if baseline_path.exists():
        with open(baseline_path) as f:
            baseline = json.load(f)
        acc_before = baseline.get("control", {}).get("accuracy")
        acc_after = metrics_control.get("accuracy")
        if acc_before is not None and acc_after is not None:
            forgetting_index = acc_before - acc_after

    print("Post fine-tune")
    if pred_eval:
        print(f"  Memory Recall (eval QA): exact={metrics_eval.get('accuracy', 0):.4f}  contains={metrics_eval.get('contains_accuracy', 0):.4f}  token_f1={metrics_eval.get('token_f1', 0):.4f}  llm_judge={metrics_eval.get('llm_judge_accuracy', 0):.4f}")
    if pred_control:
        print(f"  Control QA:             exact={metrics_control.get('accuracy', 0):.4f}  contains={metrics_control.get('contains_accuracy', 0):.4f}  token_f1={metrics_control.get('token_f1', 0):.4f}  llm_judge={metrics_control.get('llm_judge_accuracy', 0):.4f}")
    if forgetting_index is not None:
        print(f"  Forgetting Index (control accuracy drop): {forgetting_index:.4f}")
    return 0


def cmd_experiment(args):
    """Run full memory-settling experiment: baseline -> train-memory -> eval-recall and print report."""
    from memory_1.config import OUTPUT_DIR
    from memory_1.data import load_control_qa, load_eval_qa, load_memory_logs
    from memory_1.evaluation import compute_metrics, run_qa_inference
    import json

    eval_qa = load_eval_qa()
    control_qa = load_control_qa()
    memory_logs = load_memory_logs()
    if not memory_logs:
        print("No memory logs. Export from askpandi first.")
        return 1
    if not eval_qa and not control_qa:
        print("No eval or control QA.")
        return 1

    max_samples = getattr(args, "max_samples", None)

    # Step 0: Baseline (load model once to avoid OOM)
    print("Step 0: Baseline (no FT)")
    from memory_1.evaluation.inference import _load_gemma
    gemma_lm = _load_gemma(base_only=True, checkpoint_path=None)
    pred_eval_base = run_qa_inference(eval_qa, gemma_lm=gemma_lm, max_samples=max_samples)
    pred_control_base = run_qa_inference(control_qa, gemma_lm=gemma_lm, max_samples=max_samples)
    me = compute_metrics(pred_eval_base, gemma_lm=gemma_lm) if pred_eval_base else {}
    mc = compute_metrics(pred_control_base, gemma_lm=gemma_lm) if pred_control_base else {}
    del gemma_lm
    baseline_path = Path(OUTPUT_DIR) / "baseline_metrics.json"
    baseline_path.parent.mkdir(parents=True, exist_ok=True)
    with open(baseline_path, "w") as f:
        json.dump({"eval": me, "control": mc}, f, indent=2)
    print(f"  Eval:   exact={me.get('accuracy', 0):.4f}  contains={me.get('contains_accuracy', 0):.4f}  token_f1={me.get('token_f1', 0):.4f}  llm_judge={me.get('llm_judge_accuracy', 0):.4f}")
    print(f"  Control: exact={mc.get('accuracy', 0):.4f}  contains={mc.get('contains_accuracy', 0):.4f}  token_f1={mc.get('token_f1', 0):.4f}  llm_judge={mc.get('llm_judge_accuracy', 0):.4f}")

    # Step 1: Train on memory logs
    print("Step 1: Fine-tuning on memory logs")
    from memory_1.models import build_and_compile_gemma, fit_gemma
    gemma = build_and_compile_gemma()
    fit_gemma(gemma, memory_logs, epochs=args.epochs, batch_size=args.batch_size)
    checkpoint = Path(OUTPUT_DIR) / "version_finetuned.keras"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    gemma.save(str(checkpoint))
    print(f"  Saved {checkpoint}")

    # Step 2: Eval recall + forgetting (reuse in-memory model)
    print("Step 2: Post FT evaluation")
    pred_eval_ft = run_qa_inference(eval_qa, gemma_lm=gemma, max_samples=max_samples)
    pred_control_ft = run_qa_inference(control_qa, gemma_lm=gemma, max_samples=max_samples)
    me_ft = compute_metrics(pred_eval_ft, gemma_lm=gemma) if pred_eval_ft else {}
    mc_ft = compute_metrics(pred_control_ft, gemma_lm=gemma) if pred_control_ft else {}
    forgetting = (mc.get("accuracy", 0) - mc_ft.get("accuracy", 0)) if mc else None

    print("  Memory Recall (eval):  exact={:.4f}  contains={:.4f}  token_f1={:.4f}  llm_judge={:.4f}".format(me_ft.get("accuracy", 0), me_ft.get("contains_accuracy", 0), me_ft.get("token_f1", 0), me_ft.get("llm_judge_accuracy", 0)))
    print("  Control (post FT):     exact={:.4f}  contains={:.4f}  token_f1={:.4f}  llm_judge={:.4f}".format(mc_ft.get("accuracy", 0), mc_ft.get("contains_accuracy", 0), mc_ft.get("token_f1", 0), mc_ft.get("llm_judge_accuracy", 0)))
    if forgetting is not None:
        print("  Forgetting Index:      {:.4f}".format(forgetting))
    print("Done.")
    return 0


def main():
    parser = argparse.ArgumentParser(description="memory-1 pipeline")
    sub = parser.add_subparsers(dest="step", required=True)

    p_data = sub.add_parser("data", help="Load data and print stats")
    p_data.set_defaults(func=cmd_data)

    p_train = sub.add_parser("train", help="Fine-tune Gemma (Kaggle QA + pretrain)")
    p_train.add_argument("--epochs", type=int, default=1)
    p_train.add_argument("--batch-size", type=int, default=2)
    p_train.set_defaults(func=cmd_train)

    p_train_memory = sub.add_parser("train-memory", help="Fine-tune Gemma on memory logs only (memory experiment)")
    p_train_memory.add_argument("--epochs", type=int, default=1)
    p_train_memory.add_argument("--batch-size", type=int, default=2)
    p_train_memory.set_defaults(func=cmd_train_memory)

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

    p_baseline = sub.add_parser("baseline", help="Run base Gemma on eval + control QA (memory experiment)")
    p_baseline.add_argument("--max-samples", type=int, default=None, help="Cap samples per set (default: all)")
    p_baseline.set_defaults(func=cmd_baseline)

    p_eval_recall = sub.add_parser("eval-recall", help="Run FT Gemma on eval + control; report recall and Forgetting Index")
    p_eval_recall.add_argument("--max-samples", type=int, default=None, help="Cap samples per set (default: all)")
    p_eval_recall.set_defaults(func=cmd_eval_recall)

    p_experiment = sub.add_parser("experiment", help="Run full experiment: baseline -> train-memory -> eval-recall")
    p_experiment.add_argument("--epochs", type=int, default=1)
    p_experiment.add_argument("--batch-size", type=int, default=2)
    p_experiment.add_argument("--max-samples", type=int, default=None, help="Cap eval/control samples (default: all)")
    p_experiment.set_defaults(func=cmd_experiment)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
