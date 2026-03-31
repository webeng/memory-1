#!/usr/bin/env python3
"""
Memory-settling experiment (Phase 1) — optimised for M1 Mac (Apple Silicon).

Converts the Kaggle notebook flow into a single script with:
- MLX backend on macOS (Gemma 3 270M, 4-bit) for low memory and native M1 speed
- Same pipeline: baseline → optional fine-tune on memory logs → eval + Forgetting Index
- Optional Keras backend for non-Mac or when --backend keras

Usage:
  # From repo root (memory-1/)
  python scripts/memory_experiment_m1.py --max-samples 5

  # Full run with fine-tuning (MLX LoRA)
  python scripts/memory_experiment_m1.py --epochs 1 --max-samples None

  # Keras backend (e.g. Kaggle or Linux)
  python scripts/memory_experiment_m1.py --backend keras --max-samples 5
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

# Ensure package root is on path (script lives in memory-1/scripts/)
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Data and config from memory_1
from memory_1.config import (
    OUTPUT_DIR,
    get_control_qa_path,
    get_eval_qa_path,
    get_memory_logs_path,
)
from memory_1.data import load_control_qa, load_eval_qa, load_memory_logs
from memory_1.evaluation import compute_metrics


def _trunc(s: str, max_len: int = 60) -> str:
    s = (s or "").strip()
    if len(s) <= max_len:
        return s
    return s[: max_len - 3].rstrip() + "..."


# -----------------------------------------------------------------------------
# MLX backend (Gemma 3 270M, 4-bit for M1 8GB)
# -----------------------------------------------------------------------------

MLX_MODEL_ID = "mlx-community/gemma-3-270m-it-4bit"
MLX_MAX_TOKENS = 256
MLX_TEMP = 0.2


def _load_mlx_model(adapter_path: Path | None = None):
    """Load Gemma 3 270M (4-bit) via MLX. Optionally load LoRA adapters."""
    from mlx_lm import load

    kwargs = {}
    if adapter_path and adapter_path.exists():
        kwargs["adapter_path"] = str(adapter_path)
    model, tokenizer = load(MLX_MODEL_ID, **kwargs)
    return model, tokenizer


def _generate_mlx(model, tokenizer, prompt: str, max_tokens: int = MLX_MAX_TOKENS) -> str:
    """Generate one completion. Returns full response text."""
    from mlx_lm import generate
    from mlx_lm.sample_utils import make_sampler

    # mlx_lm generate_step() expects sampler, not temp; build sampler from temperature
    sampler = make_sampler(temp=MLX_TEMP)
    out = generate(
        model,
        tokenizer,
        prompt=prompt,
        max_tokens=max_tokens,
        sampler=sampler,
        verbose=False,
    )
    return out if isinstance(out, str) else ""


def run_qa_inference_mlx(
    qa_data: list[dict],
    model,
    tokenizer,
    max_samples: int | None = None,
    verbose: bool = True,
) -> list[dict]:
    """Run MLX Gemma on QA pairs. Same output shape as run_qa_inference (Keras).

    Uses the tokenizer's chat template when available (Gemma 3 instruct); otherwise
    falls back to Instruction/Response format and parses on 'Response:' or uses full output.
    """
    data = [s for s in qa_data if "question" in s and "answers" in s]
    if max_samples is not None:
        data = data[:max_samples]
    if not data:
        return []

    use_chat_template = getattr(tokenizer, "has_chat_template", False)
    n = len(data)
    predictions = []
    for i, eval_sample in enumerate(data):
        x_instruction = (
            f"'{eval_sample['question']}' - Be concise with the answer. Ideally one sentence."
        )
        if use_chat_template:
            messages = [{"role": "user", "content": x_instruction}]
            prompt = tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=False
            )
            full_response = _generate_mlx(model, tokenizer, prompt)
            # With chat template, generate() returns only the assistant reply
            y_predicted = (full_response or "").strip()
        else:
            prompt = f"Instruction:\n{x_instruction}\n\nResponse:\n"
            full_response = _generate_mlx(model, tokenizer, prompt)
            if "Response:" in full_response:
                y_predicted = full_response.split("Response:")[-1].strip()
            else:
                y_predicted = (full_response or "").strip()

        refs = list(eval_sample["answers"])
        pred_dict = {
            "question": eval_sample["question"],
            "ground_truths": refs,
            "predicted_answer": y_predicted,
        }
        predictions.append(pred_dict)

        if verbose:
            from memory_1.evaluation.metrics import exact_match, contains_match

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


def train_mlx_lora(
    memory_logs: list[str],
    output_dir: Path,
    iters: int = 200,
    batch_size: int = 2,
    learning_rate: float = 1e-5,
) -> Path:
    """Write memory_logs to train.jsonl and run mlx_lm.lora. Returns adapter dir."""
    train_dir = output_dir / "mlx_train_data"
    train_dir.mkdir(parents=True, exist_ok=True)
    train_file = train_dir / "train.jsonl"
    with open(train_file, "w", encoding="utf-8") as f:
        for text in memory_logs:
            line = json.dumps({"text": text}, ensure_ascii=False) + "\n"
            f.write(line)
    adapter_path = output_dir / "adapters"
    adapter_path.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable,
        "-m",
        "mlx_lm.lora",
        "--model",
        MLX_MODEL_ID,
        "--train",
        "--data",
        str(train_dir),
        "--adapter-path",
        str(adapter_path),
        "--iters",
        str(iters),
        "--batch-size",
        str(batch_size),
        "--learning-rate",
        str(learning_rate),
    ]
    print("Running MLX LoRA:", " ".join(cmd))
    subprocess.run(cmd, check=True)
    return adapter_path


# -----------------------------------------------------------------------------
# Keras backend (original notebook path)
# -----------------------------------------------------------------------------


def _load_keras_gemma(base_only: bool = False, checkpoint_path: Path | None = None):
    """Load Gemma via Keras (keras_hub). For Kaggle/GPU."""
    os.environ["KERAS_BACKEND"] = "torch"
    os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "1.00")
    from memory_1.evaluation.inference import _load_gemma

    return _load_gemma(base_only=base_only, checkpoint_path=checkpoint_path)


def run_baseline_keras(output_dir: Path, max_samples: int | None, eval_qa, control_qa):
    """Baseline with Keras backend (no fine-tune)."""
    from memory_1.evaluation import run_qa_inference

    gemma_lm = _load_keras_gemma(base_only=True, checkpoint_path=None)
    pred_eval = run_qa_inference(eval_qa, gemma_lm=gemma_lm, max_samples=max_samples)
    pred_control = run_qa_inference(control_qa, gemma_lm=gemma_lm, max_samples=max_samples)
    me = compute_metrics(pred_eval, gemma_lm=gemma_lm) if pred_eval else {}
    mc = compute_metrics(pred_control, gemma_lm=gemma_lm) if pred_control else {}
    del gemma_lm
    out = {"eval": me, "control": mc}
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "baseline_metrics.json", "w") as f:
        json.dump(out, f, indent=2)
    return out, pred_eval, pred_control


def run_train_keras(memory_logs: list[str], output_dir: Path, epochs: int, batch_size: int):
    """Fine-tune with Keras (build_and_compile_gemma + fit_gemma)."""
    from memory_1.models import build_and_compile_gemma, fit_gemma

    gemma = build_and_compile_gemma()
    fit_gemma(gemma, memory_logs, epochs=epochs, batch_size=batch_size)
    ckpt = output_dir / "version_finetuned.keras"
    output_dir.mkdir(parents=True, exist_ok=True)
    gemma.save(str(ckpt))
    return gemma, ckpt


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------


def parse_args():
    p = argparse.ArgumentParser(
        description="Memory-settling experiment: baseline → optional FT → eval (M1/MLX or Keras)."
    )
    p.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Data directory (default: memory_1.config DATA_DIR)",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory (default: memory_1 OUTPUT_DIR)",
    )
    p.add_argument(
        "--backend",
        choices=("auto", "mlx", "keras"),
        default="auto",
        help="Backend: auto=MLX on macOS else Keras; mlx=Gemma 3 270M 4-bit (M1); keras=original",
    )
    p.add_argument(
        "--max-samples",
        type=lambda x: None if x.lower() in ("none", "all") else int(x),
        default=5,
        help="Cap QA samples for baseline/eval (default: 5). Use 'none' for full.",
    )
    p.add_argument(
        "--epochs",
        type=int,
        default=1,
        help="Training epochs (default: 1)",
    )
    p.add_argument(
        "--batch-size",
        type=int,
        default=2,
        help="Training batch size (default: 2)",
    )
    p.add_argument(
        "--lora-iters",
        type=int,
        default=200,
        help="MLX LoRA training iterations (default: 200)",
    )
    p.add_argument(
        "--skip-baseline",
        action="store_true",
        help="Skip baseline metrics (only train + eval)",
    )
    p.add_argument(
        "--skip-train",
        action="store_true",
        help="Skip fine-tuning (only baseline + eval with base model)",
    )
    p.add_argument(
        "--no-llm-judge",
        action="store_true",
        help="Disable LLM judge in metrics (saves memory with MLX)",
    )
    p.add_argument(
        "-q",
        "--quiet",
        action="store_true",
        help="Less verbose inference output",
    )
    return p.parse_args()


def main():
    args = parse_args()

    if args.data_dir is not None:
        os.environ["DATA_DIR"] = str(args.data_dir.resolve())
    if args.output_dir is not None:
        os.environ["OUTPUT_DIR"] = str(args.output_dir.resolve())

    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    backend = args.backend
    if backend == "auto":
        backend = "mlx" if sys.platform == "darwin" else "keras"
    print(f"Backend: {backend}  (max_samples={args.max_samples})")

    memory_logs = load_memory_logs()
    eval_qa = load_eval_qa()
    control_qa = load_control_qa()

    print("Paths:")
    print("  memory_logs:", get_memory_logs_path(), "→ exists:", get_memory_logs_path().exists())
    print("  eval_qa:", get_eval_qa_path(), "→ exists:", get_eval_qa_path().exists())
    print("  control_qa:", get_control_qa_path(), "→ exists:", get_control_qa_path().exists())
    print("Counts: memory_logs=%s  eval_qa=%s  control_qa=%s" % (len(memory_logs), len(eval_qa), len(control_qa)))

    use_llm_judge = not args.no_llm_judge and backend == "keras"
    verbose = not args.quiet

    if not eval_qa and not control_qa:
        print("No eval or control QA. Add data or set DATA_DIR.")
        return 1

    if backend == "mlx":
        # ---- MLX path (M1) ----
        model, tokenizer = _load_mlx_model(adapter_path=None)

        if not args.skip_baseline:
            print("Step 0: Baseline (MLX Gemma 3 270M 4-bit)")
            pred_eval_b = run_qa_inference_mlx(eval_qa, model, tokenizer, args.max_samples, verbose)
            pred_control_b = run_qa_inference_mlx(control_qa, model, tokenizer, args.max_samples, verbose)
            me_b = compute_metrics(pred_eval_b, gemma_lm=None, use_llm_judge=False, verbose=verbose) if pred_eval_b else {}
            mc_b = compute_metrics(pred_control_b, gemma_lm=None, use_llm_judge=False, verbose=verbose) if pred_control_b else {}
            with open(output_dir / "baseline_metrics.json", "w") as f:
                json.dump({"eval": me_b, "control": mc_b}, f, indent=2)
            print("Baseline (no FT)")
            if pred_eval_b:
                print(f"  Eval:   exact={me_b.get('accuracy', 0):.4f}  contains={me_b.get('contains_accuracy', 0):.4f}  token_f1={me_b.get('token_f1', 0):.4f}")
            if pred_control_b:
                print(f"  Control: exact={mc_b.get('accuracy', 0):.4f}  contains={mc_b.get('contains_accuracy', 0):.4f}  token_f1={mc_b.get('token_f1', 0):.4f}")
            print("  Saved baseline_metrics.json")

        if not args.skip_train and memory_logs:
            print("Step 1: Train on memory logs (MLX LoRA)")
            adapter_path = train_mlx_lora(
                memory_logs,
                output_dir,
                iters=args.lora_iters,
                batch_size=args.batch_size,
            )
            print("  Adapters saved to", adapter_path)
            # Reload model with adapters for post-FT eval
            del model, tokenizer
            model, tokenizer = _load_mlx_model(adapter_path=adapter_path)

        if not args.skip_train and memory_logs:
            print("Step 2: Post fine-tune (MLX + adapters)")
        else:
            print("Step 2: Eval (base model)")

        pred_eval_ft = run_qa_inference_mlx(eval_qa, model, tokenizer, args.max_samples, verbose)
        pred_control_ft = run_qa_inference_mlx(control_qa, model, tokenizer, args.max_samples, verbose)
        me_ft = compute_metrics(pred_eval_ft, gemma_lm=None, use_llm_judge=False, verbose=verbose) if pred_eval_ft else {}
        mc_ft = compute_metrics(pred_control_ft, gemma_lm=None, use_llm_judge=False, verbose=verbose) if pred_control_ft else {}

        forgetting = None
        baseline_path = output_dir / "baseline_metrics.json"
        if baseline_path.exists():
            with open(baseline_path) as f:
                bl = json.load(f)
            acc_before = bl.get("control", {}).get("accuracy")
            acc_after = mc_ft.get("accuracy")
            if acc_before is not None and acc_after is not None:
                forgetting = acc_before - acc_after

        print("Post FT / Eval")
        if pred_eval_ft:
            print(f"  Memory Recall (eval): exact={me_ft.get('accuracy', 0):.4f}  contains={me_ft.get('contains_accuracy', 0):.4f}  token_f1={me_ft.get('token_f1', 0):.4f}")
        if pred_control_ft:
            print(f"  Control:             exact={mc_ft.get('accuracy', 0):.4f}  contains={mc_ft.get('contains_accuracy', 0):.4f}  token_f1={mc_ft.get('token_f1', 0):.4f}")
        if forgetting is not None:
            print(f"  Forgetting Index:    {forgetting:.4f}")
        print("Done.")
        return 0

    # ---- Keras path (original notebook) ----
    if not args.skip_baseline:
        print("Step 0: Baseline (Keras Gemma)")
        out_b, pred_eval_b, pred_control_b = run_baseline_keras(
            output_dir, args.max_samples, eval_qa, control_qa
        )
        me_b, mc_b = out_b["eval"], out_b["control"]
        print("Baseline (no FT)")
        if pred_eval_b:
            print(f"  Eval:   exact={me_b.get('accuracy', 0):.4f}  contains={me_b.get('contains_accuracy', 0):.4f}  token_f1={me_b.get('token_f1', 0):.4f}  llm_judge={me_b.get('llm_judge_accuracy', 0):.4f}")
        if pred_control_b:
            print(f"  Control: exact={mc_b.get('accuracy', 0):.4f}  contains={mc_b.get('contains_accuracy', 0):.4f}  token_f1={mc_b.get('token_f1', 0):.4f}  llm_judge={mc_b.get('llm_judge_accuracy', 0):.4f}")

    if args.skip_train or not memory_logs:
        print("Skipping train. Done.")
        return 0

    print("Step 1: Train on memory logs (Keras LoRA)")
    gemma, ckpt = run_train_keras(memory_logs, output_dir, args.epochs, args.batch_size)
    print("  Saved", ckpt)

    print("Step 2: Post fine-tune (Keras)")
    from memory_1.evaluation import run_qa_inference

    pred_eval_ft = run_qa_inference(eval_qa, gemma_lm=gemma, max_samples=args.max_samples)
    pred_control_ft = run_qa_inference(control_qa, gemma_lm=gemma, max_samples=args.max_samples)
    me_ft = compute_metrics(pred_eval_ft, gemma_lm=gemma, use_llm_judge=use_llm_judge, verbose=verbose) if pred_eval_ft else {}
    mc_ft = compute_metrics(pred_control_ft, gemma_lm=gemma, use_llm_judge=use_llm_judge, verbose=verbose) if pred_control_ft else {}

    baseline_path = output_dir / "baseline_metrics.json"
    forgetting = None
    if baseline_path.exists():
        with open(baseline_path) as f:
            bl = json.load(f)
        acc_before = bl.get("control", {}).get("accuracy")
        acc_after = mc_ft.get("accuracy")
        if acc_before is not None and acc_after is not None:
            forgetting = acc_before - acc_after

    print("Post FT")
    if pred_eval_ft:
        print(f"  Memory Recall (eval): exact={me_ft.get('accuracy', 0):.4f}  contains={me_ft.get('contains_accuracy', 0):.4f}  token_f1={me_ft.get('token_f1', 0):.4f}  llm_judge={me_ft.get('llm_judge_accuracy', 0):.4f}")
    if pred_control_ft:
        print(f"  Control:             exact={mc_ft.get('accuracy', 0):.4f}  contains={mc_ft.get('contains_accuracy', 0):.4f}  token_f1={mc_ft.get('token_f1', 0):.4f}  llm_judge={mc_ft.get('llm_judge_accuracy', 0):.4f}")
    if forgetting is not None:
        print(f"  Forgetting Index:    {forgetting:.4f}")
    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
