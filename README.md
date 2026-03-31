# memory-1

Kaggle Docs QA: Fine-tuning Gemma + RAG + ColBERT + Evaluation.

Extracted from the [Kaggle notebook](https://www.kaggle.com/code/joanfihu/kaggle-docs-qa-with-gemma) for the "Data Assistants For Kaggle Developers Using Gemma" competition.

## Features

- **Data**: Load scraped Kaggle docs and QA pairs; chunk for pretraining and instruction tuning
- **Models**: Gemma 3 by default (270M instruct; Keras Hub). Gemma 2 (KerasNLP) also supported. Override with `GEMMA_PRESET`; see `memory_1.config.GEMMA_3_PRESETS` for all Gemma 3 presets (270M, 1B, 4B, 12B, 27B).
- **Retrieval**: TF-IDF, Levenshtein, BERT cosine, ColBERT re-ranker
- **Evaluation**: ColBERT similarity, optional LLM judge (Vertex AI Gemini)

## Setup

```bash
pip install -r requirements.txt
```

NLTK data (wordnet, stopwords, punkt) is downloaded automatically on first import.

## Data

Place these files under `data/` (or set `DATA_DIR`):

- `spider_name_www.kaggle.com_1709943915_1.json` – scraped Kaggle docs (from `kaggledocs` dataset)
- `kaggle_qa_pairs.json` – QA pairs (from `kaggle-ka-pairs` dataset)

On Kaggle, add datasets `kaggledocs` and `kaggle-ka-pairs` – paths are auto-detected.

## Usage

```bash
python scripts/run_pipeline.py data      # load and print stats
python scripts/run_pipeline.py train     # fine-tune Gemma
python scripts/run_pipeline.py retrieve  # retrieve passages (--algo levenshtein|tfidf|bert_cosine|colbert_reranker)
python scripts/run_pipeline.py eval      # run inference and ColBERT evaluation
```

### Memory-Settling Experiment (Phase 1)

Fine-tune Gemma on **user memory logs only**, then evaluate recall on QA derived from the same memories and measure catastrophic forgetting on a control set.

1. **Get experiment data** (pick one):
   - **From askpandi DB** (run from `askpandi_api` with `FLASK_ENV` and DB configured):
     ```bash
     python scripts/export_memory_experiment_data.py --output-dir /path/to/memory-1/data --include-control
     python scripts/export_memory_experiment_data.py --output-dir /path/to/memory-1/data --limit 50 --include-control
     ```
     Writes `memory_logs.jsonl`, `eval_qa.json`, and `control_qa.json`. Use `--limit 50` to export 50 memories for eval. Eval QA produces **unique QA pairs** (max 4-word answers) in two types: **single** (answer in one memory) and **multi** (answer across multiple memories). Each `memory_id` is a list of IDs.
   - **Demo data (no DB):** generate synthetic `memory_logs.jsonl` and `eval_qa.json` (short-answer eval, default 50 memories):
     ```bash
     python scripts/generate_demo_memory_data.py --output-dir ./data --num-memories 50
     ```
     Use with existing `data/control_qa.json` (or run askpandi export with `--control-only` to create it).

2. **Run in memory-1** (set `DATA_DIR` to the same directory if not using `data/`):
   ```bash
   python scripts/run_pipeline.py baseline       # base Gemma on eval + control QA
   python scripts/run_pipeline.py train-memory   # fine-tune on memory logs only
   python scripts/run_pipeline.py eval-recall   # FT model on eval + control; Memory Recall Score + Forgetting Index
   ```
   Or run the full loop in one go:
   ```bash
   python scripts/run_pipeline.py experiment --epochs 1 --batch-size 2
   ```

   Metrics: **Accuracy** (EM after normalisation), **Token F1**, and **Forgetting Index** (control accuracy drop after FT).

## GPU and model choice

Default is **Gemma 3 270M instruct** (`gemma3_instruct_270m`). All Gemma 3 presets are in `memory_1.config.GEMMA_3_PRESETS` (270M, 1B, 4B, 12B, 27B; base/instruct and text-only or vision+text). Override with:

```bash
export GEMMA_PRESET=gemma3_instruct_4b_text   # e.g. 4B text-only instruct
python scripts/run_pipeline.py baseline
```

For Gemma 2 2B use `GEMMA_PRESET=gemma_instruct_2b_en` (requires ~9GB+ GPU for fine-tuning). BERT embeddings can run on CPU.

## Running on Kaggle

Kaggle offers ~30 hours/week free GPU (P100 or T4). The config auto-detects Kaggle and sets paths.

### Publishing the package

```bash
pip install kaggle
# Configure ~/.kaggle/kaggle.json with your API key

./scripts/push_to_kaggle.sh memory-1 "update"
```

### Publishing the memory-experiment dataset (for Kaggle notebooks)

Builds a dataset with `memory_logs.jsonl`, `eval_qa.json`, and `control_qa.json`. If the first two are missing, demo data is generated automatically.

```bash
# Ensure data/ has the three files (or run generate_demo_memory_data.py first)
./scripts/push_memory_experiment_to_kaggle.sh pandi-memory-experiment "initial"
```

You can pass credentials via env vars instead of `~/.kaggle/kaggle.json`:
```bash
KAGGLE_USERNAME=your_username KAGGLE_KEY=your_api_key ./scripts/push_memory_experiment_to_kaggle.sh pandi-memory-experiment "initial"
```

In a Kaggle notebook, add the dataset and set `os.environ["DATA_DIR"] = "/kaggle/input/pandi-memory-experiment"` (or add its contents to `memory-1`’s `data/` and use the `memory-1` dataset only).

### Add Data

In a Kaggle notebook: **Add Input** → search for your `memory-1` dataset → Add. Also add: `kaggledocs`, `kaggle-ka-pairs`, `gemma`.

### Import the module

The dataset ships `memory_1` as a zip; unzip to writable storage then import:

```python
!unzip -o /kaggle/input/memory-1/memory_1.zip -d /kaggle/working
import sys
sys.path.insert(0, '/kaggle/working/memory_1')
import memory_1
```

(Adjust the input path if your dataset slug differs.)

### Minimal notebook

See `notebooks/kaggle-runner.ipynb` for a minimal runner. Document the exact dataset slug used by `push_to_kaggle.sh` so the path matches.

## Optional: Vertex AI LLM Judge

For LLM-as-judge evaluation:

```bash
pip install google-cloud-aiplatform
```

Set `GCP_PROJECT` and `GCP_LOCATION` (or use `--project`, `--location` when calling `llm_evaluator`).
