# memory-1

Kaggle Docs QA: Fine-tuning Gemma + RAG + ColBERT + Evaluation.

Extracted from the [Kaggle notebook](https://www.kaggle.com/code/joanfihu/kaggle-docs-qa-with-gemma) for the "Data Assistants For Kaggle Developers Using Gemma" competition.

## Features

- **Data**: Load scraped Kaggle docs and QA pairs; chunk for pretraining and instruction tuning
- **Models**: Gemma 2B instruction-tuned with LoRA (KerasNLP)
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

## GPU

Gemma 2B fine-tuning needs ~9GB+ GPU memory. BERT embeddings can run on CPU.

## Running on Kaggle

Kaggle offers ~30 hours/week free GPU (P100 or T4). The config auto-detects Kaggle and sets paths.

### Publishing the package

```bash
pip install kaggle
# Configure ~/.kaggle/kaggle.json with your API key

./scripts/push_to_kaggle.sh memory-1 "update"
```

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
