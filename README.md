# Retrieval-Augmented Generation (RAG) System over a Document Set

Course: **Analysis of Unstructured Data**

## Project Description

A RAG system that answers questions over a set of documents. It compares classical retrieval baselines (BM25, TF-IDF) with dense retrieval (FAISS + sentence-transformers) combined with a pretrained LLM reader (`google/flan-t5-base`).

## Repository Structure

```text
rag-AUD-project/
│
├── configs/
│   └── config.yaml          # Hyperparameters (chunk size, overlap, top-k, model names)
│
├── data/
│   ├── interim/             # Intermediate text data after cleaning and pre-processing
│   ├── processed/           # Processed features, chunk metadata, serialized data
│   └── raw/                 # Original document corpus (PDF, txt, md) — excluded from Git
│
├── models/                  # FAISS index files, vector DBs, local model weights — excluded from Git
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_rag_pipeline.ipynb
│   ├── 03_evaluation_metrics.ipynb
│   ├── 04_interpretability_and_errors.ipynb
│   └── 05_chunking_and_retrieval_tests.ipynb
├── reports/
│   └── figures/
│
├── src/
│   ├── data.py              # Loading raw documents and cleaning text
│   ├── features.py          # Text chunking and embeddings (sentence-transformers)
│   ├── models.py            # FAISS index management and LLM reader
│   └── train.py             # Orchestration: loading, embedding, indexing, saving
│
├── .gitignore
├── README.md
└── requirements.txt
```

## Setup & Usage

### 1. Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Prepare data and vector index

- Place the raw PDFs (`ch2_3.pdf`, `ch2_3_key_terms.pdf`) in `data/raw/` and `sum_rev_2_3.pdf` in `data/interim/`.
- Run the data loading section of `notebooks/01_data_exploration.ipynb` to generate `data/interim/v1` and `data/interim/v2`.
- Build the local FAISS index and document chunks:

```bash
python -m src.train
```

### 3. Run the RAG pipeline

Open and execute `notebooks/02_rag_pipeline.ipynb` to compare BM25 and TF-IDF baselines with dense FAISS retrieval plus the `google/flan-t5-base` reader.

## Experiment Tracking (MLflow)

MLflow logs RAG hyperparameters (`variant`, `chunk_size`, `chunk_overlap`, `top_k`, embedding and LLM model names), retrieval similarity scores, and sample generated answers.

- **Database & artifacts:** stored locally in `mlflow.db` and `mlruns/` (excluded from Git via `.gitignore`).
- **Viewing results:** launch the tracking UI from the project root:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Then open <http://localhost:5000> in your browser.