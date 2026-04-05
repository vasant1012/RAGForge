# 🔥 RAGForge

## Production-Ready Local LLM Retrieval-Augmented Generation (RAG) System

A modular, production-oriented RAG system using **local LLMs (Ollama)**, **FAISS-based retrieval**, and **cross-encoder reranking**, with built-in evaluation and MLOps-ready design.

---

## ❓ Why RAGForge?

Most RAG implementations are limited to basic retrieval + generation and lack:

* Robust retrieval strategies
* Reranking layers for precision
* Evaluation frameworks
* Production-ready modular design

**RAGForge addresses these gaps** by providing:

* Local LLM execution (no API dependency)
* Persistent vector storage (FAISS)
* Cross-encoder reranking for improved relevance
* Evaluation pipeline (semantic similarity + precision@k)
* Clean, extensible architecture aligned with MLOps practices

---

## 🧠 Architecture

```
User Query
   ↓
Embedding (SentenceTransformers)
   ↓
Vector Retrieval (FAISS)
   ↓
Reranking (Cross-Encoder)
   ↓
Context Assembly
   ↓
Local LLM (Ollama)
   ↓
Final Answer
```

---

## 📂 Project Structure

```
ragforge/
├── data/
│   ├── raw/                 # Input documents (PDF/TXT)
│   ├── processed/           # Stored chunks
│   ├── index/               # FAISS index files
│   └── eval/                # Evaluation dataset
│
├── src/
│   ├── config.py
│   ├── ingestion.py         # PDF/TXT loading + chunking
│   ├── embedding.py         # Vector store (FAISS + persistence)
│   ├── retrieval.py         # Retrieval logic (extendable)
│   ├── reranker.py          # Cross-encoder reranking
│   ├── generator.py         # Local LLM (Ollama)
│   ├── pipeline.py          # End-to-end orchestration
│   ├── evaluation.py        # Metrics + evaluation
│   └── logger.py
│
├── app/
│   ├── api.py               # FastAPI (optional)
│   └── ui_dash.py           # Dash UI
│
├── experiments/
│   └── run_experiments.py   # Benchmarking & experiments
│
├── requirements.txt
└── README.md
```

---

## ⚙️ Setup Instructions

### 1. Clone Repository

```
git clone <your-repo-url>
cd ragforge
```

---

### 2. Install Dependencies

```
pip install -r requirements.txt
```

---

### 3. Install and Run Local LLM (Ollama)

Install:

```
curl -fsSL https://ollama.com/install.sh | sh
```

Start service:

```
ollama serve
```

Pull model:

```
ollama pull mistral
```

---

## ▶️ Running the Pipeline

### Step 1 — Build Index (First Run)

```
from src.pipeline import RAGPipeline

pipeline = RAGPipeline()
pipeline.build("data/raw/sample.pdf")
```

This will:

* Parse document
* Chunk text
* Generate embeddings
* Build FAISS index
* Save index locally

---

### Step 2 — Query

```
answer, context = pipeline.query("What is Retrieval-Augmented Generation?")
print(answer)
```

---

### Step 3 — Load Existing Index (Fast Startup)

```
pipeline = RAGPipeline()
pipeline.load()

answer, context = pipeline.query("Explain FAISS")
```

---

## 💾 Persistence (Local Storage)

RAGForge stores:

* Chunked documents → `data/processed/chunks.json`
* FAISS index → `data/index/faiss_index.index`
* Text mappings → `data/index/faiss_index_texts.pkl`

This enables:

* Fast reload (no recomputation)
* Reproducibility
* Debugging

---

## 📊 Evaluation Framework

### Example Dataset (`data/eval/eval_set.json`)

```
[
  {
    "query": "What is RAG?",
    "ground_truth": "retrieval augmented generation"
  }
]
```

---

### Run Evaluation

```
python experiments/run_experiments.py
```

---

### Metrics

* Semantic Similarity (embedding-based)
* Precision@K (retrieval quality)

---

## 🧩 Key Features

### 📄 Document Processing

* PDF + TXT ingestion
* Recursive chunking with overlap

### 🔍 Retrieval

* FAISS-based semantic search
* Extensible to hybrid retrieval (BM25 + vector)

### 🏆 Ranking

* Cross-encoder reranker for improved precision

### 🤖 Local LLM

* Ollama integration (Mistral / Llama3)
* Fully offline capable

### 💾 Storage

* Persistent chunks + vector index
* Fast reload without recomputation

### 📊 Evaluation

* Modular evaluation pipeline
* Experiment-ready benchmarking

---

## 🖥️ Dash UI (Optional)

Run:

```
python app/ui_dash.py
```

Open:

```
http://127.0.0.1:8050/
```

---

## 🎬 Example

**Query**

> What is RAG?

**Answer**

> Retrieval-Augmented Generation (RAG) combines retrieval systems with generative models...

**Retrieved Context**

* Chunk 1...
* Chunk 2...

---

## ⭐ Key Differentiators

* Fully local (no API dependency)
* Modular, production-aligned architecture
* Evaluation-first design
* Reranking for high-precision retrieval
* Easily extensible to LLMOps workflows

---

## 🧠 Design Philosophy

RAGForge is designed to bridge the gap between **prototype LLM apps** and **production-grade AI systems** by focusing on:

* Retrieval quality over model size
* Measurable evaluation over intuition
* Modular architecture over monolithic scripts

---

## 🚧 Future Enhancements

* Hybrid retrieval (BM25 + vector fusion)
* Metadata-based filtering (page/source-level)
* Query rewriting (multi-query RAG)
* LLM-as-judge evaluation
* MLflow integration for experiment tracking
* Incremental indexing

---

## ⚠️ Known Limitations

* Single-node FAISS (not distributed)
* Basic evaluation dataset
* No caching layer (yet)

---

## 🧪 Use Cases

* Document Q&A systems
* Knowledge base assistants
* Resume screening systems
* Enterprise search platforms

---

## 🏷️ Tech Stack

* Python
* FAISS
* SentenceTransformers
* Ollama (Local LLM)
* Dash / FastAPI
* scikit-learn

---

## 🤝 Contribution

Contributions, issues, and feature requests are welcome.

---

## 📄 License

Apache License 2.0.
