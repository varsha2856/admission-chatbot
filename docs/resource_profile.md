# Resource Profile

**Project:** AIML-10 CP1  
**Purpose:** Record measured resource and performance results

> **IMPORTANT:** All values in this document must be ACTUALLY MEASURED.  
> Do not invent hardware specifications or performance numbers.  
> Run `python run_pipeline.py` to populate measured values.

---

## Hardware

| Property | Value |
|---|---|
| CPU | TO BE MEASURED (run `python -c "import platform; print(platform.processor())"`) |
| RAM | TO BE MEASURED |
| GPU | NOT USED (CPU-only for CP1) |
| OS | Windows |
| Python | 3.12.6 |

---

## Model Sizes

| Model | Size | Notes |
|---|---|---|
| Intent classifier (TF-IDF + LogReg) | TO BE MEASURED (after training) | ~KB range |
| TF-IDF vectorizer | TO BE MEASURED | ~KB range |
| BGE-M3 embedding model | ~2 GB (if downloaded) | TO BE VERIFIED |
| FAISS index | TO BE MEASURED (after building) | Depends on corpus size |

---

## Performance Metrics

> Populate after running evaluation (`python run_pipeline.py`)

### Intent Classification

| Metric | Value |
|---|---|
| Accuracy | TO BE MEASURED |
| Precision (weighted) | TO BE MEASURED |
| Recall (weighted) | TO BE MEASURED |
| F1 (weighted) | TO BE MEASURED |
| Target (≥0.90) met? | TO BE MEASURED |

### Retrieval Latency

| Metric | TF-IDF | BGE-M3 |
|---|---|---|
| p50 | TO BE MEASURED | TO BE MEASURED |
| p95 | TO BE MEASURED | TO BE MEASURED |
| p99 | TO BE MEASURED | TO BE MEASURED |
| Target (p95 ≤3s) met? | TO BE MEASURED | TO BE MEASURED |

### End-to-End Latency

| Metric | Value |
|---|---|
| p50 | TO BE MEASURED |
| p95 | TO BE MEASURED |
| p99 | TO BE MEASURED |
| Failure count | TO BE MEASURED |
| Number of test cases | TO BE MEASURED |

### Vector Index

| Property | Value |
|---|---|
| Number of chunks | TO BE MEASURED |
| Embedding dimension | TO BE MEASURED (BGE-M3: expected 1024) |
| Index type | FAISS IndexFlatIP |

---

## How to Populate This Document

```bash
# Run the full pipeline to generate measurements
python run_pipeline.py

# Results are saved to:
# - models/evaluation_results.json (intent metrics)
# - models/full_evaluation_results.json (full evaluation)
# - models/pipeline_summary.json (summary)
```
