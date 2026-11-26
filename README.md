# Multilingual Admission-Assistance Chatbot for Technical Education

**Project ID:** AIML-10  
**SIH Problem:** SIH1631  
**Upstream Problem Issuer:** Department of Technical Education, Government of Rajasthan  
**Scope:** CP1 (Semester VII) — Capstone Project I

---

## CP1 Scope

This repository implements **CP1 objectives only**:

- **O1:** Document ingestion + intent dataset + baseline NLU/retrieval module (BGE-M3)
- **O2:** Retrieval-augmented answering grounded in official admission circulars with citations

### What is NOT included (CP2)

❌ IndicTrans2 multilingual translation pipeline  
❌ Long-circular summarisation  
❌ WhatsApp integration  
❌ Admin analytics dashboard  
❌ Sentiment routing  
❌ Production deployment  

---

## Architecture

```
User Question
      │
      ▼
Intent Detection (TF-IDF + Logistic Regression)
      │
      ▼
Query Processing
      │
      ▼
Retriever (TF-IDF baseline OR BGE-M3 + FAISS)
      │
      ▼
Top-K Relevant Chunks
      │
      ▼
Answer Generation (LLM interface — mock for CP1)
      │
      ▼
Grounded Answer + Citations
      [Source: document.pdf, Page X]
```

---

## Folder Structure

```
admission-chatbot/
│
├── app.py                    # Streamlit demo UI
├── README.md                 # This file
├── requirements.txt          # Pinned dependencies
├── run_pipeline.py           # One-command reproducibility script
├── config.py                 # Configuration & environment variables
│
├── data/
│   ├── raw/
│   │   └── official_pdfs/    # Place official admission PDFs here
│   ├── processed/
│   │   └── chunks.json       # Processed document chunks
│   ├── intents/
│   │   ├── train.csv
│   │   ├── validation.csv
│   │   └── test.csv
│   └── evaluation/
│       └── oracle.json       # Independent evaluation oracle
│
├── models/                   # Saved classifier models
├── vector_store/             # FAISS indexes
│
├── src/
│   ├── ingestion/            # PDF processing & chunking
│   ├── retrieval/            # TF-IDF & BGE-M3 retrievers
│   ├── intent/               # Intent classifier
│   ├── rag/                  # RAG pipeline & LLM interface
│   └── evaluation/           # Evaluation framework
│
├── tests/                    # Pytest fixtures
│
└── docs/                     # Documentation
```

---

## Installation

```bash
# 1. Create virtual environment (recommended)
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux/Mac

# 2. Install dependencies
pip install -r requirements.txt
```

---

## How to Add Official PDFs

1. Obtain official admission circulars/documents from the Department of Technical Education, Government of Rajasthan
2. Place PDF files in: `data/raw/official_pdfs/`
3. Run the ingestion pipeline (see below)

> **IMPORTANT:** The RAG system uses these documents as its authoritative knowledge base. Do not use unofficial sources.

---

## How to Run

### Full Pipeline (one command)

```bash
python run_pipeline.py
```

This will:
1. Process documents from `data/raw/official_pdfs/`
2. Build TF-IDF and FAISS retrieval indexes
3. Train intent classifier
4. Run evaluation
5. Generate result files

### Individual Components

```bash
# Document ingestion only
python -m src.ingestion.pdf_processor

# Train intent classifier only
python -m src.intent.classifier

# Run evaluation only
python -m src.evaluation.evaluator

# Run Streamlit demo
streamlit run app.py
```

### Run Tests

```bash
pytest tests/ -v
```

---

## Expected Outputs

| Output | Location |
|---|---|
| Processed chunks | `data/processed/chunks.json` |
| TF-IDF index | Built in memory at runtime |
| FAISS index | `vector_store/faiss_index/` |
| Trained classifier | `models/intent_classifier.pkl` |
| Evaluation results | `models/evaluation_results.json` |
| Confusion matrix | `models/confusion_matrix.png` |

---

## Known Limitations

1. **LLM:** CP1 uses a template-based mock LLM interface. Real LLM (Llama-3/Gemma/OpenHathi via llama.cpp) integration is modular and ready for CP2.
2. **Languages:** Dataset includes English and limited Hindi examples. Full multilingual support (IndicTrans2) is CP2 scope.
3. **Documents:** System quality depends entirely on the official PDFs provided. Without real documents, the system operates on sample data.
4. **Accuracy:** Intent accuracy target is ≥90%. Actual measured accuracy is reported in `docs/resource_profile.md`.

---

## CP1 vs CP2 Boundary

| Feature | CP1 | CP2 |
|---|---|---|
| Document ingestion | ✅ | — |
| TF-IDF retrieval | ✅ | — |
| BGE-M3 + FAISS retrieval | ✅ | — |
| Intent classification | ✅ | — |
| RAG with citations | ✅ | — |
| Evaluation framework | ✅ | — |
| Mock LLM interface | ✅ | → Real LLM |
| Multilingual (IndicTrans2) | ❌ | ✅ |
| WhatsApp interface | ❌ | ✅ |
| Admin dashboard | ❌ | ✅ |
| Sentiment routing | ❌ | ✅ |
| Production deployment | ❌ | ✅ |
