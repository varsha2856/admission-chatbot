# Model Card

**Project:** AIML-10 CP1  
**Models:** Intent Classifier, TF-IDF Retriever, BGE-M3 Retriever, LLM Interface

---

## 1. Intent Classifier

### Model
- **Type:** TF-IDF + Logistic Regression
- **Library:** scikit-learn
- **Vectorizer:** TfidfVectorizer (max_features=5000, ngram_range=(1,2), sublinear_tf=True)
- **Classifier:** LogisticRegression (multi_class='multinomial', solver='lbfgs', max_iter=1000)

### Purpose
Classify user queries into 14 admission-related intent categories to route them appropriately in the RAG pipeline.

### Inputs
- Text string (user question)

### Outputs
- Predicted intent label (string)
- Confidence score (float, 0-1)

### Limitations
- Simple baseline — no deep learning or contextual understanding
- Limited multilingual capability (TF-IDF is language-agnostic but weak on non-English)
- Small training set may not cover all query phrasings
- Hindi text handling is basic (no specialized tokenization)

### Language Limitations
- **Supported:** English (primary), Hindi (limited)
- **Not supported:** Other Indian languages (Rajasthani, Gujarati, etc.)
- Full multilingual support via IndicTrans2 is CP2 scope

### Intended Use
- CP1 prototype intent classification for admission queries
- Academic evaluation and demonstration

### Non-Intended Use
- Production deployment without real LLM and proper evaluation
- Handling sensitive personal data
- Making binding admission decisions

---

## 2. TF-IDF Retriever

### Model
- **Type:** TF-IDF Vectorization + Cosine Similarity
- **Library:** scikit-learn

### Purpose
Retrieve relevant document chunks for a given query using keyword-based matching.

### Inputs
- Query text (string)
- Top-k parameter (int)

### Outputs
- List of ranked document chunks with similarity scores

### Limitations
- No semantic understanding — only keyword overlap
- Cannot handle synonyms or paraphrases
- Limited multilingual support

---

## 3. BGE-M3 Retriever

### Model
- **Type:** Dense embedding retrieval
- **Base model:** BAAI/bge-m3
- **Index:** FAISS (IndexFlatIP)
- **License:** MIT (BGE-M3)

### Purpose
Semantic retrieval of document chunks using dense embeddings.

### Inputs
- Query text (string)

### Outputs
- List of ranked document chunks with cosine similarity scores

### Limitations
- Requires ~2GB model download
- Higher latency than TF-IDF
- Higher memory usage
- CPU-only mode may be slow for large corpora

---

## 4. LLM Interface (CP1: Mock)

### Model
- **Type:** Template-based mock (CP1 only)
- **Is Real LLM:** No

### Purpose
Placeholder for real LLM integration. Generates answers by extracting text from retrieved chunks and formatting with citations.

### Limitations
- **NOT a real language model** — does not understand or reason about text
- Cannot generate fluent, natural-language answers
- Simply extracts and formats text from retrieved chunks

### Planned Upgrade (CP2)
- Llama-3 / Gemma / OpenHathi via llama.cpp (quantized, CPU)
- The `BaseLLM` interface is designed for easy swapping
