# Architecture Decision: TF-IDF vs BGE-M3 + FAISS

**Project:** AIML-10 CP1  
**Decision:** Retrieval approach selection  
**Date:** TO BE UPDATED after evaluation

## Context

CP1 O2 requires comparison of at least two feasible retrieval approaches. This document compares:
- **Approach A:** TF-IDF + Cosine Similarity
- **Approach B:** BGE-M3 Embeddings + FAISS

## Comparison

| Criterion | TF-IDF + Cosine | BGE-M3 + FAISS |
|---|---|---|
| **Setup complexity** | Very low (scikit-learn only) | High (requires model download ~2GB) |
| **Model download** | None | ~2GB (BAAI/bge-m3) |
| **Index build time** | Very fast (<1s for small corpus) | Slow (depends on corpus size, ~seconds to minutes) |
| **Query latency** | Very fast (<10ms) | Moderate (50-200ms depending on hardware) |
| **Memory usage** | Low (~MBs) | High (~GBs for model + embeddings) |
| **Semantic understanding** | None (keyword matching) | Yes (dense embeddings capture meaning) |
| **Synonym handling** | Poor | Good |
| **Multilingual** | Limited | Excellent (100+ languages) |
| **Paraphrase handling** | Poor | Good |
| **GPU required** | No | No (CPU fallback available, but slower) |
| **Reproducibility** | Fully deterministic | Deterministic with fixed seed |
| **Offline capable** | Yes | Yes (after initial model download) |

## Trade-offs

### TF-IDF Advantages
- Zero external dependencies beyond scikit-learn
- Instant setup, no model downloads
- Very fast and predictable latency
- Excellent for exact keyword matching
- Works well when queries use the same terminology as documents

### BGE-M3 Advantages
- Understands semantic meaning of queries
- Handles synonyms and paraphrases naturally
- Multilingual by design — critical for this project's multilingual goals
- Better for diverse user phrasings
- Higher retrieval quality for complex queries

## Measured Results

> **TO BE UPDATED:** Run `python run_pipeline.py` to generate actual measurements.  
> Results will be populated from `models/full_evaluation_results.json`.

| Metric | TF-IDF | BGE-M3 + FAISS |
|---|---|---|
| Retrieval hit rate | TO BE MEASURED | TO BE MEASURED |
| Average query latency | TO BE MEASURED | TO BE MEASURED |
| p95 latency | TO BE MEASURED | TO BE MEASURED |
| Memory usage | TO BE MEASURED | TO BE MEASURED |

## Decision

> **NO WINNER DECLARED** until measured results are available.

The decision depends on:
1. Whether BGE-M3 can be loaded in the available environment
2. Actual measured retrieval quality on the official document corpus
3. Latency requirements (p95 ≤ 3 seconds)

### Recommendation (Preliminary)
- Use **TF-IDF** as the reliable baseline that always works
- Use **BGE-M3** when available for better semantic retrieval
- The modular design supports switching between them via `RETRIEVAL_METHOD` config

## Architecture Decision Record

- **Status:** PENDING MEASUREMENT
- **Decision makers:** Project team
- **Date:** TO BE UPDATED
- **Consequences:** The chosen retrieval method affects the quality of RAG answers and the latency profile
