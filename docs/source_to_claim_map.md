# Source-to-Claim Map

**Project:** AIML-10 — Multilingual Admission-Assistance Chatbot for Technical Education  
**Scope:** CP1 (Semester VII)

This document maps project claims and requirements to their evidence sources.

| # | Claim / Requirement | Source | Evidence Location | Status |
|---|---|---|---|---|
| 1 | Problem statement: prospective students flood technical-education departments with repetitive admission queries | Smart India Hackathon 2024 · SIH1631 · Dept. of Technical Education, Govt. of Rajasthan | Project specification (cap-portal.pdf), Page 2 | VERIFIED |
| 2 | CP1 O1: Build document-ingestion + intent dataset + baseline NLU/retrieval (BGE-M3) | Project specification | cap-portal.pdf, Page 5 | VERIFIED |
| 3 | CP1 O2: Implement RAG grounded in official circulars with citation | Project specification | cap-portal.pdf, Page 5 | VERIFIED |
| 4 | Intent accuracy target ≥90% | Project specification, KPI-1 | cap-portal.pdf, Page 9 | VERIFIED |
| 5 | CPU latency target p95 ≤3 seconds | Project specification, KPI-4 | cap-portal.pdf, Page 9 | VERIFIED |
| 6 | Compare at least two retrieval approaches | Project specification, O2 | cap-portal.pdf, Page 5 | VERIFIED |
| 7 | Use BGE-M3 embeddings | Project specification, Principal Tools | cap-portal.pdf, Page 7 | VERIFIED |
| 8 | Use Llama-3 / Gemma / OpenHathi | Project specification, Principal Tools | cap-portal.pdf, Page 7 | VERIFIED (CP1 uses mock; real LLM for CP2) |
| 9 | Official admission circulars/documents are primary evidence | Project specification | cap-portal.pdf, Page 12 | VERIFIED |
| 10 | Intent dataset created for this project | Project-created data | `data/intents/` | NOT AN OFFICIAL DATASET |
| 11 | Evaluation oracle is independent of RAG output | Project requirement | `data/evaluation/oracle.json` | VERIFIED — manually created |
| 12 | Leakage-resistant data split | Project requirement | `docs/data_card.md` | IMPLEMENTED |
| 13 | Measured metrics are actual, not invented | Project requirement | `models/evaluation_results.json` | VERIFIED — computed by code |

## Notes

- All claims about official documents (admission circulars) depend on the actual PDFs being placed in `data/raw/official_pdfs/`
- Performance metrics are only valid when measured against the actual documents
- The intent dataset is project-created and clearly marked as such
