# Risk Register

**Project:** AIML-10 CP1

| # | Risk | Likelihood | Impact | Mitigation | Status |
|---|---|---|---|---|---|
| R-1 | **Hallucination**: LLM generates facts not in documents | High | Critical | Grounded answer generation; safe response when evidence insufficient; citation requirement | MITIGATED (mock LLM in CP1) |
| R-2 | **Outdated documents**: Official circulars change between years | Medium | High | Document version tracking; re-ingestion pipeline; provenance in chunk metadata | MITIGATED |
| R-3 | **Incorrect text extraction**: PDFs may have OCR errors or complex layouts | Medium | High | Using pdfplumber (handles complex PDFs); manual verification recommended | PARTIALLY MITIGATED |
| R-4 | **Language quality**: Hindi/regional language responses may be poor | High | Medium | CP1 focuses on English + limited Hindi; IndicTrans2 integration in CP2 | ACCEPTED (CP1) |
| R-5 | **Retrieval failure**: Relevant document not retrieved for valid query | Medium | High | Two retrieval approaches compared; configurable top-k; fallback safe response | MITIGATED |
| R-6 | **High latency**: Response time exceeds p95 target (3s) | Low (TF-IDF) / Medium (BGE-M3) | Medium | TF-IDF baseline is very fast; BGE-M3 uses CPU-compatible mode; latency monitoring | MITIGATED |
| R-7 | **Data leakage**: Similar questions in train and test sets | Medium | High | Template-group-based splitting; all similar questions in same partition | MITIGATED |
| R-8 | **Licensing issues**: Model or data licensing conflicts | Low | Medium | Using open-source models (BGE-M3: MIT); scikit-learn (BSD); documented in model_card.md | MONITORED |
| R-9 | **Privacy/security**: Personal data in queries | Low | High | No personal data stored; queries processed locally; no external API calls | MITIGATED |
| R-10 | **Unsupported questions**: User asks about topics not in documents | High | Medium | Out-of-domain intent detection; safe response mechanism; failure logging | MITIGATED |
| R-11 | **BGE-M3 model unavailable**: Network/resource constraints prevent model download | Medium | Medium | TF-IDF baseline works independently; modular design; clear error messages | MITIGATED |
| R-12 | **Official PDFs not available**: Missing authoritative documents | High | Critical | Clear README with instructions; pipeline works with sample data; metrics only valid with real docs | ACCEPTED — requires user action |
