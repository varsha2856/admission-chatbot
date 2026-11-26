# CP1 Requirements

**Project:** AIML-10 — Multilingual Admission-Assistance Chatbot for Technical Education  
**Scope:** CP1 (Semester VII)  
**Source:** Project specification (cap-portal.pdf)

## Functional Requirements (CP1 Scope)

| ID | Requirement | CP1 Scope | Implementation |
|---|---|---|---|
| FR-1 | Ingest official admission circulars/documents; validate version, provenance, schema | ✅ Full | `src/ingestion/pdf_processor.py` |
| FR-2 | Reproduce "Retrieval-augmented answering grounded in official circulars with citation" through a one-command, one-protocol reference path with an independent expected-result oracle | ✅ Full | `src/rag/pipeline.py`, `data/evaluation/oracle.json` |
| FR-5 | Implement and verify LLM (Llama-3 / Gemma / OpenHathi) and its input, output, error, configuration and telemetry contracts | ⚠️ Partial | Mock LLM interface in CP1; real LLM for CP2 |

### CP2-only FRs (NOT implemented)
- FR-3: Multilingual support (IndicTrans2) and long-circular summarisation
- FR-4: Admin analytics dashboard and web/WhatsApp interface with guardrails
- FR-6: Complete demonstrable integrated system
- FR-7: Failure detection and recovery

## Non-Functional Requirements

| ID | Requirement | CP1 Scope | Implementation |
|---|---|---|---|
| NFR-1 | Performance: meet KPI targets (AC-1, AC-4) | ✅ Measured | `src/evaluation/evaluator.py` |
| NFR-2 | Reliability: pass mandatory negative tests | ⚠️ Partial | Basic safe response handling |
| NFR-3 | Domain assurance: model quality by condition | ⚠️ Partial | Intent-wise evaluation |
| NFR-4 | Evidence quality: prevent leakage, preserve reproducibility | ✅ Full | Leakage-resistant split, seed control |
| NFR-5 | Maintainability: version control, tests, documented interfaces | ✅ Full | pytest, requirements.txt |
| NFR-6 | Operability: logs, health indicators, recovery | ⚠️ Partial | Logging implemented |

## KPI Targets (from Project Specification)

| KPI | Measure | Target | Direction |
|---|---|---|---|
| KPI-1 | Intent accuracy | ≥90% | Higher is better |
| KPI-2 | Retrieval hit-rate | ≥O2 reference +3pp or within 1pp | Higher is better |
| KPI-3 | Faithfulness/grounding | ≥O2 reference +3pp | Higher is better |
| KPI-4 | CPU latency | p95 ≤3s | Lower is better |

## Acceptance Conditions

| ID | Condition | CP1 Status |
|---|---|---|
| AC-1 | Representative operation: load-test answer accuracy, grounding, latency on real queries | TO BE MEASURED |
| AC-2 | Boundary and failure operation: hallucination control, doc grounding | IMPLEMENTED (basic) |
| AC-3 | Independent acceptance evidence: leakage-resistant held-out partition | IMPLEMENTED |
| AC-4 | Frozen resource envelope: same tools and workload for comparison | IMPLEMENTED |
