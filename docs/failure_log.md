# Failure Log

**Project:** AIML-10 CP1  
**Purpose:** Record observed failures during development and testing

> **Note:** This log is populated after running the pipeline and tests. Entries below are templates/expected failures. Actual failures will be recorded with timestamps when observed.

---

## Expected Failure Scenarios

### F-001: No Official PDFs Available
- **Trigger:** `data/raw/official_pdfs/` is empty
- **Observed behavior:** Pipeline completes with 0 chunks; RAG returns safe responses for all queries
- **Expected:** System should gracefully handle missing documents
- **Resolution:** User must place official admission PDFs in the folder

### F-002: Out-of-Domain Query
- **Trigger:** User asks "What is the weather today?"
- **Expected behavior:** Intent classified as `out_of_domain`; returns message indicating question is outside scope
- **Status:** TO BE VERIFIED by running tests

### F-003: Ambiguous Query
- **Trigger:** User asks "Help me" or "Tell me about admission"
- **Expected behavior:** Intent classified as `ambiguous`; returns clarification prompt
- **Status:** TO BE VERIFIED by running tests

### F-004: Unsupported Policy Claim
- **Trigger:** User asks "Is it true that all students get free admission?"
- **Expected behavior:** System does NOT confirm the claim unless supported by documents; returns safe response
- **Status:** TO BE VERIFIED by running tests

### F-005: Missing Information in Documents
- **Trigger:** User asks about PhD in marine biology (not in admission circulars)
- **Expected behavior:** Low retrieval scores; safe response returned
- **Status:** TO BE VERIFIED by running tests

### F-006: BGE-M3 Model Unavailable
- **Trigger:** Network/resource constraints prevent model download
- **Expected behavior:** Graceful fallback to TF-IDF; clear error message logged
- **Status:** TO BE VERIFIED

---

## Observed Failures

> Run `python run_pipeline.py` and `pytest tests/ -v` to populate this section.

| # | Date | Component | Description | Severity | Resolution |
|---|---|---|---|---|---|
| | | | _No failures recorded yet — run pipeline and tests first_ | | |

---

## Failure Categories

- **INGESTION:** Document parsing failures
- **RETRIEVAL:** Relevant chunk not retrieved
- **INTENT:** Misclassification
- **GROUNDING:** Unsupported facts in answer
- **LATENCY:** Response time exceeded target
- **SYSTEM:** Runtime errors, dependency issues
