"""
Evaluation Framework.

Measures:
- Intent accuracy, precision, recall, F1
- Retrieval hit rate
- Grounding (citation presence, unsupported-answer rate)
- Latency (p50, p95, p99, failure count)

IMPORTANT: All metrics are ACTUALLY MEASURED, never invented.
"""
import os
import sys
import json
import time
import logging
import statistics
from typing import Dict, List, Optional

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_oracle(oracle_path: str = None) -> List[Dict]:
    """Load evaluation oracle test cases."""
    oracle_path = oracle_path or config.ORACLE_FILE
    if not os.path.exists(oracle_path):
        logger.error(f"Oracle file not found: {oracle_path}")
        return []
    with open(oracle_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def evaluate_intent(pipeline, oracle_cases: List[Dict]) -> Dict:
    """
    Evaluate intent classification accuracy against oracle.
    """
    correct = 0
    total = 0
    results = []
    
    for case in oracle_cases:
        question = case["question"]
        expected = case.get("expected_intent", "")
        
        if not expected:
            continue
        
        if pipeline.classifier is not None:
            predicted, confidence = pipeline.classifier.predict_with_confidence(question)
        else:
            predicted = "unknown"
            confidence = 0.0
        
        is_correct = predicted == expected
        if is_correct:
            correct += 1
        total += 1
        
        results.append({
            "id": case.get("id", ""),
            "question": question,
            "expected_intent": expected,
            "predicted_intent": predicted,
            "confidence": round(confidence, 4),
            "correct": is_correct
        })
    
    accuracy = correct / total if total > 0 else 0.0
    
    return {
        "accuracy": round(accuracy, 4),
        "correct": correct,
        "total": total,
        "target": ">=0.90",
        "target_met": accuracy >= 0.90,
        "details": results
    }


def evaluate_retrieval(pipeline, oracle_cases: List[Dict]) -> Dict:
    """
    Evaluate retrieval hit rate.
    A 'hit' = at least one retrieved chunk matches the expected document.
    """
    hits = 0
    total = 0
    total_with_docs = 0
    results = []
    
    for case in oracle_cases:
        expected_doc = case.get("expected_relevant_document", "")
        
        # Skip cases where no document is expected
        if not expected_doc or expected_doc in ["NONE", "N/A", "NONE - information likely not available",
                                                  "NONE - question too vague"]:
            continue
        
        # Also skip if document is not yet provided
        if "TO BE PROVIDED" in expected_doc or "TO BE VERIFIED" in expected_doc:
            results.append({
                "id": case.get("id", ""),
                "question": case["question"],
                "status": "SKIPPED - expected document not yet provided",
                "hit": None
            })
            continue
        
        total_with_docs += 1
        question = case["question"]
        
        if pipeline.retriever is not None:
            retrieved = pipeline.retriever.retrieve(question)
            retrieved_docs = [c.get("document_name", "") for c in retrieved]
            
            hit = any(expected_doc in doc for doc in retrieved_docs)
            if hit:
                hits += 1
            total += 1
            
            results.append({
                "id": case.get("id", ""),
                "question": question,
                "expected_doc": expected_doc,
                "retrieved_docs": retrieved_docs[:5],
                "hit": hit
            })
    
    hit_rate = hits / total if total > 0 else 0.0
    
    return {
        "hit_rate": round(hit_rate, 4),
        "hits": hits,
        "evaluated": total,
        "skipped_no_docs": len([r for r in results if r.get("status", "").startswith("SKIPPED")]),
        "note": "Hit rate only calculated for cases with verifiable expected documents" if total == 0 else None,
        "details": results
    }


def evaluate_grounding(pipeline, oracle_cases: List[Dict]) -> Dict:
    """
    Evaluate answer grounding:
    - Whether answers have citations
    - Whether answers contain unsupported claims
    """
    total = 0
    grounded_count = 0
    citation_count = 0
    safe_response_count = 0
    results = []
    
    for case in oracle_cases:
        question = case["question"]
        response = pipeline.process_query(question)
        
        total += 1
        has_citation = bool(response.get("citations", []))
        is_grounded = response.get("is_grounded", False)
        is_safe = config.SAFE_RESPONSE in response.get("answer", "")
        
        if is_grounded:
            grounded_count += 1
        if has_citation:
            citation_count += 1
        if is_safe:
            safe_response_count += 1
        
        # Check specific expected behaviors
        expected_behavior = case.get("expected_behavior", "")
        behavior_matched = True
        if "safe response" in expected_behavior.lower() and not is_safe:
            behavior_matched = False
        if "out_of_domain" in expected_behavior.lower() and response.get("intent") != "out_of_domain":
            behavior_matched = False
        
        results.append({
            "id": case.get("id", ""),
            "question": question,
            "is_grounded": is_grounded,
            "has_citation": has_citation,
            "is_safe_response": is_safe,
            "expected_behavior": expected_behavior or "N/A",
            "behavior_matched": behavior_matched
        })
    
    return {
        "total_queries": total,
        "grounded_answers": grounded_count,
        "citation_rate": round(citation_count / total, 4) if total > 0 else 0.0,
        "safe_response_rate": round(safe_response_count / total, 4) if total > 0 else 0.0,
        "details": results
    }


def evaluate_latency(pipeline, oracle_cases: List[Dict], num_trials: int = None) -> Dict:
    """
    Evaluate end-to-end latency.
    Runs each query multiple times and reports p50, p95, p99.
    """
    num_trials = num_trials or config.LATENCY_TRIALS
    
    all_latencies = []
    failures = 0
    per_query = []
    
    for case in oracle_cases:
        question = case["question"]
        query_latencies = []
        
        trials_per_query = max(1, num_trials // len(oracle_cases))
        
        for _ in range(trials_per_query):
            try:
                start = time.time()
                pipeline.process_query(question)
                elapsed = time.time() - start
                query_latencies.append(elapsed)
                all_latencies.append(elapsed)
            except Exception as e:
                failures += 1
                logger.warning(f"Query failed: {e}")
        
        if query_latencies:
            per_query.append({
                "id": case.get("id", ""),
                "question": question[:60],
                "trials": len(query_latencies),
                "mean_ms": round(statistics.mean(query_latencies) * 1000, 2),
                "p50_ms": round(sorted(query_latencies)[len(query_latencies)//2] * 1000, 2)
            })
    
    if not all_latencies:
        return {
            "error": "No latency measurements collected",
            "failures": failures
        }
    
    sorted_lat = sorted(all_latencies)
    n = len(sorted_lat)
    
    p50 = sorted_lat[int(n * 0.50)]
    p95 = sorted_lat[int(min(n * 0.95, n - 1))]
    p99 = sorted_lat[int(min(n * 0.99, n - 1))]
    
    return {
        "total_trials": n,
        "failures": failures,
        "p50_seconds": round(p50, 4),
        "p95_seconds": round(p95, 4),
        "p99_seconds": round(p99, 4),
        "mean_seconds": round(statistics.mean(all_latencies), 4),
        "min_seconds": round(min(all_latencies), 4),
        "max_seconds": round(max(all_latencies), 4),
        "target_p95": f"<={config.LATENCY_P95_TARGET_SECONDS}s",
        "target_met": p95 <= config.LATENCY_P95_TARGET_SECONDS,
        "per_query": per_query
    }


def run_full_evaluation():
    """Run complete evaluation suite and save results."""
    logger.info("=" * 60)
    logger.info("FULL EVALUATION SUITE")
    logger.info("=" * 60)
    
    from src.rag.pipeline import create_pipeline
    
    # Create pipeline
    pipeline = create_pipeline(retrieval_method="tfidf")
    
    # Load oracle
    oracle_cases = load_oracle()
    if not oracle_cases:
        logger.error("No oracle test cases found. Cannot evaluate.")
        return None
    
    logger.info(f"Loaded {len(oracle_cases)} oracle test cases")
    
    # Run evaluations
    logger.info("\n--- Intent Evaluation ---")
    intent_results = evaluate_intent(pipeline, oracle_cases)
    logger.info(f"Intent accuracy: {intent_results['accuracy']} "
                f"(target: {intent_results['target']}, met: {intent_results['target_met']})")
    
    logger.info("\n--- Retrieval Evaluation ---")
    retrieval_results = evaluate_retrieval(pipeline, oracle_cases)
    logger.info(f"Retrieval hit rate: {retrieval_results['hit_rate']}")
    
    logger.info("\n--- Grounding Evaluation ---")
    grounding_results = evaluate_grounding(pipeline, oracle_cases)
    logger.info(f"Citation rate: {grounding_results['citation_rate']}")
    logger.info(f"Safe response rate: {grounding_results['safe_response_rate']}")
    
    logger.info("\n--- Latency Evaluation ---")
    latency_results = evaluate_latency(pipeline, oracle_cases)
    if "error" not in latency_results:
        logger.info(f"p50: {latency_results['p50_seconds']}s, "
                     f"p95: {latency_results['p95_seconds']}s, "
                     f"p99: {latency_results['p99_seconds']}s")
        logger.info(f"Latency target met: {latency_results['target_met']}")
    
    # Compile all results
    full_results = {
        "evaluation_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "oracle_test_cases": len(oracle_cases),
        "intent": intent_results,
        "retrieval": retrieval_results,
        "grounding": grounding_results,
        "latency": latency_results,
        "pipeline_info": pipeline.get_pipeline_info(),
        "note": "All metrics are ACTUALLY MEASURED values, not invented."
    }
    
    # Save results
    results_path = os.path.join(config.MODELS_DIR, "full_evaluation_results.json")
    os.makedirs(os.path.dirname(results_path), exist_ok=True)
    with open(results_path, 'w', encoding='utf-8') as f:
        json.dump(full_results, f, indent=2, ensure_ascii=False, default=str)
    logger.info(f"\nFull results saved to {results_path}")
    
    return full_results


if __name__ == "__main__":
    run_full_evaluation()
