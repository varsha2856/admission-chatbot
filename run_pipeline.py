"""
One-command reproducibility script for AIML-10 CP1.

Run: python run_pipeline.py

This will:
1. Process documents from data/raw/official_pdfs/
2. Generate intent dataset
3. Train intent classifier
4. Build retrieval indexes
5. Run evaluation
6. Generate result files
"""
import os
import sys
import time
import json
import logging
import random
import numpy as np

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config

# Set random seeds for reproducibility
random.seed(config.RANDOM_SEED)
np.random.seed(config.RANDOM_SEED)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)


def run_pipeline():
    """Execute the full CP1 pipeline."""
    overall_start = time.time()
    
    logger.info("=" * 60)
    logger.info("AIML-10 CP1 — FULL PIPELINE EXECUTION")
    logger.info("Multilingual Admission-Assistance Chatbot")
    logger.info("=" * 60)
    
    results_summary = {}
    
    # ─── Step 1: Document Ingestion ──────────────────────
    logger.info("\n" + "=" * 40)
    logger.info("STEP 1: Document Ingestion")
    logger.info("=" * 40)
    
    from src.ingestion.pdf_processor import run_ingestion, load_chunks
    chunks = run_ingestion()
    results_summary["ingestion"] = {
        "chunks": len(chunks),
        "documents": len(set(c["document_name"] for c in chunks)) if chunks else 0
    }
    
    # ─── Step 2: Intent Dataset ──────────────────────────
    logger.info("\n" + "=" * 40)
    logger.info("STEP 2: Intent Dataset Generation")
    logger.info("=" * 40)
    
    from src.intent.dataset import generate_and_save_dataset
    train, val, test = generate_and_save_dataset()
    results_summary["intent_dataset"] = {
        "train": len(train),
        "validation": len(val),
        "test": len(test)
    }
    
    # ─── Step 3: Train Intent Classifier ─────────────────
    logger.info("\n" + "=" * 40)
    logger.info("STEP 3: Train Intent Classifier")
    logger.info("=" * 40)
    
    from src.intent.classifier import train_and_evaluate
    classifier_results = train_and_evaluate()
    if classifier_results:
        results_summary["intent_classifier"] = {
            "accuracy": classifier_results["accuracy"],
            "f1_weighted": classifier_results["f1_weighted"],
            "target_met": classifier_results["target_met"]
        }
    
    # ─── Step 4: Build Retrieval Indexes ─────────────────
    logger.info("\n" + "=" * 40)
    logger.info("STEP 4: Build Retrieval Indexes")
    logger.info("=" * 40)
    
    # TF-IDF (always works)
    from src.retrieval.tfidf_retriever import TFIDFRetriever
    tfidf = TFIDFRetriever()
    tfidf.build_index(chunks if chunks else [])
    results_summary["tfidf_retrieval"] = tfidf.get_stats()
    
    # BGE-M3 + FAISS (may fail if model not available)
    bge_stats = {"status": "NOT ATTEMPTED"}
    try:
        from src.retrieval.bge_retriever import BGEM3Retriever
        bge = BGEM3Retriever()
        if bge.is_available() and chunks:
            logger.info("Building BGE-M3 + FAISS index...")
            bge.build_index(chunks)
            bge.save_index()
            bge_stats = bge.get_stats()
        else:
            bge_stats = {
                "status": "SKIPPED",
                "reason": "BGE-M3 model not available or no chunks",
                **bge.get_stats()
            }
    except Exception as e:
        bge_stats = {
            "status": "FAILED",
            "error": str(e)
        }
        logger.warning(f"BGE-M3 index build failed: {e}")
    
    results_summary["bge_m3_retrieval"] = bge_stats
    
    # ─── Step 5: Full Evaluation ─────────────────────────
    logger.info("\n" + "=" * 40)
    logger.info("STEP 5: Full Evaluation")
    logger.info("=" * 40)
    
    from src.evaluation.evaluator import run_full_evaluation
    eval_results = run_full_evaluation()
    if eval_results:
        results_summary["evaluation"] = {
            "intent_accuracy": eval_results.get("intent", {}).get("accuracy"),
            "retrieval_hit_rate": eval_results.get("retrieval", {}).get("hit_rate"),
            "citation_rate": eval_results.get("grounding", {}).get("citation_rate"),
            "latency_p95": eval_results.get("latency", {}).get("p95_seconds"),
        }
    
    # ─── Summary ─────────────────────────────────────────
    total_time = time.time() - overall_start
    results_summary["total_pipeline_time_seconds"] = round(total_time, 2)
    
    # Save summary
    summary_path = os.path.join(config.MODELS_DIR, "pipeline_summary.json")
    os.makedirs(os.path.dirname(summary_path), exist_ok=True)
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(results_summary, f, indent=2, ensure_ascii=False, default=str)
    
    logger.info("\n" + "=" * 60)
    logger.info("PIPELINE COMPLETE")
    logger.info("=" * 60)
    logger.info(f"Total time: {total_time:.2f}s")
    logger.info(f"Summary saved to: {summary_path}")
    
    # Print key results
    logger.info("\nKey Results:")
    if "intent_classifier" in results_summary:
        acc = results_summary["intent_classifier"]["accuracy"]
        met = results_summary["intent_classifier"]["target_met"]
        logger.info(f"  Intent accuracy: {acc} (target >=0.90, met: {met})")
    logger.info(f"  Document chunks: {results_summary['ingestion']['chunks']}")
    logger.info(f"  Dataset: train={results_summary['intent_dataset']['train']}, "
                f"val={results_summary['intent_dataset']['validation']}, "
                f"test={results_summary['intent_dataset']['test']}")
    
    if not chunks:
        logger.warning(
            "\n⚠️ No official PDFs found. Place admission documents in "
            "data/raw/official_pdfs/ and re-run for full functionality."
        )
    
    return results_summary


if __name__ == "__main__":
    run_pipeline()
