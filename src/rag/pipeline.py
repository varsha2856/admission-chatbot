"""
RAG (Retrieval-Augmented Generation) Pipeline.

Full pipeline: Intent Detection → Query Processing → Retrieval → 
Answer Generation → Citation.

Answers are grounded in retrieved official document chunks.
"""
import os
import sys
import time
import logging
from typing import Dict, List, Optional

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import config
from src.intent.classifier import IntentClassifier
from src.retrieval.tfidf_retriever import TFIDFRetriever
from src.rag.llm_interface import get_llm, BaseLLM
from src.ingestion.pdf_processor import load_chunks

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Intents that should trigger safe response (no retrieval needed)
OUT_OF_DOMAIN_INTENTS = {"out_of_domain"}
AMBIGUOUS_INTENTS = {"ambiguous"}


class RAGPipeline:
    """
    Complete RAG pipeline for admission assistance.
    
    Pipeline:
        User Question
              ↓
        Intent Detection
              ↓
        Query Processing
              ↓
        Retriever (TF-IDF or BGE-M3)
              ↓
        Top-K Relevant Chunks
              ↓
        Answer Generation (LLM)
              ↓
        Grounded Answer + Citations
    """
    
    def __init__(
        self,
        retriever=None,
        classifier: IntentClassifier = None,
        llm: BaseLLM = None
    ):
        self.retriever = retriever
        self.classifier = classifier
        self.llm = llm or get_llm()
        self._chunks_loaded = False
    
    def setup(self, chunks: List[Dict] = None):
        """
        Initialize the pipeline components.
        
        Args:
            chunks: Pre-loaded chunks. If None, loads from file.
        """
        # Load chunks
        if chunks is None:
            chunks = load_chunks()
        
        if not chunks:
            logger.warning("No document chunks available. RAG will return safe responses.")
            logger.info("Place PDFs in data/raw/official_pdfs/ and run ingestion first.")
        
        # Setup retriever
        if self.retriever is None:
            self.retriever = TFIDFRetriever()
        
        if chunks:
            self.retriever.build_index(chunks)
        
        # Setup classifier
        if self.classifier is None:
            self.classifier = IntentClassifier()
            if not self.classifier.load():
                logger.warning("Intent classifier not trained. Intent detection will be skipped.")
                self.classifier = None
        
        self._chunks_loaded = bool(chunks)
        logger.info("RAG pipeline setup complete")
    
    def process_query(self, query: str, top_k: int = None) -> Dict:
        """
        Process a user query through the full RAG pipeline.
        
        Args:
            query: User's question
            top_k: Number of chunks to retrieve
            
        Returns:
            Dict with answer, citations, intent, retrieved evidence, timing
        """
        start_time = time.time()
        result = {
            "query": query,
            "answer": "",
            "citations": [],
            "intent": "unknown",
            "intent_confidence": 0.0,
            "retrieved_chunks": [],
            "is_grounded": False,
            "timing": {},
            "warnings": []
        }
        
        # ─── Step 1: Intent Detection ───────────────────────
        intent_start = time.time()
        if self.classifier is not None:
            try:
                intent, confidence = self.classifier.predict_with_confidence(query)
                result["intent"] = intent
                result["intent_confidence"] = round(confidence, 4)
            except Exception as e:
                logger.warning(f"Intent detection failed: {e}")
                result["warnings"].append(f"Intent detection error: {e}")
        result["timing"]["intent_ms"] = round((time.time() - intent_start) * 1000, 2)
        
        # ─── Step 2: Removed strict intent blocking ───────
        # Even if intent is ambiguous or out_of_domain, we should still
        # try to retrieve documents. If no relevant documents are found,
        # the LLM will naturally return the SAFE_RESPONSE.
        
        # ─── Step 3: Retrieval ──────────────────────────────
        retrieval_start = time.time()
        if self.retriever is not None and self._chunks_loaded:
            try:
                retrieved = self.retriever.retrieve(query, top_k=top_k)
                result["retrieved_chunks"] = retrieved
            except Exception as e:
                logger.warning(f"Retrieval failed: {e}")
                result["warnings"].append(f"Retrieval error: {e}")
        else:
            result["warnings"].append("No document chunks loaded. Cannot retrieve evidence.")
        result["timing"]["retrieval_ms"] = round((time.time() - retrieval_start) * 1000, 2)
        
        # ─── Step 4: Answer Generation ─────────────────────
        generation_start = time.time()
        try:
            llm_result = self.llm.generate(
                query=query,
                context_chunks=result["retrieved_chunks"],
                intent=result["intent"]
            )
            result["answer"] = llm_result.get("answer", config.SAFE_RESPONSE)
            result["citations"] = llm_result.get("citations", [])
            result["is_grounded"] = llm_result.get("is_grounded", False)
            result["model_info"] = llm_result.get("model_info", {})
            
            if llm_result.get("warning"):
                result["warnings"].append(llm_result["warning"])
        except Exception as e:
            logger.warning(f"Answer generation failed: {e}")
            result["answer"] = config.SAFE_RESPONSE
            result["warnings"].append(f"Generation error: {e}")
        
        result["timing"]["generation_ms"] = round((time.time() - generation_start) * 1000, 2)
        result["timing"]["total_ms"] = round((time.time() - start_time) * 1000, 2)
        
        return result
    
    def get_pipeline_info(self) -> Dict:
        """Return pipeline component information."""
        info = {
            "retriever": self.retriever.get_stats() if self.retriever and hasattr(self.retriever, 'get_stats') else "Not initialized",
            "classifier": "Loaded" if self.classifier else "Not available",
            "llm": self.llm.get_model_info() if self.llm else "Not available",
            "chunks_loaded": self._chunks_loaded
        }
        return info


def create_pipeline(retrieval_method: str = None) -> RAGPipeline:
    """
    Create and setup a RAG pipeline.
    
    Args:
        retrieval_method: "tfidf" or "bge_m3"
    
    Returns:
        Initialized RAGPipeline
    """
    method = retrieval_method or config.RETRIEVAL_METHOD
    
    if method == "bge_m3":
        try:
            from src.retrieval.bge_retriever import BGEM3Retriever
            retriever = BGEM3Retriever()
            if not retriever.is_available():
                logger.warning("BGE-M3 not available. Falling back to TF-IDF.")
                retriever = TFIDFRetriever()
        except Exception as e:
            logger.warning(f"Failed to create BGE-M3 retriever: {e}. Using TF-IDF.")
            retriever = TFIDFRetriever()
    else:
        retriever = TFIDFRetriever()
    
    pipeline = RAGPipeline(retriever=retriever)
    pipeline.setup()
    return pipeline
