"""
LLM Interface — Modular abstraction for language model integration.

CP1 Implementation: Template-based mock interface.
The interface is designed to be swapped for a real LLM (Llama-3/Gemma/OpenHathi)
via llama.cpp in CP2.

IMPORTANT: The mock generates answers by extracting and formatting 
information from retrieved chunks. It does NOT perform real language 
model inference. All mock outputs are clearly marked.
"""
import os
import sys
import logging
import re
from typing import List, Dict, Optional
from abc import ABC, abstractmethod

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BaseLLM(ABC):
    """Abstract base class for LLM integration."""
    
    @abstractmethod
    def generate(self, query: str, context_chunks: List[Dict], intent: str = "") -> Dict:
        """
        Generate an answer given query and retrieved context.
        
        Args:
            query: User's question
            context_chunks: Retrieved document chunks
            intent: Detected intent (optional)
        
        Returns:
            Dict with keys: answer, citations, is_grounded, model_info
        """
        pass
    
    @abstractmethod
    def get_model_info(self) -> Dict:
        """Return model metadata."""
        pass


class MockLLM(BaseLLM):
    """
    Template-based mock LLM for CP1 development and testing.
    
    ⚠️ THIS IS A MOCK — NOT A REAL LLM.
    
    It generates answers by extracting relevant sentences from 
    retrieved document chunks and formatting them with citations.
    This serves as a functional placeholder until a real LLM 
    (Llama-3/Gemma/OpenHathi via llama.cpp) is integrated.
    """
    
    def __init__(self):
        self.model_type = "mock"
    
    def generate(self, query: str, context_chunks: List[Dict], intent: str = "") -> Dict:
        """
        Generate a template-based answer from retrieved chunks.
        
        This extracts relevant text from chunks and formats with citations.
        It does NOT perform real language model inference.
        """
        # If no chunks retrieved, return safe response
        if not context_chunks:
            return {
                "answer": config.SAFE_RESPONSE,
                "citations": [],
                "is_grounded": False,
                "confidence": 0.0,
                "model_info": self.get_model_info(),
                "warning": "No relevant documents found to answer this question."
            }
        
        # Filter chunks with minimum score
        relevant_chunks = [
            c for c in context_chunks 
            if c.get("retrieval_score", 0) >= config.MIN_RETRIEVAL_SCORE
        ]
        
        if not relevant_chunks:
            return {
                "answer": config.SAFE_RESPONSE,
                "citations": [],
                "is_grounded": False,
                "confidence": 0.0,
                "model_info": self.get_model_info(),
                "warning": "Retrieved chunks did not meet minimum relevance threshold."
            }
        
        # Build answer from top chunks
        answer_parts = []
        citations = []
        seen_sources = set()
        
        # Clean query for keyword matching
        query_words = set(query.lower().replace("?", "").replace(".", "").split())
        intent_words = set(intent.lower().replace("_", " ").split())
        search_terms = query_words.union(intent_words)
        
        for chunk in relevant_chunks[:3]:  # Use top 3 chunks
            text = chunk.get("text", "").replace("\n", " ").strip()
            doc_name = chunk.get("document_name", "Unknown")
            page = chunk.get("page_number", "?")
            score = chunk.get("retrieval_score", 0)
            
            # Prevent splitting on common abbreviations like "Rs."
            safe_text = text.replace("Rs. ", "Rs_TEMP_").replace("No. ", "No_TEMP_")
            sentences_raw = [s.strip() for s in re.split(r'(?<=[.!?])\s+', safe_text) if len(s.strip()) > 10]
            sentences = [s.replace("Rs_TEMP_", "Rs. ").replace("No_TEMP_", "No. ") for s in sentences_raw]
            
            if sentences:
                # Score sentences by how many query/intent words they contain
                scored_sentences = []
                for s in sentences:
                    s_words = set(s.lower().replace(".", "").replace(",", "").split())
                    overlap = len(search_terms.intersection(s_words))
                    # Boost score if it contains specific intent keywords like "fee", "date", etc.
                    for w in intent_words:
                        if w in s_words:
                            overlap += 2
                    scored_sentences.append((overlap, s))
                
                # Sort by score (highest overlap first)
                scored_sentences.sort(key=lambda x: x[0], reverse=True)
                
                # Pick the top 2 sentences that actually have some relevance
                best_sentences = [s for score, s in scored_sentences if score > 0][:2]
                
                # If no overlap found but chunk was retrieved, just take the first meaningful sentence as fallback
                if not best_sentences and scored_sentences:
                    best_sentences = [scored_sentences[0][1]]
                    
                if best_sentences:
                    answer_parts.extend(best_sentences)
            
                    # Add citation
                    source_key = f"{doc_name}::p{page}"
                    if source_key not in seen_sources:
                        citations.append({
                            "document": doc_name,
                            "page": page,
                            "score": score,
                            "citation_text": f"[Source: {doc_name}, Page {page}]"
                        })
                        seen_sources.add(source_key)
        
        if answer_parts:
            # Ensure proper punctuation
            answer_text = " ".join(answer_parts)
            if not answer_text.endswith('.'):
                answer_text += "."
                
            # Append citations
            citation_lines = [c["citation_text"] for c in citations]
            full_answer = answer_text + "\n\n" + "\n".join(citation_lines)
            
            return {
                "answer": full_answer,
                "citations": citations,
                "is_grounded": True,
                "confidence": relevant_chunks[0].get("retrieval_score", 0),
                "model_info": self.get_model_info(),
                "warning": "⚠️ Answer generated by MOCK LLM (heuristic sentence extraction). Real LLM planned for CP2."
            }
        else:
            return {
                "answer": config.SAFE_RESPONSE,
                "citations": [],
                "is_grounded": False,
                "confidence": 0.0,
                "model_info": self.get_model_info(),
                "warning": "Could not extract meaningful sentences from retrieved chunks."
            }
    
    def get_model_info(self) -> Dict:
        return {
            "model_type": "mock",
            "model_name": "Template-based Mock LLM (CP1)",
            "is_real_llm": False,
            "description": (
                "This is a mock LLM that generates answers by extracting text "
                "from retrieved document chunks. It does NOT perform real language "
                "model inference. Replace with Llama-3/Gemma/OpenHathi via llama.cpp "
                "for production use."
            )
        }


def get_llm(mode: str = None) -> BaseLLM:
    """
    Factory function to get the appropriate LLM.
    
    Args:
        mode: "mock" or "local" (default from config)
    
    Returns:
        LLM instance
    """
    mode = mode or config.LLM_MODE
    
    if mode == "mock":
        logger.info("Using Mock LLM (template-based, for CP1 development)")
        return MockLLM()
    elif mode == "local":
        # Placeholder for real LLM integration
        logger.warning(
            "Local LLM mode requested but not yet implemented. "
            "Falling back to mock. Set LLM_MODEL_PATH to a valid "
            "llama.cpp model file to enable real LLM inference."
        )
        return MockLLM()
    else:
        logger.warning(f"Unknown LLM mode '{mode}'. Using mock.")
        return MockLLM()
