"""
TF-IDF + Cosine Similarity Retriever (Approach A).

A simple, lightweight baseline retrieval method that uses TF-IDF 
vectorization and cosine similarity to find relevant document chunks.
"""
import os
import sys
import time
import logging
from typing import List, Dict, Tuple, Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TFIDFRetriever:
    """
    Retrieval Approach A: TF-IDF + Cosine Similarity.
    
    Pros:
    - No external model downloads needed
    - Very fast indexing and retrieval
    - Low memory footprint
    - CPU-only, no GPU required
    - Fully reproducible
    
    Cons:
    - No semantic understanding (keyword matching only)
    - Cannot handle synonyms or paraphrases well
    - Limited multilingual capability
    """
    
    def __init__(self, top_k: int = None):
        self.top_k = top_k or config.TOP_K
        self.vectorizer = TfidfVectorizer(
            max_features=10000,
            stop_words='english',
            ngram_range=(1, 2),
            sublinear_tf=True
        )
        self.tfidf_matrix = None
        self.chunks = []
        self._is_built = False
        self._build_time = 0.0
    
    def build_index(self, chunks: List[Dict]):
        """
        Build TF-IDF index from document chunks.
        
        Args:
            chunks: List of chunk dicts with 'text' field
        """
        if not chunks:
            logger.warning("No chunks provided to build index")
            return
        
        start_time = time.time()
        
        self.chunks = chunks
        texts = [chunk["text"] for chunk in chunks]
        self.tfidf_matrix = self.vectorizer.fit_transform(texts)
        self._is_built = True
        
        self._build_time = time.time() - start_time
        logger.info(f"TF-IDF index built: {len(chunks)} chunks in {self._build_time:.3f}s")
    
    def retrieve(self, query: str, top_k: int = None) -> List[Dict]:
        """
        Retrieve top-k most relevant chunks for a query.
        
        Args:
            query: User question
            top_k: Number of results to return
            
        Returns:
            List of dicts with chunk data + retrieval score
        """
        if not self._is_built:
            logger.warning("Index not built. Call build_index() first.")
            return []
        
        k = top_k or self.top_k
        start_time = time.time()
        
        query_vector = self.vectorizer.transform([query])
        similarities = cosine_similarity(query_vector, self.tfidf_matrix).flatten()
        
        # Get top-k indices sorted by similarity (descending)
        top_indices = np.argsort(similarities)[::-1][:k]
        
        results = []
        for idx in top_indices:
            score = float(similarities[idx])
            if score > 0:  # Only include non-zero matches
                chunk = self.chunks[idx].copy()
                chunk["retrieval_score"] = round(score, 4)
                chunk["retrieval_method"] = "tfidf"
                results.append(chunk)
        
        retrieval_time = time.time() - start_time
        
        if results:
            results[0]["retrieval_latency_ms"] = round(retrieval_time * 1000, 2)
        
        return results
    
    def get_stats(self) -> Dict:
        """Return index statistics."""
        return {
            "method": "TF-IDF + Cosine Similarity",
            "num_chunks": len(self.chunks),
            "is_built": self._is_built,
            "build_time_seconds": round(self._build_time, 4),
            "vocabulary_size": len(self.vectorizer.vocabulary_) if self._is_built else 0,
            "matrix_shape": list(self.tfidf_matrix.shape) if self._is_built else None,
            "requires_gpu": False,
            "requires_model_download": False
        }
