"""
BGE-M3 + FAISS Retriever (Approach B).

Uses BGE-M3 multilingual embeddings with FAISS for efficient 
approximate nearest-neighbor retrieval.

Falls back gracefully if BGE-M3 cannot be loaded.
"""
import os
import sys
import time
import json
import logging
from typing import List, Dict, Optional

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Lazy imports for heavy dependencies
_faiss = None
_model = None
_model_load_error = None


def _load_faiss():
    """Lazy-load FAISS."""
    global _faiss
    if _faiss is None:
        try:
            import faiss
            _faiss = faiss
        except ImportError:
            logger.error("faiss-cpu not installed. Run: pip install faiss-cpu")
            raise
    return _faiss


def _load_bge_model(model_name: str = None):
    """
    Lazy-load BGE-M3 model. 
    Returns None if model cannot be loaded (network issues, etc).
    """
    global _model, _model_load_error
    
    if _model is not None:
        return _model
    if _model_load_error is not None:
        return None
    
    model_name = model_name or config.BGE_MODEL_NAME
    
    try:
        from FlagEmbedding import BGEM3FlagModel
        logger.info(f"Loading BGE-M3 model: {model_name} (this may take a while)...")
        _model = BGEM3FlagModel(model_name, use_fp16=False)  # CPU-compatible
        logger.info("BGE-M3 model loaded successfully")
        return _model
    except Exception as e:
        _model_load_error = str(e)
        logger.warning(f"Could not load BGE-M3 model: {e}")
        logger.warning("BGE-M3 retrieval will not be available. Use TF-IDF baseline instead.")
        return None


class BGEM3Retriever:
    """
    Retrieval Approach B: BGE-M3 Embeddings + FAISS.
    
    Pros:
    - Semantic understanding (can handle synonyms, paraphrases)
    - Multilingual capability (supports 100+ languages)
    - Better retrieval quality for complex queries
    
    Cons:
    - Requires model download (~2GB)
    - Slower indexing than TF-IDF
    - Higher memory usage
    - May require GPU for best performance (CPU fallback available)
    """
    
    def __init__(self, top_k: int = None, model_name: str = None):
        self.top_k = top_k or config.TOP_K
        self.model_name = model_name or config.BGE_MODEL_NAME
        self.index = None
        self.chunks = []
        self.embeddings = None
        self._is_built = False
        self._build_time = 0.0
        self._model_available = False
        self._embedding_dim = None
    
    def _get_model(self):
        """Get the BGE-M3 model, loading if necessary."""
        model = _load_bge_model(self.model_name)
        self._model_available = model is not None
        return model
    
    def _encode(self, texts: List[str]) -> Optional[np.ndarray]:
        """Encode texts using BGE-M3."""
        model = self._get_model()
        if model is None:
            return None
        
        output = model.encode(texts, batch_size=12, max_length=512)
        # BGE-M3 returns dict with 'dense_vecs'
        if isinstance(output, dict):
            return np.array(output['dense_vecs']).astype('float32')
        else:
            return np.array(output).astype('float32')
    
    def build_index(self, chunks: List[Dict]):
        """
        Build FAISS index from document chunks using BGE-M3 embeddings.
        
        Args:
            chunks: List of chunk dicts with 'text' field
        """
        if not chunks:
            logger.warning("No chunks provided to build index")
            return
        
        start_time = time.time()
        self.chunks = chunks
        texts = [chunk["text"] for chunk in chunks]
        
        # Encode all texts
        self.embeddings = self._encode(texts)
        
        if self.embeddings is None:
            logger.error("BGE-M3 encoding failed. Index not built.")
            return
        
        # Build FAISS index
        faiss = _load_faiss()
        self._embedding_dim = self.embeddings.shape[1]
        self.index = faiss.IndexFlatIP(self._embedding_dim)  # Inner product (cosine after normalization)
        
        # Normalize embeddings for cosine similarity
        faiss.normalize_L2(self.embeddings)
        self.index.add(self.embeddings)
        
        self._is_built = True
        self._build_time = time.time() - start_time
        
        logger.info(f"FAISS index built: {len(chunks)} chunks, "
                     f"dim={self._embedding_dim}, time={self._build_time:.2f}s")
    
    def save_index(self, index_dir: str = None):
        """Save FAISS index and metadata to disk."""
        if not self._is_built:
            logger.warning("Index not built. Nothing to save.")
            return
        
        index_dir = index_dir or config.FAISS_INDEX_DIR
        os.makedirs(index_dir, exist_ok=True)
        
        faiss = _load_faiss()
        faiss.write_index(self.index, os.path.join(index_dir, "index.faiss"))
        
        # Save chunk metadata
        meta = {
            "chunks": self.chunks,
            "embedding_dim": self._embedding_dim,
            "model_name": self.model_name,
            "num_chunks": len(self.chunks)
        }
        with open(os.path.join(index_dir, "metadata.json"), 'w', encoding='utf-8') as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)
        
        # Save embeddings
        np.save(os.path.join(index_dir, "embeddings.npy"), self.embeddings)
        
        logger.info(f"FAISS index saved to {index_dir}")
    
    def load_index(self, index_dir: str = None) -> bool:
        """Load FAISS index from disk."""
        index_dir = index_dir or config.FAISS_INDEX_DIR
        
        index_path = os.path.join(index_dir, "index.faiss")
        meta_path = os.path.join(index_dir, "metadata.json")
        emb_path = os.path.join(index_dir, "embeddings.npy")
        
        if not all(os.path.exists(p) for p in [index_path, meta_path]):
            logger.warning(f"FAISS index not found in {index_dir}")
            return False
        
        try:
            faiss = _load_faiss()
            self.index = faiss.read_index(index_path)
            
            with open(meta_path, 'r', encoding='utf-8') as f:
                meta = json.load(f)
            
            self.chunks = meta["chunks"]
            self._embedding_dim = meta["embedding_dim"]
            
            if os.path.exists(emb_path):
                self.embeddings = np.load(emb_path)
            
            self._is_built = True
            self._model_available = True  # Assume model available if index exists
            logger.info(f"FAISS index loaded: {len(self.chunks)} chunks")
            return True
        except Exception as e:
            logger.error(f"Failed to load FAISS index: {e}")
            return False
    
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
        
        # Encode query
        query_embedding = self._encode([query])
        if query_embedding is None:
            logger.error("Query encoding failed")
            return []
        
        # Normalize for cosine similarity
        faiss = _load_faiss()
        faiss.normalize_L2(query_embedding)
        
        # Search
        scores, indices = self.index.search(query_embedding, min(k, len(self.chunks)))
        
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            score_val = float(score)
            if score_val > 0:
                chunk = self.chunks[idx].copy()
                chunk["retrieval_score"] = round(score_val, 4)
                chunk["retrieval_method"] = "bge_m3_faiss"
                results.append(chunk)
        
        retrieval_time = time.time() - start_time
        if results:
            results[0]["retrieval_latency_ms"] = round(retrieval_time * 1000, 2)
        
        return results
    
    def is_available(self) -> bool:
        """Check if BGE-M3 model is available."""
        if self._model_available:
            return True
        model = self._get_model()
        return model is not None
    
    def get_stats(self) -> Dict:
        """Return index statistics."""
        return {
            "method": "BGE-M3 + FAISS",
            "model_name": self.model_name,
            "model_available": self._model_available,
            "model_load_error": _model_load_error,
            "num_chunks": len(self.chunks),
            "is_built": self._is_built,
            "build_time_seconds": round(self._build_time, 4),
            "embedding_dim": self._embedding_dim,
            "requires_gpu": False,
            "requires_model_download": True,
            "estimated_model_size_gb": "~2.0"
        }
