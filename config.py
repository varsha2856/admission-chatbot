"""
Configuration for Multilingual Admission-Assistance Chatbot.
All configurable parameters in one place.
"""
import os

# ─── Paths ───────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# Data paths
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
RAW_PDF_DIR = os.path.join(DATA_DIR, "raw", "official_pdfs")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")
CHUNKS_FILE = os.path.join(PROCESSED_DIR, "chunks.json")
INTENTS_DIR = os.path.join(DATA_DIR, "intents")
EVALUATION_DIR = os.path.join(DATA_DIR, "evaluation")
ORACLE_FILE = os.path.join(EVALUATION_DIR, "oracle.json")

# Model paths
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
CLASSIFIER_MODEL_FILE = os.path.join(MODELS_DIR, "intent_classifier.pkl")
VECTORIZER_FILE = os.path.join(MODELS_DIR, "tfidf_vectorizer.pkl")
EVAL_RESULTS_FILE = os.path.join(MODELS_DIR, "evaluation_results.json")
CONFUSION_MATRIX_FILE = os.path.join(MODELS_DIR, "confusion_matrix.png")

# Vector store
VECTOR_STORE_DIR = os.path.join(PROJECT_ROOT, "vector_store")
FAISS_INDEX_DIR = os.path.join(VECTOR_STORE_DIR, "faiss_index")

# ─── Ingestion ───────────────────────────────────────────
CHUNK_SIZE = int(os.environ.get("CHUNK_SIZE", "500"))  # words per chunk
CHUNK_OVERLAP = int(os.environ.get("CHUNK_OVERLAP", "50"))  # overlap words

# ─── Retrieval ───────────────────────────────────────────
TOP_K = int(os.environ.get("TOP_K", "5"))
RETRIEVAL_METHOD = os.environ.get("RETRIEVAL_METHOD", "tfidf")  # "tfidf" or "bge_m3"

# ─── BGE-M3 ──────────────────────────────────────────────
BGE_MODEL_NAME = os.environ.get("BGE_MODEL_NAME", "BAAI/bge-m3")

# ─── Intent Classifier ───────────────────────────────────
RANDOM_SEED = 42

# ─── LLM ─────────────────────────────────────────────────
LLM_MODE = os.environ.get("LLM_MODE", "mock")  # "mock" or "local"
# When LLM_MODE="local", set model path:
LLM_MODEL_PATH = os.environ.get("LLM_MODEL_PATH", "")

# ─── Evaluation ──────────────────────────────────────────
LATENCY_TRIALS = int(os.environ.get("LATENCY_TRIALS", "30"))
LATENCY_P95_TARGET_SECONDS = 3.0

# ─── Safe Response ───────────────────────────────────────
SAFE_RESPONSE = (
    "I could not find sufficient information in the official admission "
    "documents to answer this question. Please refer to the official "
    "Department of Technical Education, Government of Rajasthan website "
    "or contact the admissions office directly."
)

MIN_RETRIEVAL_SCORE = float(os.environ.get("MIN_RETRIEVAL_SCORE", "0.1"))
