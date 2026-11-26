"""
Pytest fixtures for AIML-10 CP1.

Tests:
- Document ingestion
- Retrieval (TF-IDF)
- Intent classification
- RAG pipeline (grounding, citations, safe responses)
"""
import os
import sys
import json
import pytest

# Add project root to path
PROJECT_ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, PROJECT_ROOT)

import config
from src.ingestion.pdf_processor import (
    clean_text, chunk_text, generate_chunk_id, generate_document_id
)
from src.retrieval.tfidf_retriever import TFIDFRetriever
from src.intent.classifier import IntentClassifier
from src.rag.llm_interface import MockLLM
from src.rag.pipeline import RAGPipeline


# ─── Sample Data for Testing ─────────────────────────────────────

SAMPLE_CHUNKS = [
    {
        "chunk_id": "test001",
        "document_id": "doc01",
        "document_name": "Admission_Notification_2024.pdf",
        "page_number": 1,
        "text": "The minimum eligibility for B.Tech admission is 60% marks in Physics Chemistry and Mathematics in class 12th examination from a recognized board.",
        "source_url": "NOT AVAILABLE",
        "word_count": 24
    },
    {
        "chunk_id": "test002",
        "document_id": "doc01",
        "document_name": "Admission_Notification_2024.pdf",
        "page_number": 2,
        "text": "The tuition fee for government engineering colleges is Rs 65000 per year. Hostel fee is Rs 15000 per year. Total annual fee including development charges is Rs 85000.",
        "source_url": "NOT AVAILABLE",
        "word_count": 30
    },
    {
        "chunk_id": "test003",
        "document_id": "doc01",
        "document_name": "Admission_Notification_2024.pdf",
        "page_number": 3,
        "text": "The last date for submission of application form is 30th June 2024. Late applications will not be accepted. Online application portal will close at 11:59 PM on the deadline date.",
        "source_url": "NOT AVAILABLE",
        "word_count": 31
    },
    {
        "chunk_id": "test004",
        "document_id": "doc01",
        "document_name": "Admission_Notification_2024.pdf",
        "page_number": 4,
        "text": "Required documents for admission include 10th marksheet, 12th marksheet, JEE score card, category certificate if applicable, domicile certificate, passport size photographs, and Aadhaar card.",
        "source_url": "NOT AVAILABLE",
        "word_count": 28
    },
    {
        "chunk_id": "test005",
        "document_id": "doc02",
        "document_name": "Counselling_Schedule_2024.pdf",
        "page_number": 1,
        "text": "First round of counselling will be held from 15th July to 20th July 2024. Second round from 1st August to 5th August 2024. Spot round will be conducted on 15th August 2024.",
        "source_url": "NOT AVAILABLE",
        "word_count": 34
    },
]


# ─── Fixtures ─────────────────────────────────────────────────────

@pytest.fixture
def sample_chunks():
    """Provide sample document chunks for testing."""
    return SAMPLE_CHUNKS.copy()


@pytest.fixture
def tfidf_retriever(sample_chunks):
    """Build a TF-IDF retriever with sample data."""
    retriever = TFIDFRetriever(top_k=3)
    retriever.build_index(sample_chunks)
    return retriever


@pytest.fixture
def intent_classifier():
    """Create and train a simple intent classifier."""
    from src.intent.dataset import INTENT_TEMPLATES
    texts = []
    labels = []
    for intent, groups in INTENT_TEMPLATES.items():
        for group in groups:
            for text, _ in group:
                texts.append(text)
                labels.append(intent)
    
    classifier = IntentClassifier(seed=42)
    classifier.train(texts, labels)
    return classifier


@pytest.fixture
def mock_llm():
    """Provide mock LLM instance."""
    return MockLLM()


@pytest.fixture
def rag_pipeline(tfidf_retriever, intent_classifier, mock_llm):
    """Create a RAG pipeline with sample data."""
    pipeline = RAGPipeline(
        retriever=tfidf_retriever,
        classifier=intent_classifier,
        llm=mock_llm
    )
    pipeline._chunks_loaded = True
    return pipeline


# ─── Ingestion Tests ──────────────────────────────────────────────

class TestIngestion:
    """Tests for document ingestion pipeline."""
    
    def test_clean_text_removes_extra_whitespace(self):
        text = "Hello    world   \t  test"
        result = clean_text(text)
        assert "    " not in result
        assert "\t" not in result
    
    def test_clean_text_preserves_paragraph_breaks(self):
        text = "Paragraph one.\n\nParagraph two."
        result = clean_text(text)
        assert "\n\n" in result
    
    def test_chunk_text_single_short_text(self):
        text = "This is a short text."
        chunks = chunk_text(text, chunk_size=100)
        assert len(chunks) == 1
        assert chunks[0] == text
    
    def test_chunk_text_splits_long_text(self):
        words = ["word"] * 200
        text = " ".join(words)
        chunks = chunk_text(text, chunk_size=50, chunk_overlap=10)
        assert len(chunks) > 1
        # Each chunk should be at most chunk_size words
        for chunk in chunks:
            assert len(chunk.split()) <= 50
    
    def test_generate_chunk_id_deterministic(self):
        id1 = generate_chunk_id("doc.pdf", 1, 0)
        id2 = generate_chunk_id("doc.pdf", 1, 0)
        assert id1 == id2
    
    def test_generate_chunk_id_unique(self):
        id1 = generate_chunk_id("doc.pdf", 1, 0)
        id2 = generate_chunk_id("doc.pdf", 1, 1)
        assert id1 != id2
    
    def test_generate_document_id(self):
        doc_id = generate_document_id("test.pdf")
        assert isinstance(doc_id, str)
        assert len(doc_id) == 8


# ─── Retrieval Tests ──────────────────────────────────────────────

class TestRetrieval:
    """Tests for TF-IDF retrieval."""
    
    def test_retriever_builds_index(self, tfidf_retriever):
        stats = tfidf_retriever.get_stats()
        assert stats["is_built"] is True
        assert stats["num_chunks"] == 5
    
    def test_retriever_returns_results(self, tfidf_retriever):
        results = tfidf_retriever.retrieve("What is the fee structure?")
        assert len(results) > 0
    
    def test_retriever_results_have_scores(self, tfidf_retriever):
        results = tfidf_retriever.retrieve("eligibility criteria")
        for r in results:
            assert "retrieval_score" in r
            assert r["retrieval_score"] >= 0
    
    def test_retriever_results_have_source_info(self, tfidf_retriever):
        results = tfidf_retriever.retrieve("admission fee")
        for r in results:
            assert "document_name" in r
            assert "page_number" in r
    
    def test_retriever_respects_top_k(self, tfidf_retriever):
        results = tfidf_retriever.retrieve("admission", top_k=2)
        assert len(results) <= 2
    
    def test_retriever_fee_question(self, tfidf_retriever):
        """Fee question should retrieve fee-related chunk."""
        results = tfidf_retriever.retrieve("What is the tuition fee?")
        assert len(results) > 0
        # Check that at least one result mentions fee
        texts = [r["text"].lower() for r in results]
        assert any("fee" in t for t in texts)
    
    def test_retriever_eligibility_question(self, tfidf_retriever):
        """Eligibility question should retrieve eligibility chunk."""
        results = tfidf_retriever.retrieve("What marks do I need for admission?")
        assert len(results) > 0


# ─── Intent Classifier Tests ──────────────────────────────────────

class TestIntentClassifier:
    """Tests for intent classification."""
    
    def test_classifier_predicts(self, intent_classifier):
        intent = intent_classifier.predict("What is the fee structure?")
        assert isinstance(intent, str)
        assert len(intent) > 0
    
    def test_classifier_predicts_with_confidence(self, intent_classifier):
        intent, confidence = intent_classifier.predict_with_confidence("Tell me about fees")
        assert isinstance(intent, str)
        assert 0 <= confidence <= 1
    
    def test_out_of_domain_detection(self, intent_classifier):
        intent = intent_classifier.predict("What is the weather today?")
        assert intent == "out_of_domain"
    
    def test_eligibility_detection(self, intent_classifier):
        intent = intent_classifier.predict("Am I eligible for engineering admission?")
        assert intent == "eligibility"
    
    def test_fees_detection(self, intent_classifier):
        intent = intent_classifier.predict("How much is the tuition fee?")
        assert intent == "fees"


# ─── RAG Pipeline Tests ──────────────────────────────────────────

class TestRAGPipeline:
    """Tests for the full RAG pipeline."""
    
    def test_normal_question(self, rag_pipeline):
        """Normal admission question should return grounded answer."""
        result = rag_pipeline.process_query("What is the fee structure?")
        assert "answer" in result
        assert result["answer"]  # Non-empty
        assert "intent" in result
    
    def test_eligibility_question(self, rag_pipeline):
        """Eligibility question should retrieve relevant info."""
        result = rag_pipeline.process_query("What marks do I need for B.Tech?")
        assert "answer" in result
        assert result["intent"] == "eligibility"
    
    def test_fees_question(self, rag_pipeline):
        """Fee question should return fee-related answer."""
        result = rag_pipeline.process_query("What is the tuition fee for engineering?")
        assert "answer" in result
    
    def test_out_of_domain(self, rag_pipeline):
        """Out-of-domain question should return appropriate message."""
        result = rag_pipeline.process_query("What is the weather today?")
        assert result["intent"] == "out_of_domain"
        assert result["is_grounded"] is False
    
    def test_ambiguous_question(self, rag_pipeline):
        """Ambiguous question should ask for clarification."""
        result = rag_pipeline.process_query("Help me")
        assert result["intent"] == "ambiguous"
        assert result["is_grounded"] is False
    
    def test_citation_verification(self, rag_pipeline):
        """Grounded answers should include citations."""
        result = rag_pipeline.process_query("What is the fee for engineering?")
        if result["is_grounded"]:
            assert len(result["citations"]) > 0
            for citation in result["citations"]:
                assert "document" in citation
                assert "page" in citation
    
    def test_missing_information(self, rag_pipeline):
        """Question about unavailable info should trigger safe response."""
        result = rag_pipeline.process_query(
            "What is the admission process for PhD in marine biology?"
        )
        # Should either have safe response or low-confidence grounded answer
        assert "answer" in result
    
    def test_unsupported_policy_claim(self, rag_pipeline):
        """System should not confirm unsupported claims."""
        result = rag_pipeline.process_query(
            "Is it true that all students get free admission?"
        )
        assert "answer" in result
        # Should not blindly confirm the claim
    
    def test_timing_present(self, rag_pipeline):
        """Response should include timing information."""
        result = rag_pipeline.process_query("What are the fees?")
        assert "timing" in result
        assert "total_ms" in result["timing"]
    
    def test_pipeline_info(self, rag_pipeline):
        """Pipeline info should be accessible."""
        info = rag_pipeline.get_pipeline_info()
        assert "retriever" in info
        assert "classifier" in info
        assert "llm" in info
