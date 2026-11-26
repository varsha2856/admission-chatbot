"""
PDF Document Ingestion Pipeline.

Reads official admission PDF documents, extracts text, chunks them,
and saves processed chunks to JSON for downstream retrieval.

Output: data/processed/chunks.json
"""
import os
import sys
import json
import re
import hashlib
import logging
from typing import List, Dict, Optional

import pdfplumber

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import config

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def extract_text_from_pdf(pdf_path: str) -> List[Dict]:
    """
    Extract text from a PDF file, page by page.
    
    Returns:
        List of dicts with keys: page_number, text
    """
    pages = []
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for i, page in enumerate(pdf.pages):
                text = page.extract_text()
                if text and text.strip():
                    pages.append({
                        "page_number": i + 1,
                        "text": text.strip()
                    })
                else:
                    logger.warning(f"  Page {i+1}: no text extracted (may be image-based)")
    except Exception as e:
        logger.error(f"Failed to read {pdf_path}: {e}")
    return pages


def clean_text(text: str) -> str:
    """Clean extracted text: normalize whitespace, remove artifacts."""
    # Replace multiple spaces/tabs with single space
    text = re.sub(r'[ \t]+', ' ', text)
    # Replace multiple newlines with double newline (preserve paragraph breaks)
    text = re.sub(r'\n{3,}', '\n\n', text)
    # Remove leading/trailing whitespace per line
    lines = [line.strip() for line in text.split('\n')]
    text = '\n'.join(lines)
    # Remove empty lines at start/end
    text = text.strip()
    return text


def chunk_text(text: str, chunk_size: int = None, chunk_overlap: int = None) -> List[str]:
    """
    Split text into overlapping chunks by word count.
    
    Args:
        text: The text to chunk
        chunk_size: Number of words per chunk (default from config)
        chunk_overlap: Number of overlapping words (default from config)
    
    Returns:
        List of text chunks
    """
    if chunk_size is None:
        chunk_size = config.CHUNK_SIZE
    if chunk_overlap is None:
        chunk_overlap = config.CHUNK_OVERLAP
    
    words = text.split()
    if len(words) <= chunk_size:
        return [text]
    
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk_words = words[start:end]
        chunk = ' '.join(chunk_words)
        if chunk.strip():
            chunks.append(chunk.strip())
        start += chunk_size - chunk_overlap
    
    return chunks


def generate_chunk_id(document_name: str, page_number: int, chunk_index: int) -> str:
    """Generate a unique, deterministic chunk ID."""
    raw = f"{document_name}::page{page_number}::chunk{chunk_index}"
    return hashlib.md5(raw.encode()).hexdigest()[:12]


def generate_document_id(document_name: str) -> str:
    """Generate a unique document ID from filename."""
    return hashlib.md5(document_name.encode()).hexdigest()[:8]


def process_single_pdf(pdf_path: str, source_url: Optional[str] = None) -> List[Dict]:
    """
    Process a single PDF file into chunks.
    
    Returns:
        List of chunk dicts
    """
    document_name = os.path.basename(pdf_path)
    document_id = generate_document_id(document_name)
    
    logger.info(f"Processing: {document_name}")
    
    pages = extract_text_from_pdf(pdf_path)
    if not pages:
        logger.warning(f"  No text extracted from {document_name}")
        return []
    
    logger.info(f"  Extracted text from {len(pages)} pages")
    
    all_chunks = []
    chunk_counter = 0
    
    for page_data in pages:
        page_num = page_data["page_number"]
        cleaned = clean_text(page_data["text"])
        
        if not cleaned:
            continue
        
        page_chunks = chunk_text(cleaned)
        
        for i, chunk_text_content in enumerate(page_chunks):
            chunk_id = generate_chunk_id(document_name, page_num, chunk_counter)
            
            all_chunks.append({
                "chunk_id": chunk_id,
                "document_id": document_id,
                "document_name": document_name,
                "page_number": page_num,
                "chunk_index": chunk_counter,
                "text": chunk_text_content,
                "source_url": source_url or "NOT AVAILABLE",
                "word_count": len(chunk_text_content.split())
            })
            chunk_counter += 1
    
    logger.info(f"  Generated {len(all_chunks)} chunks from {document_name}")
    return all_chunks


def process_all_pdfs(pdf_dir: str = None) -> List[Dict]:
    """
    Process all PDFs in the specified directory.
    
    Returns:
        List of all chunk dicts across all documents
    """
    if pdf_dir is None:
        pdf_dir = config.RAW_PDF_DIR
    
    if not os.path.exists(pdf_dir):
        logger.warning(f"PDF directory does not exist: {pdf_dir}")
        os.makedirs(pdf_dir, exist_ok=True)
        return []
    
    pdf_files = [f for f in os.listdir(pdf_dir) if f.lower().endswith('.pdf')]
    
    if not pdf_files:
        logger.warning(f"No PDF files found in {pdf_dir}")
        logger.info("Please place official admission PDFs in the folder and re-run.")
        return []
    
    logger.info(f"Found {len(pdf_files)} PDF file(s) in {pdf_dir}")
    
    all_chunks = []
    for pdf_file in sorted(pdf_files):
        pdf_path = os.path.join(pdf_dir, pdf_file)
        chunks = process_single_pdf(pdf_path)
        all_chunks.extend(chunks)
    
    return all_chunks


def save_chunks(chunks: List[Dict], output_path: str = None):
    """Save processed chunks to JSON file."""
    if output_path is None:
        output_path = config.CHUNKS_FILE
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    output = {
        "metadata": {
            "total_chunks": len(chunks),
            "total_documents": len(set(c["document_name"] for c in chunks)) if chunks else 0,
            "note": "Processed from official admission documents. Project-created data for AIML-10 CP1.",
            "chunk_size_words": config.CHUNK_SIZE,
            "chunk_overlap_words": config.CHUNK_OVERLAP
        },
        "chunks": chunks
    }
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    
    logger.info(f"Saved {len(chunks)} chunks to {output_path}")


def load_chunks(chunks_path: str = None) -> List[Dict]:
    """Load processed chunks from JSON file."""
    if chunks_path is None:
        chunks_path = config.CHUNKS_FILE
    
    if not os.path.exists(chunks_path):
        logger.warning(f"Chunks file not found: {chunks_path}")
        return []
    
    with open(chunks_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    return data.get("chunks", [])


def run_ingestion():
    """Main entry point for document ingestion."""
    logger.info("=" * 60)
    logger.info("DOCUMENT INGESTION PIPELINE")
    logger.info("=" * 60)
    
    chunks = process_all_pdfs()
    
    if chunks:
        save_chunks(chunks)
        logger.info(f"Ingestion complete: {len(chunks)} chunks from "
                     f"{len(set(c['document_name'] for c in chunks))} document(s)")
    else:
        logger.warning("No chunks produced. Saving empty chunks file.")
        save_chunks([])
        logger.info("Place official PDFs in data/raw/official_pdfs/ and re-run.")
    
    return chunks


if __name__ == "__main__":
    run_ingestion()
