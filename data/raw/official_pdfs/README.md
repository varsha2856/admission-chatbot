# Official Admission Documents

## Purpose
This folder is for **official admission circulars/documents** from the Department of Technical Education, Government of Rajasthan.

These documents serve as the **authoritative knowledge base** for the RAG (Retrieval-Augmented Generation) system.

## How to Add Documents

1. Obtain official admission PDFs from authorized sources (e.g., the DTE Rajasthan website, SIH problem statement references)
2. Place the PDF files directly in this folder
3. Run the ingestion pipeline:
   ```bash
   python -m src.ingestion.pdf_processor
   ```
4. Processed chunks will be saved to `data/processed/chunks.json`

## Accepted Formats
- PDF files (`.pdf`)

## Important Notes
- **DO NOT** place unofficial or fabricated documents here
- **DO NOT** use random websites as authoritative sources
- Each document's name and page numbers are preserved in the processed output for citation purposes
- If no official PDFs are available yet, the system will operate on sample/placeholder data and clearly indicate this

## Example Documents (when available)
- Admission notification circulars
- Fee structure documents  
- Seat allocation policies
- Eligibility criteria documents
- Counselling schedule documents
- Scholarship/reservation policy documents

## Source Reference
- Smart India Hackathon 2024 · Problem Statement SIH1631
- Department of Technical Education, Government of Rajasthan
- https://www.sih.gov.in/sih2024PS
