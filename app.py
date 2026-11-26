"""
Streamlit Demo UI — Multilingual Admission Assistant.

AIML-10 CP1 — Simple functional demo interface.
"""
import os
import sys
import json

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st
import config

st.set_page_config(
    page_title="Admission Assistant — AIML-10",
    page_icon="🎓",
    layout="wide"
)


@st.cache_resource
def load_pipeline():
    """Load RAG pipeline (cached for performance)."""
    from src.rag.pipeline import create_pipeline
    pipeline = create_pipeline(retrieval_method="tfidf")
    return pipeline


def main():
    st.title("🎓 Multilingual Admission Assistant")
    st.caption("AIML-10 · CP1 Prototype · Department of Technical Education, Government of Rajasthan")
    
    st.divider()
    
    # Sidebar info
    with st.sidebar:
        st.header("ℹ️ About")
        st.markdown("""
        **Project:** AIML-10  
        **Scope:** CP1 (Semester VII)  
        **SIH Problem:** SIH1631  
        
        This chatbot answers admission queries 
        grounded in official documents with citations.
        """)
        
        st.divider()
        
        st.header("⚙️ Settings")
        top_k = st.slider("Retrieved chunks (top-k)", 1, 10, 5)
        show_debug = st.checkbox("Show debug info", value=False)
        
        st.divider()
        st.warning(
            "⚠️ **CP1 Prototype**: Uses mock LLM (template-based). "
            "Real LLM integration (Llama-3/Gemma) planned for CP2."
        )

        st.divider()
        st.header("📄 Upload Document")
        uploaded_file = st.file_uploader("Upload official PDF", type="pdf")
        if uploaded_file is not None:
            # Check if it was already processed to avoid infinite loop of reprocessing
            save_path = os.path.join(config.RAW_PDF_DIR, uploaded_file.name)
            if not os.path.exists(save_path) or st.button("Process Document"):
                with st.spinner(f"Saving and processing {uploaded_file.name}..."):
                    os.makedirs(config.RAW_PDF_DIR, exist_ok=True)
                    with open(save_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())
                    
                    # Run ingestion
                    from src.ingestion.pdf_processor import run_ingestion
                    run_ingestion()
                    
                    # Clear pipeline cache so it rebuilds the index
                    load_pipeline.clear()
                    st.success("Document ingested and index updated!")
    
    # Load pipeline
    try:
        pipeline = load_pipeline()
        pipeline_ready = True
    except Exception as e:
        st.error(f"Failed to load pipeline: {e}")
        pipeline_ready = False
    
    # Main input
    question = st.text_input(
        "Ask an admission-related question:",
        placeholder="e.g., What are the eligibility criteria for B.Tech admission?"
    )
    
    col1, col2 = st.columns([1, 5])
    with col1:
        ask_button = st.button("🔍 Ask", type="primary", use_container_width=True)
    
    if ask_button and question and pipeline_ready:
        with st.spinner("Processing your question..."):
            result = pipeline.process_query(question, top_k=top_k)
        
        # ─── Answer ──────────────────────────────────
        st.subheader("📝 Answer")
        
        if result.get("is_grounded"):
            st.success(result["answer"])
        else:
            st.warning(result["answer"])
        
        # ─── Sources / Citations ─────────────────────
        if result.get("citations"):
            st.subheader("📚 Sources")
            for citation in result["citations"]:
                st.markdown(
                    f"- **{citation['document']}**, Page {citation['page']} "
                    f"(score: {citation.get('score', 'N/A')})"
                )
        
        # ─── Detected Intent ────────────────────────
        st.subheader("🎯 Detected Intent")
        intent_col1, intent_col2 = st.columns(2)
        with intent_col1:
            st.metric("Intent", result.get("intent", "unknown"))
        with intent_col2:
            st.metric("Confidence", f"{result.get('intent_confidence', 0):.2%}")
        
        # ─── Retrieved Evidence ──────────────────────
        if result.get("retrieved_chunks"):
            st.subheader("📄 Retrieved Evidence")
            for i, chunk in enumerate(result["retrieved_chunks"][:3]):
                with st.expander(
                    f"Chunk {i+1}: {chunk.get('document_name', 'Unknown')} — "
                    f"Page {chunk.get('page_number', '?')} "
                    f"(score: {chunk.get('retrieval_score', 0):.4f})"
                ):
                    st.text(chunk.get("text", ""))
        
        # ─── Warnings ───────────────────────────────
        if result.get("warnings"):
            with st.expander("⚠️ Warnings"):
                for w in result["warnings"]:
                    st.warning(w)
        
        # ─── Debug Info ──────────────────────────────
        if show_debug:
            with st.expander("🔧 Debug Info"):
                st.json({
                    "timing": result.get("timing", {}),
                    "model_info": result.get("model_info", {}),
                    "pipeline_info": pipeline.get_pipeline_info()
                })
    
    elif ask_button and not question:
        st.warning("Please enter a question.")
    
    # ─── Sample Questions ────────────────────────────
    st.divider()
    st.subheader("💡 Sample Questions")
    
    sample_questions = [
        "What are the eligibility criteria for B.Tech admission?",
        "What is the fee structure for engineering colleges?",
        "When is the last date to apply for admission?",
        "What documents are required for admission?",
        "When is the counselling schedule?",
        "प्रवेश के लिए पात्रता मानदंड क्या हैं?",  # Hindi
    ]
    
    cols = st.columns(2)
    for i, q in enumerate(sample_questions):
        with cols[i % 2]:
            st.code(q, language=None)


if __name__ == "__main__":
    main()
