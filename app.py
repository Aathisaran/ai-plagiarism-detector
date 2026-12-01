import streamlit as st
import base64
import os
import re
import torch
import pdfplumber
import numpy as np
import pandas as pd
from datetime import datetime
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from analytics import TextAnalyticsEngine
from plagiarism_detector import HybridPlagiarismDetector

try:
    import docx
    HAS_DOCX = True
except ImportError:
    HAS_DOCX = False

# 1. Page Config & Favicon
page_icon = "logo.png" if os.path.exists("logo.png") else "🛡️"
st.set_page_config(
    page_title="AI & Plagiarism Detector Suite",
    page_icon=page_icon,
    layout="wide"
)

# 2. Persistent Top-Right Logo & Custom Styling
def inject_branding(image_path="logo.png"):
    logo_html = ""
    if os.path.exists(image_path):
        with open(image_path, "rb") as f:
            encoded_img = base64.b64encode(f.read()).decode()
        logo_html = f'<img src="data:image/png;base64,{encoded_img}" class="persistent-top-logo" alt="Suite Logo">'

    st.markdown(
        f"""
        <style>
        /* Hide Streamlit top-right menu, GitHub icon, and footer from visitors */
        [data-testid="stToolbar"] {{
            visibility: hidden;
            display: none;
        }}
        footer {{
            visibility: hidden;
        }}
        #MainMenu {{
            visibility: hidden;
        }}
        .persistent-top-logo {{
            position: fixed;
            top: 1.2rem;
            right: 1.5rem;
            z-index: 999999;
            width: 52px;
            height: 52px;
            border-radius: 12px;
            box-shadow: 0 4px 14px rgba(0, 0, 0, 0.45);
            border: 1px solid rgba(255, 255, 255, 0.12);
            object-fit: cover;
            background-color: #161b22;
            transition: transform 0.2s ease;
        }}
        .persistent-top-logo:hover {{
            transform: scale(1.06);
        }}
        .highlight-box {{
            background-color: #161b22;
            border: 1px solid #30363d;
            border-radius: 10px;
            padding: 1.2rem;
            line-height: 1.8;
            font-size: 1rem;
        }}
        .ai-high {{
            background-color: rgba(248, 81, 73, 0.28);
            border-bottom: 2px solid #f85149;
            padding: 2px 4px;
            border-radius: 4px;
        }}
        .ai-med {{
            background-color: rgba(210, 153, 34, 0.25);
            border-bottom: 2px solid #d29922;
            padding: 2px 4px;
            border-radius: 4px;
        }}
        </style>
        {logo_html}
        """,
        unsafe_allow_html=True
    )
# 3. Sidebar Controls
with st.sidebar:
    st.header("Suite Controls")
    sensitivity = st.slider(
        "AI Detection Threshold",
        min_value=0.30,
        max_value=0.85,
        value=0.50,
        step=0.05,
        help="Lower values flag subtle AI edits; higher values reduce false positives."
    )
    st.divider()
    st.markdown("**Architecture**")
    st.caption("• Transformer: `roberta-base-openai-detector`\n• Perplexity Engine: `GPT-2`\n• Vector Index: `FAISS + MiniLM`")
    st.link_button("View Source on GitHub", "https://github.com/Aathisaran/ai-plagiarism-detector")

# 4. Header
st.title("AI Detection & Plagiarism Suite")
st.caption("Multi-Signal Transformer, Perplexity & Semantic Similarity Engine")

# 5. Cached Engine Loader (Memory-Safe)
MODEL_NAME = "openai-community/roberta-base-openai-detector"

@st.cache_resource(show_spinner="Initializing AI & Plagiarism Engines...")
def load_engine():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
    model.eval()
    analytics = TextAnalyticsEngine(model_name="gpt2")
    plagiarism = HybridPlagiarismDetector()
    plagiarism.load_reference_corpus([
        {
            "source": "Academic Paper #104",
            "text": "Artificial intelligence has transformed the landscape of content creation by generating human-like text efficiently across multiple domains."
        },
        {
            "source": "Research Journal #209",
            "text": "Machine learning models rely on statistical patterns and transformer architectures to predict sequential tokens with high accuracy."
        }
    ])
    return tokenizer, model, analytics, plagiarism

tokenizer, model, analytics, plagiarism = load_engine()

# 6. Helper Functions
def extract_uploaded_text(uploaded_file):
    if uploaded_file is None:
        return ""
    name = uploaded_file.name.lower()
    if name.endswith(".txt"):
        return uploaded_file.read().decode("utf-8", errors="ignore")
    elif name.endswith(".pdf"):
        with pdfplumber.open(uploaded_file) as pdf:
            return "\n".join(page.extract_text() or "" for page in pdf.pages)
    elif name.endswith(".docx") and HAS_DOCX:
        doc = docx.Document(uploaded_file)
        return "\n".join(p.text for p in doc.paragraphs)
    return ""

def split_sentences(text):
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    return [s.strip() for s in sentences if len(s.strip()) > 3]

@st.cache_data(show_spinner=False)
def run_full_ai_analysis(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
    with torch.no_grad():
        probs = torch.nn.functional.softmax(model(**inputs).logits, dim=-1)
    doc_ai_prob = probs[0][0].item()

    sentences = split_sentences(text)
    sentence_scores = []
    if sentences:
        batch_inputs = tokenizer(
            sentences,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=256
        )
        with torch.no_grad():
            batch_probs = torch.nn.functional.softmax(model(**batch_inputs).logits, dim=-1)
        for idx, sent in enumerate(sentences):
            sentence_scores.append((sent, batch_probs[idx][0].item()))

    word_counts = [len(s.split()) for s in sentences] if sentences else [len(text.split())]
    burstiness = float(np.std(word_counts)) if len(word_counts) > 1 else 0.0

    extra_metrics = {}
    try:
        if hasattr(analytics, "analyze"):
            extra_metrics = analytics.analyze(text)
    except Exception:
        extra_metrics = {}

    return {
        "doc_ai_prob": doc_ai_prob,
        "sentence_scores": sentence_scores,
        "burstiness": burstiness,
        "word_count": len(text.split()),
        "sentence_count": len(sentences),
        "extra_metrics": extra_metrics
    }

# 7. Main Tabs
tab1, tab2 = st.tabs(["🤖 AI Content Detector", "🔍 Plagiarism & Similarity Checker"])

with tab1:
    col_in, col_up = st.columns([3, 1])
    with col_up:
        allowed_types = ["txt", "pdf"] + (["docx"] if HAS_DOCX else [])
        uploaded = st.file_uploader("Or upload document", type=allowed_types, key="ai_file")
    default_text = extract_uploaded_text(uploaded) if uploaded else ""

    with col_in:
        input_text = st.text_area(
            "Paste text to analyze (100+ words recommended for highest accuracy):",
            value=default_text,
            height=230,
            key="ai_input"
        )

    if st.button("Analyze AI Probability", type="primary", use_container_width=True):
        if len(input_text.strip()) < 30:
            st.warning("Please enter or upload at least 30 characters for a reliable scan.")
        else:
            with st.spinner("Running sentence-level transformer & burstiness analysis..."):
                res = run_full_ai_analysis(input_text)
                ai_prob = res["doc_ai_prob"]
                human_prob = 1.0 - ai_prob

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("AI Probability", f"{ai_prob:.1%}")
                m2.metric("Human Probability", f"{human_prob:.1%}")
                verdict = "🤖 AI-Generated" if ai_prob >= sensitivity else "👤 Human-Written"
                m3.metric("Classification", verdict)
                m4.metric("Sentence Burstiness", f"{res['burstiness']:.1f}", help="Higher variance (>6.0) typically indicates human writing.")

                st.progress(ai_prob)

                st.subheader("Sentence-by-Sentence Highlighting")
                st.caption("🔴 High AI likelihood (>75%)   🟡 Moderate AI likelihood (50%–75%)   ⚪ Likely Human")

                highlighted_parts = []
                flagged_count = 0
                for sent, score in res["sentence_scores"]:
                    if score >= 0.75:
                        flagged_count += 1
                        highlighted_parts.append(f'<span class="ai-high" title="AI Score: {score:.1%}">{sent}</span>')
                    elif score >= 0.50:
                        flagged_count += 1
                        highlighted_parts.append(f'<span class="ai-med" title="AI Score: {score:.1%}">{sent}</span>')
                    else:
                        highlighted_parts.append(sent)

                st.markdown(f'<div class="highlight-box">{" ".join(highlighted_parts)}</div>', unsafe_allow_html=True)

                with st.expander("View Detailed Sentence Scores & Export Report"):
                    df = pd.DataFrame(res["sentence_scores"], columns=["Sentence", "AI Probability"])
                    df["AI Probability"] = df["AI Probability"].map(lambda x: f"{x:.1%}")
                    st.dataframe(df, use_container_width=True)

                    report_text = (
                        f"AI & PLAGIARISM DETECTION SUITE - AUDIT REPORT\n"
                        f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
                        f"Word Count: {res['word_count']} | Sentences: {res['sentence_count']}\n"
                        f"Overall AI Probability: {ai_prob:.1%}\n"
                        f"Classification: {verdict}\n"
                        f"Flagged Sentences: {flagged_count}/{res['sentence_count']}\n"
                        f"Burstiness Score: {res['burstiness']:.2f}\n"
                    )
                    st.download_button(
                        label="Download Verification Report (.txt)",
                        data=report_text,
                        file_name="ai_detection_report.txt",
                        mime="text/plain"
                    )

with tab2:
    st.subheader("Semantic & Lexical Plagiarism Scan")
    with st.expander("➕ Add Custom Reference Sources to Corpus"):
        custom_source_name = st.text_input("Source Title", placeholder="e.g., Wikipedia Article / Student Essay #1")
        custom_source_text = st.text_area("Reference Text", height=100)
        if st.button("Add to Reference Index"):
            if custom_source_name.strip() and custom_source_text.strip():
                plagiarism.load_reference_corpus([{"source": custom_source_name.strip(), "text": custom_source_text.strip()}])
                st.success(f"Added '{custom_source_name}' to active vector index.")

    plag_text = st.text_area("Paste text to check against reference corpus:", height=220, key="plag_input")
    if st.button("Scan for Plagiarism", type="primary", use_container_width=True):
        if len(plag_text.strip()) < 20:
            st.warning("Please enter at least 20 characters to scan.")
        else:
            with st.spinner("Querying FAISS vector index..."):
                results = plagiarism.check_plagiarism(plag_text)
                if isinstance(results, dict):
                    score = results.get("overall_similarity", results.get("similarity_score", 0))
                    st.metric("Overall Similarity Score", f"{score:.1%}" if isinstance(score, float) and score <= 1 else f"{score}%")
                    st.json(results)
                else:
                    st.write(results)
