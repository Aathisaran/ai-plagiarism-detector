import streamlit as st
import base64
import os
import torch
import re
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from analytics import TextAnalyticsEngine
from plagiarism_detector import HybridPlagiarismDetector

# 1. Page Config & Favicon
page_icon = "logo.png" if os.path.exists("logo.png") else "🛡️"
st.set_page_config(
    page_title="AI & Plagiarism Detector Suite",
    page_icon=page_icon,
    layout="wide"
)

# 2. Persistent Top-Right Logo
def render_top_right_logo(image_path="logo.png"):
    if os.path.exists(image_path):
        with open(image_path, "rb") as f:
            encoded_img = base64.b64encode(f.read()).decode()
        st.markdown(
            f"""
            <style>
            .persistent-top-logo {{
                position: fixed;
                top: 3.4rem;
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
            </style>
            <img src="data:image/png;base64,{encoded_img}" class="persistent-top-logo" alt="Suite Logo">
            """,
            unsafe_allow_html=True
        )

render_top_right_logo("logo.png")

# 3. Header
st.title("AI Detection & Plagiarism Suite")
st.caption("ZeroGPT & Grammarly Inspired Multi-Signal Analytics Engine")

# 4. Cached Model Engine
MODEL_NAME = "openai-community/roberta-base-openai-detector"

@st.cache_resource(show_spinner="Loading AI & Plagiarism Detection Engines...")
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

# 5. Tabs UI
tab1, tab2 = st.tabs(["🤖 AI Detector", "🔍 Plagiarism Checker"])

with tab1:
    input_text = st.text_area("Paste text to analyze (100+ words recommended):", height=250, key="ai_input")
    if st.button("Analyze AI Probability", type="primary"):
        if len(input_text.strip()) < 30:
            st.warning("Please enter at least 30 characters for accurate detection.")
        else:
            with st.spinner("Analyzing linguistic & transformer signals..."):
                inputs = tokenizer(input_text, return_tensors="pt", truncation=True, max_length=512)
                with torch.no_grad():
                    probs = torch.nn.functional.softmax(model(**inputs).logits, dim=-1)
                
                ai_prob = probs[0][0].item()
                human_prob = 1.0 - ai_prob

                col1, col2, col3 = st.columns(3)
                col1.metric("AI Probability", f"{ai_prob:.1%}")
                col2.metric("Human Probability", f"{human_prob:.1%}")
                verdict = "🤖 Likely AI-Generated" if ai_prob > 0.5 else "👤 Likely Human-Written"
                col3.metric("Classification", verdict)

                st.progress(ai_prob)

with tab2:
    plag_text = st.text_area("Paste text to check for similarity & plagiarism:", height=250, key="plag_input")
    if st.button("Check Plagiarism", type="primary"):
        if len(plag_text.strip()) < 20:
            st.warning("Please enter text to scan.")
        else:
            with st.spinner("Scanning vector index..."):
                results = plagiarism.check_plagiarism(plag_text)
                st.write(results)
